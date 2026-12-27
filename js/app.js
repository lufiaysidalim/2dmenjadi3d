import { bacaDeskripsi } from "./deskripsi.js";
import { buatEditorTitik, buatKuas } from "./editor.js";
import { buatKlasifikasi, opsiTemplat, saranBentuk } from "./klasifikasi.js";
import { buatViewer } from "./viewer.js";
import { pasangAcuan } from "./acuan.js";
import { gambarMata } from "./mata.js";

const $ = s => document.querySelector(s);
const NAMA = ["depan", "belakang", "kiri", "kanan", "atas", "bawah", "miring", "miring2", "abaikan"];
const LABEL = { depan: "Depan", belakang: "Belakang", kiri: "Samping kiri", kanan: "Samping kanan",
  atas: "Atas", bawah: "Bawah", miring: "Miring", miring2: "Miring 2", abaikan: "Abaikan" };
const form = $("#aturan");

const potongan = [];   // {asli, alpha, canvas, nama, titik, kunciTitik}
const riwayat = [];    // {hasil, param, foto, jenis}
let viewer = null, versi = -1, jenis = null, klasifikasi = null;
let lembar12Aktif = false, auditPanelAktif = [], pratinjauPanel12 = [], abaikanPanel12 = {};
let sumberDetail12 = { wajah_depan: null, bahan: null };

// ---------- komunikasi dengan worker ----------
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const tunggu = new Map();
let nomor = 0;
worker.onmessage = ({ data }) => {
  if (data.tipe === "kemajuan") {
    $("#teksProses").textContent = data.teks;
    if (data.persen !== null) $("#batang").value = data.persen;
    return;
  }
  const t = tunggu.get(data.id);
  tunggu.delete(data.id);
  if (data.tipe === "galat") t.gagal(new Error(data.pesan));
  else t.ok(data.hasil);
};
worker.onerror = () => {
  const galat = new Error("Mesin Python gagal dimuat. Buka lewat server web (GitHub Pages) dan cek koneksi internet.");
  tunggu.forEach(t => t.gagal(galat));
  tunggu.clear();
};
const panggil = (cmd, args) => new Promise((ok, gagal) => {
  tunggu.set(++nomor, { ok, gagal });
  worker.postMessage({ id: nomor, cmd, args });
});

// ---------- tampilan umum ----------
let jamPesan = 0;
function pesan(teks, info = false) {
  const p = $("#pesan");
  clearTimeout(jamPesan);
  // pesan info hilang sendiri agar tidak menutupi tombol di layar HP; pesan galat tetap tinggal
  if (teks && info) jamPesan = setTimeout(() => { p.hidden = true; }, 8000);
  p.hidden = !teks;
  p.textContent = teks || "";
  p.classList.toggle("info", info);
}
$("#pesan").onclick = () => pesan("");
function langkah(n) {
  [...$("#langkah").children].forEach((li, i) => li.classList.toggle("aktif", i === n - 1));
}
function tahap(nama) {
  document.body.dataset.tahap = nama;
  langkah({ pilih: 1, periksa: 2, proses: 3, hasil: 4 }[nama]);
}
function aturMode(mode) {
  const advanced = mode === "advanced";
  document.body.dataset.mode = advanced ? "advanced" : "simple";
  $("#modeSimpel").classList.toggle("aktif", !advanced);
  $("#modeAdvanced").classList.toggle("aktif", advanced);
  $("#modeSimpel").setAttribute("aria-pressed", String(!advanced));
  $("#modeAdvanced").setAttribute("aria-pressed", String(advanced));
  $("#pengaturanUnggahLanjut").hidden = !advanced;
  $("#panduanSimpel").hidden = advanced;
  $("#toggleModeGlobal").textContent = advanced ? "Mode Simpel" : "Advanced";
  $("#toggleModeGlobal").setAttribute("aria-label", advanced ? "Beralih ke Mode Simpel" : "Buka pengaturan Advanced");
}
$("#modeSimpel").onclick = () => aturMode("simple");
$("#modeAdvanced").onclick = () => aturMode("advanced");
$("#toggleModeGlobal").onclick = () => aturMode(document.body.dataset.mode === "advanced" ? "simple" : "advanced");
aturMode("simple");
async function sibuk(tugas) {
  pesan("");
  $("#proses").hidden = false;
  $("#teksProses").textContent = "Memproses...";
  $("#batang").removeAttribute("value");
  const mulai = Date.now();
  const jam = setInterval(() => { $("#waktu").textContent = `Berjalan ${Math.round((Date.now() - mulai) / 1000)} detik.`; }, 1000);
  $("#waktu").textContent = "";
  try {
    await tugas();
  } catch (e) {
    console.error(e);
    pesan(e.message);
  } finally {
    clearInterval(jam);
    $("#proses").hidden = true;
  }
}

// ---------- gambar dan alpha ----------
function kanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}
const piksel = c => c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height);

function potong(c, x, y, w, h) {
  const k = kanvas(w, h);
  k.getContext("2d").drawImage(c, x, y, w, h, 0, 0, w, h);
  return k;
}
function potongAlpha(alpha, lebar, x, y, w, h) {
  const a = new Uint8Array(w * h);
  for (let j = 0; j < h; j++) a.set(alpha.subarray((y + j) * lebar + x, (y + j) * lebar + x + w), j * w);
  return a;
}
// piksel RGBA = warna foto asli + alpha hasil pemisahan
function rgba(p) {
  const d = new Uint8Array(piksel(p.asli).data);
  for (let i = 0; i < p.alpha.length; i++) d[i * 4 + 3] = p.alpha[i];
  return d;
}
function segarkan(p) {
  p.canvas = kanvas(p.asli.width, p.asli.height);
  const img = new ImageData(new Uint8ClampedArray(rgba(p)), p.asli.width, p.asli.height);
  p.canvas.getContext("2d").putImageData(img, 0, 0);
  delete p.titik;
  delete p.mutu;
}
// kotak rapat di sekitar objek (sama dengan yang dipakai mesin Python)
function kotakRapat(p) {
  const w = p.asli.width;
  let x0 = w, y0 = p.asli.height, x1 = -1, y1 = -1;
  p.alpha.forEach((a, i) => {
    if (a <= 127) return;
    const x = i % w, y = (i / w) | 0;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  });
  return [x0, y0, x1 - x0 + 1, y1 - y0 + 1];
}

// ---------- 1. unggah ----------
async function bacaGambar(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  // lembar 12 kotak butuh piksel lebih banyak karena tiap kotaknya kecil
  const sk = Math.min(1, ($("#jenisUnggah").value === "biasa" ? 2048 : 2560) / Math.max(bmp.width, bmp.height));
  const c = kanvas(Math.round(bmp.width * sk), Math.round(bmp.height * sk));
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  return c;
}

async function pisahkanLatar(c) {
  const d = piksel(c).data, w = c.width, h = c.height;
  let tembus = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] < 250) tembus++;
  if (tembus > 0.02 * w * h) {              // sudah transparan
    const a = new Uint8Array(w * h);
    for (let i = 0; i < a.length; i++) a[i] = d[i * 4 + 3];
    return { alpha: a, cara: "transparan" };
  }
  const metode = $("#metode").value;
  const hasil = await panggil("latar", { rgba: new Uint8Array(d), w, h, isiCelah: $("#isiCelah").checked, metode });
  if (!hasil) throw new Error(metode === "polos" ? "Background tidak polos. Pilih Otomatis atau Background rumit."
                                               : "Objek tidak bisa dipisahkan dari background.");
  return hasil;
}

function namaBebas(usul) {
  const terpakai = new Set(potongan.map(p => p.nama));
  if (usul !== "abaikan" && !terpakai.has(usul)) return usul;
  // "miring" tidak pernah ditebak otomatis: hanya pengguna yang tahu
  return NAMA.find(n => !n.startsWith("miring") && !terpakai.has(n)) ?? "abaikan";
}

function tambahPotongan(sumber, alpha, kotak, nama) {
  const m = Math.round(0.06 * Math.max(kotak.w, kotak.h));      // sedikit ruang untuk koreksi kuas
  const x = Math.max(0, kotak.x - m), y = Math.max(0, kotak.y - m);
  const w = Math.min(sumber.width, kotak.x + kotak.w + m) - x, h = Math.min(sumber.height, kotak.y + kotak.h + m) - y;
  const a = potongAlpha(alpha, sumber.width, x, y, w, h);
  // buang objek tetangga yang ikut masuk ke margin
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++)
      if (x + i < kotak.x || x + i >= kotak.x + kotak.w || y + j < kotak.y || y + j >= kotak.y + kotak.h) a[j * w + i] = 0;
  const p = { asli: potong(sumber, x, y, w, h), alpha: a, nama };
  segarkan(p);
  potongan.push(p);
}

function perbaruiPratinjauPanel(nama, canvas) {
  const sk = Math.min(1, 320 / canvas.width);
  const w = Math.max(1, Math.round(canvas.width * sk));
  const h = Math.max(1, Math.round(canvas.height * sk));
  const kecil = kanvas(w, h);
  kecil.getContext("2d").drawImage(canvas, 0, 0, w, h);
  const rgbaKecil = kecil.getContext("2d").getImageData(0, 0, w, h).data;
  const meta = auditPanelAktif.find(x => x.nama === nama);
  if (meta) {
    meta.status = "diganti_pengguna";
    meta.alasan = "Petak diganti secara manual oleh pengguna; periksa kembali kesesuaian gambar.";
  }
  const i = pratinjauPanel12.findIndex(x => x.nama === nama);
  const item = { nama, w, h, rgba: new Uint8Array(rgbaKecil) };
  if (i >= 0) pratinjauPanel12[i] = item; else pratinjauPanel12.push(item);
}

async function gantiPanelDetail(nama, file) {
  if (!file) return;
  try {
    pesan(`Memproses pengganti panel ${nama.replaceAll("_", " ")}...`, true);
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const sk = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
    const c = kanvas(Math.max(1, Math.round(bmp.width * sk)), Math.max(1, Math.round(bmp.height * sk)));
    c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
    if (c.width < 48 || c.height < 48) throw new Error("Gambar terlalu kecil. Gunakan gambar detail dengan resolusi lebih tinggi.");
    if (nama === "wajah_depan") {
      const depan = potongan.find(p => p.nama === "depan");
      if (!depan) throw new Error("Tampilan depan belum tersedia.");
      depan.dekat = c;
      depan.mataDepan = null;
      sumberDetail12.wajah_depan = c;
    } else if (nama === "bahan") {
      const depan = potongan.find(p => p.nama === "depan");
      if (depan?.hewan) depan.petak = c;
      sumberDetail12.bahan = c;
    } else {
      // Pose detail menjadi referensi visual tersimpan; tidak dipakai sebagai siluet ortografis.
      sumberDetail12[nama] = c;
    }
    perbaruiPratinjauPanel(nama, c);
    gambarPotongan();
    pesan(`Panel ${nama.replaceAll("_", " ")} berhasil diganti. Periksa kembali sebelum proses 3D.`, true);
  } catch (e) {
    pesan(`Panel detail belum diganti: ${e.message}`);
  }
}

async function gantiTampilanUtama(nama, file) {
  if (!file) return;
  try {
    pesan(`Memproses gambar pengganti untuk tampak ${LABEL[nama]}...`, true);
    const sumber = await bacaGambar(file);
    const hasilLatar = await pisahkanLatar(sumber);
    const sementara = { asli: sumber, alpha: hasilLatar.alpha };
    const [x, y, w, h] = kotakRapat(sementara);
    if (w < 8 || h < 8) throw new Error("Objek tidak terdeteksi dengan cukup jelas. Coba gambar lain atau periksa background.");
    const idx = potongan.findIndex(p => p.nama === nama);
    if (idx < 0) throw new Error(`Tampilan ${LABEL[nama]} tidak ditemukan pada proyek.`);
    const lama = potongan[idx];
    tambahPotongan(sumber, hasilLatar.alpha, { x, y, w, h }, nama);
    const baru = potongan.pop();
    // Pertahankan metadata khusus yang tidak berasal dari gambar tampilan.
    if (nama === "depan") {
      if (lama.dekat) baru.dekat = lama.dekat;
      if (lama.hewan) { baru.hewan = true; baru.petak = lama.petak; }
    }
    potongan[idx] = baru;
    perbaruiPratinjauPanel(nama, baru.canvas);
    gambarPotongan();
    pesan(`Tampak ${LABEL[nama]} berhasil diganti. Silakan periksa ulang petak tersebut sebelum melanjutkan.`, true);
  } catch (e) {
    pesan(`Gambar pengganti belum diterapkan: ${e.message}`);
  }
}

// lembar acuan 12 kotak: mesin Python memotong depan, belakang, kiri, kanan dan membuang latarnya
async function terimaLembar(c) {
  const cara = $("#jenisUnggah").value;
  const mendatar = c.width / c.height > 1.2 && c.width / c.height < 1.45 && c.width >= 800;
  if (cara === "biasa" || (cara === "auto" && !mendatar)) return false;
  const paksa = cara !== "auto";
  const hasil = await panggil("lembar", { rgba: new Uint8Array(piksel(c).data), w: c.width, h: c.height, paksa,
    isi: cara === "lembar" ? "manusia" : cara === "lembar_hewan" ? "hewan" : "auto" });
  if (!hasil) {
    if (paksa) throw new Error("Lembar tidak terbaca. Pastikan 4 kolom x 3 baris dengan urutan seperti acuan.");
    return false;
  }
  // Audit teknis 12 petak: memberi peringatan, bukan menolak seluruh lembar.
  const auditPanel = Array.isArray(hasil.audit_panel) ? hasil.audit_panel : [];
  lembar12Aktif = true;
  auditPanelAktif = auditPanel;
  pratinjauPanel12 = Array.isArray(hasil.pratinjau_panel) ? hasil.pratinjau_panel : [];
  abaikanPanel12 = Object.fromEntries(auditPanel.map(x => [x.nama, false]));
  const panelPerlu = auditPanel.filter(x => x.status === "perlu_diperiksa");
  if (auditPanel.length) {
    const catatan = panelPerlu.length
      ? `${panelPerlu.length} dari ${auditPanel.length} petak perlu pemeriksaan visual.`
      : "";
    pesan(`Lembar terbaca. ${catatan}`, true);
  }
  potongan.length = 0;
  let dekat = null;                                     // close-up wajah (kotak 7), untuk mempertajam wajah
  let petak = null;                                     // close-up bulu/sisik lembar hewan
  for (const b of hasil.bagian) {
    const asli = kanvas(b.w, b.h), alpha = new Uint8Array(b.w * b.h);
    const mentah = new Uint8Array(b.rgba);
    const jumlahPiksel = b.w * b.h;
    let piksel4;
    if (mentah.length === jumlahPiksel * 4) {
      piksel4 = new Uint8ClampedArray(mentah);
    } else if (mentah.length === jumlahPiksel * 3) {
      // Kompatibilitas defensif untuk panel RGB dari worker/versi lama.
      piksel4 = new Uint8ClampedArray(jumlahPiksel * 4);
      for (let i = 0; i < jumlahPiksel; i++) {
        piksel4[i * 4] = mentah[i * 3];
        piksel4[i * 4 + 1] = mentah[i * 3 + 1];
        piksel4[i * 4 + 2] = mentah[i * 3 + 2];
        piksel4[i * 4 + 3] = 255;
      }
    } else {
      throw new Error(
        `Data panel '${b.nama}' tidak valid: ${mentah.length} byte untuk ${b.w}×${b.h}. ` +
        `Diharapkan ${jumlahPiksel * 4} byte (RGBA) atau ${jumlahPiksel * 3} byte (RGB).`
      );
    }
    if (b.nama === "petak_bahan") {
      asli.getContext("2d").putImageData(new ImageData(piksel4, b.w, b.h), 0, 0);
      petak = asli;
      continue;
    }
    for (let i = 0; i < alpha.length; i++) {
      alpha[i] = piksel4[i * 4 + 3];
      piksel4[i * 4 + 3] = 255;
    }
    asli.getContext("2d").putImageData(new ImageData(piksel4, b.w, b.h), 0, 0);
    if (b.nama === "wajah_dekat") {
      dekat = asli;
      continue;
    }
    const p = { asli, alpha, nama: b.nama };
    segarkan(p);
    potongan.push(p);
  }
  const depan = potongan.find(p => p.nama === "depan");
  sumberDetail12.wajah_depan = dekat;
  sumberDetail12.bahan = petak;
  if (depan && dekat) depan.dekat = dekat;
  if (depan && hasil.hewan) Object.assign(depan, { hewan: true, petak });
  // bentuk mengikuti keempat foto, bukan cetakan manusia dari satu foto depan
  $("#caraBentuk").value = "siluet";
  // lembar manusia (juga yang berkostum) punya klasifikasi bawaan; jenis hewan harus dipilih pengguna
  if (!jenis && !hasil.hewan) klasifikasi?.pilihId("OBJ-025");
  aturManusia();
  tambahLembar(c, new Uint8Array(c.width * c.height).fill(255));
  return true;
}

async function terima(files) {
  const gambar = [...files].filter(f => f.type.startsWith("image/"));
  if (!gambar.length) return pesan("Pilih file gambar.");
  let lembar = false;
  await sibuk(async () => {
    for (const file of gambar) {
      const c = await bacaGambar(file);
      if (await terimaLembar(c)) {
        lembar = true;
        continue;
      }
      if (!potongan.length) { lembar12Aktif = false; auditPanelAktif = []; }
      const { alpha, cara } = await pisahkanLatar(c);
      const kotak = await panggil("pisahkan", { alpha, w: c.width, h: c.height, satukan: cara === "rumit" });
      if (!kotak.length) throw new Error(`Tidak ada objek terdeteksi pada ${file.name}.`);
      // nama file seperti "belakang.png" diutamakan
      const kecil = file.name.toLowerCase();
      const dariNama = NAMA.find(n => kecil.includes(n)) ?? (kecil.includes("samping") ? "kiri" : undefined);
      for (const k of kotak) {
        const usul = kotak.length === 1 ? (dariNama ?? (potongan.length ? "belakang" : "depan")) : k.nama;
        tambahPotongan(c, alpha, k, namaBebas(usul));
      }
      tambahLembar(c, alpha);
    }
    gambarPotongan();
    tampilkanPeriksa();
  });
  if (lembar) pesan(utama()?.hewan
    ? "Lembar terbaca. Periksa tiap gambar, lalu pilih jenis hewannya."
    : "Lembar terbaca. Periksa tiap gambar.", true);
  else pesan("Gambar berhasil dipisahkan. Periksa gambarnya.", true);
}

// ---------- 2. periksa ----------
function ubah(p, aksi) {
  const s = p.asli, w = s.width, h = s.height;
  const putar = aksi === "putar";
  const c = kanvas(putar ? h : w, putar ? w : h);
  const x = c.getContext("2d");
  if (putar) { x.translate(c.width, 0); x.rotate(Math.PI / 2); }
  else { x.translate(c.width, 0); x.scale(-1, 1); }
  x.drawImage(s, 0, 0);
  const a = new Uint8Array(w * h);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++)
      a[putar ? i * h + (h - 1 - j) : j * w + (w - 1 - i)] = p.alpha[j * w + i];
  p.asli = c;
  p.alpha = a;
  delete p.pilihan;
  segarkan(p);
}

const bukaKuas = buatKuas(
  async (p, tanda) => {
    await sibuk(async () => {
      const alpha = await panggil("rapikan", { rgba: new Uint8Array(piksel(p.asli).data), w: p.asli.width,
        h: p.asli.height, alpha: p.alpha.slice(), kuas: tanda, isiCelah: $("#isiCelah").checked });
      if (!alpha) throw new Error("Hasilnya kosong. Coret bagian yang ingin disimpan dengan warna hijau.");
      p.alpha = alpha;
      delete p.pilihan;
      segarkan(p);
    });
  },
  () => gambarPotongan());

// peringatan sebelum memproses bila foto tidak cocok dengan klasifikasi
function periksaFoto() {
  const p = utama(), a = $("#awas");
  let teks = "";
  if (lembarHewan()) {
    if (jenis && !KELUARGA_HEWAN.includes(jenis.keluarga))
      teks = "Foto ini lembar hewan, tetapi klasifikasinya bukan hewan. Pilih jenis hewannya.";
  } else if (p && cetakan() === "katak")
    teks = "Foto katak tampak depan: mata, mulut, perut, dan jari diukur dari foto; punggung dan kaki belakang "
         + "dibentuk dari cetakan.";
  else if (p && jenis?.keluarga === "kaki4" && cetakan() === "hewan")
    teks = "Foto tampak depan: kepala diambil dari foto; badan, empat kaki, dan ekor dibentuk dari cetakan, "
         + "dengan warna bulu dari foto.";
  else if (p && ["kaki4", "ikan", "paus"].includes(jenis?.keluarga) && !jenis.ekor
           && p.asli.width < p.asli.height * 0.95)
    teks = "Foto ini tampaknya dari depan. Klasifikasi ini memerlukan foto dari samping; "
         + "bila diteruskan, hasil 3D dan gerakannya akan rusak.";
  if (p && cetakan() === "manusia")
    teks = p.asli.width > p.asli.height * 0.95
      ? "Cetakan manusia memerlukan foto seluruh badan, berdiri, dari depan. Foto ini terlalu lebar; periksa pemotongannya."
      : "Manusia berlapis: pakai foto seluruh badan dari depan dengan lengan agak terbuka. Sisi yang tidak terlihat "
        + "adalah perkiraan. Untuk wajah dan jari yang halus, pakai polygon 15.000 atau lebih.";
  if (jenis?.keluarga === "kaki4") $("#kotakKepala").hidden = cetakan() === "hewan";
  if (lembarHewan()) for (const id of ["kotakKepala", "kotakSerong", "kotakHewan"]) $("#" + id).hidden = true;
  aturMata().catch(e => pesan("Penanda mata gagal dimuat: " + e.message));
  a.textContent = teks;
  a.hidden = !teks;
}

// ---------- kartu periksa: satu kartu persegi per gambar ----------
const PILIHAN = [["pakai", "Pakai"], ["ragu", "Ragu"], ["tidak", "Tidak"]];
const aktif = p => p.nama !== "abaikan" && p.pilihan !== "tidak";
// petak detail yang benar-benar dibaca mesin; petak lain hanya arsip
const detailDipakai = () => lembarHewan() ? ["wajah_depan", "bahan"] : ["wajah_depan"];
const JUDUL_DETAIL = { wajah_depan: "Wajah depan", wajah_kiri: "Wajah samping", kulit: "Kulit", bahan: "Bahan",
  pose_kiri: "Pose serong kiri", pose_kanan: "Pose serong kanan" };

// isi gambar ditaruh di tengah bingkai 1:1
function persegi(sumber, [x, y, w, h], latar) {
  const s = 480, c = kanvas(s, s), g = c.getContext("2d");
  if (latar) { g.fillStyle = latar; g.fillRect(0, 0, s, s); }
  const k = s * 0.92 / Math.max(w, h);
  g.drawImage(sumber, x, y, w, h, (s - w * k) / 2, (s - h * k) / 2, w * k, h * k);
  return c;
}
function el(tag, kelas, teks) {
  const e = document.createElement(tag);
  if (kelas) e.className = kelas;
  if (teks) e.textContent = teks;
  return e;
}
function centang(teks, nilai, saatUbah) {
  const l = el("label", "cek"), c = document.createElement("input");
  c.type = "checkbox";
  c.checked = nilai;
  c.onchange = () => saatUbah(c.checked);
  l.append(c, el("span", "", teks));
  return l;
}
function tombolGanti(teks, saatPilih) {
  const l = el("label", "tombol-ganti-panel", teks), f = document.createElement("input");
  f.type = "file";
  f.accept = "image/png,image/jpeg,image/webp";
  f.hidden = true;
  f.onchange = () => saatPilih(f.files?.[0]);
  l.append(f);
  return l;
}
function pilihanTombol(daftar, terpilih, saatPilih) {
  const d = el("div", "pilihan-pakai");
  d.setAttribute("role", "group");
  for (const [nilai, teks] of daftar) {
    const b = el("button", nilai, teks);
    b.type = "button";
    b.setAttribute("aria-pressed", String(terpilih === nilai));
    b.onclick = () => saatPilih(nilai);
    d.append(b);
  }
  return d;
}

function nilaiKualitas(p, tempat) {
  const tulis = q => {
    const label = q.level === "good" ? "Baik" : q.level === "review" ? "Perlu dicek" : "Rendah";
    tempat.textContent = `Kualitas: ${label} (${q.score})`;
    tempat.title = q.warnings?.join(" ") ?? "";
    tempat.hidden = q.level === "good";          // hanya tampil bila ada yang perlu diperhatikan
    tempat.dataset.level = q.level;
  };
  if (p.mutu) return tulis(p.mutu);
  tempat.textContent = "Menilai kualitas…";
  panggil("nilai_referensi", { alpha: p.alpha, w: p.asli.width, h: p.asli.height })
    .then(q => tulis(p.mutu = q))
    .catch(() => { tempat.textContent = "Kualitas tidak dapat dinilai"; });
}

function kartuTampak(p, i) {
  const banyak = potongan.length > 1;
  const div = el("div", "potong");
  div.dataset.pilihan = p.pilihan ?? "";
  div.classList.toggle("utama-acuan", Boolean(p.utama));
  const judul = el("strong", "", LABEL[p.nama] + (p.pilihan ? " ✓" : ""));
  const kotak = kotakRapat(p);
  const gambar = persegi(p.canvas, kotak[2] > 0 ? kotak : [0, 0, p.canvas.width, p.canvas.height]);
  gambar.className = "papan";
  div.append(judul, gambar);
  if (banyak) {
    div.append(pilihanTombol(PILIHAN, p.pilihan, nilai => {
      p.pilihan = nilai;
      if (nilai !== "pakai") p.utama = false;
      gambarPotongan();
    }));
    div.append(centang("Acuan utama", Boolean(p.utama), v => {
      p.utama = v;
      if (v) p.pilihan = "pakai";
      gambarPotongan();
    }));
  }
  const pilih = document.createElement("select");
  pilih.setAttribute("aria-label", "Tampak");
  for (const n of NAMA) pilih.add(new Option(LABEL[n], n, false, n === p.nama));
  pilih.onchange = () => { p.nama = pilih.value; delete p.pilihan; p.utama = false; gambarPotongan(); };
  const tombol = el("div", "tombol");
  for (const [label, aksi, ket] of [["⟳", "putar", "Putar"], ["⇋", "balik", "Balik"], ["🖌", "kuas", "Rapikan latar"], ["✕", "hapus", "Hapus"]]) {
    const b = el("button", "", label);
    b.type = "button";
    b.title = ket;
    b.setAttribute("aria-label", ket);
    b.onclick = () => {
      if (aksi === "kuas") return bukaKuas(p);
      if (aksi === "hapus") potongan.splice(i, 1); else ubah(p, aksi);
      gambarPotongan();
    };
    tombol.append(b);
  }
  const kualitas = el("p", "kecil kualitas-acuan");
  nilaiKualitas(p, kualitas);
  div.append(pilih, tombol);
  if (lembar12Aktif && p.nama !== "abaikan") tombol.append(tombolGanti("Ganti", f => gantiTampilanUtama(p.nama, f)));
  div.append(kualitas);
  return div;
}

function kartuDetail(meta, dipakai) {
  const nama = meta.nama, kartu = el("div", "potong detail");
  kartu.append(el("strong", "", JUDUL_DETAIL[nama] ?? nama.replaceAll("_", " ")));
  const asli = nama === "wajah_depan" ? sumberDetail12.wajah_depan : nama === "bahan" ? sumberDetail12.bahan
    : sumberDetail12[nama];
  let gambar = null;
  if (asli) gambar = persegi(asli, [0, 0, asli.width, asli.height], "#e5e7eb");
  else {
    const q = pratinjauPanel12.find(x => x.nama === nama);
    if (q) {
      const c = kanvas(q.w, q.h);                        // petak utuh, tanpa dipotong
      c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(q.rgba), q.w, q.h), 0, 0);
      gambar = persegi(c, [0, 0, q.w, q.h], "#e5e7eb");
    }
  }
  if (gambar) kartu.append(gambar);
  if (meta.status === "perlu_diperiksa") kartu.append(el("p", "kecil", "Gambar tampak kosong atau samar."));
  if (dipakai) {
    kartu.dataset.pilihan = abaikanPanel12[nama] ? "tidak" : "pakai";
    kartu.append(pilihanTombol([PILIHAN[0], PILIHAN[2]], kartu.dataset.pilihan, nilai => {
      abaikanPanel12[nama] = nilai === "tidak";
      gambarPotongan();
    }));
    kartu.append(tombolGanti("Ganti gambar", f => gantiPanelDetail(nama, f)));
  }
  return kartu;
}

function gambarPotongan() {
  periksaFoto();
  $("#petaPindai").replaceChildren();
  $("#potongan").replaceChildren(...potongan.map(kartuTampak));
  const detail = lembar12Aktif ? auditPanelAktif.filter(x => x.kelompok === "detail") : [];
  const dipakai = detail.filter(x => detailDipakai().includes(x.nama));
  const arsip = detail.filter(x => !detailDipakai().includes(x.nama));
  $("#konfirmasiPanel").hidden = !dipakai.length;
  $("#daftarKonfirmasiPanel").replaceChildren(...dipakai.map(m => kartuDetail(m, true)));
  $("#panelArsip").hidden = !arsip.length;
  $("#daftarArsip").replaceChildren(...arsip.map(m => kartuDetail(m, false)));

  const tampak = potongan.filter(p => p.nama !== "abaikan");
  const belum = lembar12Aktif ? tampak.filter(p => !p.pilihan).length : 0;
  const utamaDipilih = tampak.filter(p => p.utama && aktif(p)).map(p => LABEL[p.nama]);
  $("#bilahPeriksa").hidden = potongan.length < 2;
  $("#ringkasanPanel").textContent = (lembar12Aktif
    ? (belum ? `${belum} dari ${tampak.length} belum dipilih` : "Semua sudah diperiksa") + " · " : "")
    + (utamaDipilih.length ? "Acuan utama: " + utamaDipilih.join(", ") : "Acuan utama: otomatis");
  $("#pakaiSemua").hidden = !belum;
  gambarTitik();
}
$("#pakaiSemua").onclick = () => {
  for (const p of potongan) if (p.nama !== "abaikan") p.pilihan ??= "pakai";
  gambarPotongan();
};

$("#pindai").onclick = () => sibuk(async () => {
  const p = utama();
  if (!p) throw new Error("Belum ada foto utama.");
  $("#teksProses").textContent = "Memindai kontur, bagian, dan kedalaman...";
  const peta = await panggil("peta", { rgba: rgba(p), w: p.asli.width, h: p.asli.height });
  $("#petaPindai").replaceChildren(...peta.map(({ nama, png }) => {
    const f = document.createElement("figure"), img = new Image(), t = document.createElement("figcaption");
    img.src = URL.createObjectURL(new Blob([png], { type: "image/png" }));
    img.alt = nama;
    t.textContent = nama;
    f.append(img, t);
    return f;
  }));
});

function tambahLembar(sumber, alpha) {
  const c = potong(sumber, 0, 0, sumber.width, sumber.height);
  c.className = "papan";
  let awal = null;
  const posisi = e => {
    const r = c.getBoundingClientRect();
    return [Math.max(0, Math.min(c.width, (e.clientX - r.left) * c.width / r.width)),
            Math.max(0, Math.min(c.height, (e.clientY - r.top) * c.height / r.height))];
  };
  const ulang = () => {
    const x = c.getContext("2d");
    x.clearRect(0, 0, c.width, c.height);
    x.drawImage(sumber, 0, 0);
    return x;
  };
  c.onpointerdown = e => { awal = posisi(e); c.setPointerCapture(e.pointerId); };
  c.onpointermove = e => {
    if (!awal) return;
    const [x1, y1] = posisi(e), x = ulang();
    x.strokeStyle = "#3b82f6";
    x.lineWidth = Math.max(3, c.width / 200);
    x.strokeRect(awal[0], awal[1], x1 - awal[0], y1 - awal[1]);
  };
  c.onpointerup = e => {
    if (!awal) return;
    const [x1, y1] = posisi(e);
    const x = Math.round(Math.min(awal[0], x1)), y = Math.round(Math.min(awal[1], y1));
    const w = Math.round(Math.abs(x1 - awal[0])), h = Math.round(Math.abs(y1 - awal[1]));
    awal = null;
    ulang();
    if (w < 20 || h < 20) return;
    tambahPotongan(sumber, alpha, { x, y, w, h }, namaBebas("depan"));
    gambarPotongan();
  };
  $("#lembar").append(c);
}

// ---------- mata hewan ----------
const perluMata = () => lembarHewan() && ["kaki4", "primata"].includes(jenis?.keluarga)
  && potongan.some(p => p.nama === "kiri") && form.elements.mode3d.value !== "astra";   // Astra tak perlu titik mata
let diingatkanMata = false;
async function aturMata() {
  const perlu = perluMata();
  $("#kotakMata").hidden = !perlu;
  if (!perlu) return;
  const depan = utama(), samping = potongan.find(p => p.nama === "kiri");
  const tampil = () => gambarMata({ samping, kotak: kotakRapat(samping), depan });
  tampil();
  if (depan.dekat && !depan.mataDepan) {           // usulan otomatis untuk foto wajah
    depan.mataDepan = [];
    const hasil = await panggil("mata", { rgba: new Uint8Array(piksel(depan.dekat).data),
      w: depan.dekat.width, h: depan.dekat.height });
    if (hasil && !depan.mataDepan.length) { depan.mataDepan = JSON.parse(hasil); tampil(); }
  }
}

// ---------- titik rangka ----------
const editor = buatEditorTitik($("#editorTitik"));
const utama = () => potongan.find(p => p.nama === "depan");
// foto serong: mobil memakai cetakan mobil, benda lain cetakan kotak
// manusia berlapis: otomatis untuk karakter manusia; untuk humanoid lain atas pilihan pengguna
const bisaManusia = () => ["humanoid", "primata"].includes(jenis?.keluarga);
const manusiaBerlapis = () => bisaManusia() && ($("#caraBentuk").value === "manusia"
  || ($("#caraBentuk").value === "auto" && ["OBJ-025", "OBJ-026"].includes(jenis.id)));
const pilihanPakaian = () => Object.fromEntries([...document.querySelectorAll("[data-manusia]")]
  .filter(e => e.value).map(e => [e.dataset.manusia, e.value]));
function aturManusia() {
  $("#kotakManusia").hidden = !bisaManusia();
  $("#kotakPakaian").hidden = !manusiaBerlapis();
  if (manusiaBerlapis()) $("#kotakSerong").hidden = true;
  else if (bisaManusia()) $("#kotakSerong").hidden = false;
}
// lembar hewan dibentuk dari semua tampaknya, tanpa cetakan
const lembarHewan = () => !!utama()?.hewan;
const KELUARGA_HEWAN = ["kaki4", "primata", "katak", "kadal", "kura", "burung", "burung_darat", "ikan", "paus",
  "pari", "belut", "laba"];
const cetakan = () => lembarHewan() ? null : jenis?.cetakan
  ?? (manusiaBerlapis() ? "manusia" : null)
  ?? (jenis?.keluarga === "katak" && katakDepan() ? "katak" : null)
  ?? (jenis?.keluarga === "kaki4" ? (hewanDepan() ? "hewan" : null) : $("#serong").value === "kotak" ? "kotak" : null);
// katak: foto depan lebih lebar daripada tinggi, foto dari atas lebih memanjang
function katakDepan() {
  const pilih = $("#sudutHewan").value, p = utama();
  if (pilih !== "auto") return pilih === "depan";
  return !p || p.asli.width > p.asli.height * 1.1;
}
// hewan berkaki empat: foto dari depan lebih tinggi daripada lebar, foto samping sebaliknya
function hewanDepan() {
  const pilih = $("#sudutHewan").value, p = utama();
  if (pilih !== "auto") return pilih === "depan";
  return !!p && !jenis.ekor && p.asli.width < p.asli.height * 0.95;
}
const gerakanJenis = () => !jenis ? [] : cetakan() === "kotak" ? ["Spin", "Lift", "Push"] : jenis.gerakan;
const paramJenis = () => ({
  keluarga: jenis.keluarga, foto: jenis.foto, gerakan: gerakanJenis(), opsi: opsiTemplat(jenis),
  kepala: cetakan() === "mobil" ? $("#hidung").value : cetakan() ? "otomatis" : $("#kepala").value,
  cetakan: cetakan(), jenis_mobil: jenis.jenis_mobil, sudut: $("#sudutFoto").value, jenis_id: jenis.id,
  kira: klasifikasi.kira(jenis, form.elements.bahan.value),
  ...(cetakan() === "manusia" && {
    manusia: pilihanPakaian(), daftar_bahan: klasifikasi.semuaBahan(), bahan_pakaian: form.elements.bahan.value,
  }),
});
const kunciTitik = () => [jenis.id, $("#kepala").value, cetakan(), $("#sudutFoto").value, $("#hidung").value].join("|");

async function siapkanTitik(p) {
  const kunci = kunciTitik();
  if (p.titik && p.kunciTitik === kunci) return;
  const teks = await panggil("titik", { rgba: rgba(p), w: p.asli.width, h: p.asli.height, param: JSON.stringify(paramJenis()) });
  p.titik = JSON.parse(teks);
  p.kunciTitik = kunci;
}

async function gambarTitik() {
  const p = utama();
  if (lembarHewan()) {                          // rangka dipasang otomatis dari semua tampak
    $("#judulTitik").textContent = "Lembar hewan tidak memerlukan titik";
    $("#editorTitik").hidden = true;
    return;
  }
  if (cetakan() === "katak") {                   // katak dikenali otomatis, tidak ada titik untuk digeser
    $("#judulTitik").textContent = "Cetakan katak tidak memerlukan titik";
    $("#editorTitik").hidden = true;
    return;
  }
  $("#judulTitik").textContent = cetakan() === "manusia"
    ? "Titik tubuh dan wajah (geser mata, mulut, dagu, atau sendi yang kurang pas)"
    : cetakan() === "hewan"
    ? "Garis leher (geser bila kepala terpotong salah, lalu proses lagi)"
    : cetakan()
    ? "Titik pencocokan foto (geser bila tekstur meleset, lalu proses lagi)"
    : "Periksa titik rangka (geser yang kurang pas)";
  const perlu = jenis && (cetakan() || form.elements.gerak.checked) && p && $("#kotakTitik").open;
  $("#editorTitik").hidden = !perlu;
  if (!perlu) return;
  try {
    await siapkanTitik(p);
    if (!Object.keys(p.titik.titik).length) {
      $("#editorTitik").hidden = true;
      return pesan("Jenis ini tidak punya titik rangka: seluruh objek bergerak sebagai satu benda.", true);
    }
    editor.pasang(p.canvas, kotakRapat(p), p.titik);
  } catch (e) {
    pesan("Titik rangka gagal dideteksi: " + e.message);
  }
}
$("#kotakTitik").addEventListener("toggle", gambarTitik);
form.elements.gerak.addEventListener("change", gambarTitik);
$("#kepala").addEventListener("change", gambarTitik);
for (const id of ["sudutFoto", "hidung"]) $("#" + id).addEventListener("change", gambarTitik);
$("#sudutHewan").addEventListener("change", () => { periksaFoto(); gambarTitik(); });
$("#serong").addEventListener("change", () => { isiPose(); gambarTitik(); });
$("#caraBentuk").addEventListener("change", () => { aturManusia(); periksaFoto(); gambarTitik(); });
$("#deteksiTitik").onclick = () => { const p = utama(); if (p) { delete p.titik; gambarTitik(); } };

// ---------- aturan ----------
const ANGKA = ["tekstur", "mutu", "tinggi_cm", "putaran"];
function bacaForm() {
  const p = {};
  for (const el of form.elements) {
    if (!el.name || el.tagName === "OUTPUT") continue;
    if (el.type === "radio" && !el.checked) continue;
    if (el.type === "checkbox") p[el.name] = el.checked;
    else p[el.name] = el.type === "range" || ANGKA.includes(el.name) ? Number(el.value) : el.value;
  }
  return p;
}
function isiForm(p) {
  for (const [k, v] of Object.entries(p)) {
    const el = form.elements[k];
    if (!el) continue;
    if (el.type === "checkbox") el.checked = v; else el.value = v;
  }
  angka();
  infoGaya();
}
function angka() {
  for (const r of form.querySelectorAll("input[type=range]")) r.parentElement.querySelector("output").value = r.value;
}
const awalForm = bacaForm();
angka();
// ---------- database karakter Astra ----------
let daftarAcuan = [];
let acuanDipilihSendiri = false;
// acuan yang modelnya dibangun dari database (py/figur.py), bukan dari foto
const punyaFigur = k => Boolean(k) && (k.bentuk === "hewan" || k.kode === "SA-088");
function tampilAcuan() {
  const k = daftarAcuan.find(a => a.kode === $("#acuanAstra").value);
  $("#acuanGambar").hidden = !k;
  if (k) {
    $("#acuanGambar").src = `data/astra_acuan/${k.kode}.jpg`;
    $("#acuanGambar").alt = `Gambar acuan ${k.nama}`;
  }
  $("#acuanCiri").textContent = !k ? "" : punyaFigur(k)
    ? `${k.ciri} Figur dari database: bentuk, proporsi, rangka, warna, dan pose mengikuti gambar acuan, bukan foto.`
    : `${k.ciri} Yang diambil dari acuan: warna, corak, dan jumlah kepala; bentuk dari foto Anda.`;
}
// kata nama karakter di deskripsi atau kotak cari memilih acuannya; pilihan tangan tidak ditimpa
function usulAcuan(teks) {
  if (acuanDipilihSendiri) return;
  const kalimat = ` ${teks.toLowerCase().replace(/[^a-z0-9-]+/g, " ")} `;
  let terbaik = null, panjang = 0;
  for (const a of daftarAcuan) for (const kata of a.kata)
    if (kata.length > panjang && kalimat.includes(` ${kata} `)) { terbaik = a; panjang = kata.length; }
  if (!terbaik) return;
  $("#acuanAstra").value = terbaik.kode;
  tampilAcuan();
}
fetch("data/astra_karakter.json").then(r => r.ok ? r.json() : null).then(data => {
  if (!data) return;
  daftarAcuan = data.karakter;
  const grup = new Map();
  for (const a of daftarAcuan) {
    if (!grup.has(a.kelompok)) grup.set(a.kelompok, Object.assign(document.createElement("optgroup"), { label: a.kelompok }));
    grup.get(a.kelompok).append(new Option(`${a.kode} ${a.nama}`, a.kode));
  }
  $("#acuanAstra").append(...grup.values());
}).catch(() => {});
$("#acuanAstra").addEventListener("change", () => { acuanDipilihSendiri = true; tampilAcuan(); });
$("#cari").addEventListener("change", e => usulAcuan(e.target.value));
$("#deskripsi").addEventListener("change", e => usulAcuan(e.target.value));

const infoGaya = () => {
  const astra = form.elements.mode3d.value === "astra";
  $("#kotakKarakter").hidden = !astra;
  tampilAcuan();
  const orang = jenis && ["humanoid", "primata"].includes(jenis.keluarga);
  $("#mode3dInfo").textContent = !astra ? "Astra berlaku untuk manusia, humanoid, dan hewan."
    : orang ? "Sayap, telinga, ekor, dan benda di luar badan dijadikan lempeng tipis. Tiap bagian hanya ikut satu tulang."
      : jenis && !KELUARGA_HEWAN.includes(jenis.keluarga)
        ? "Astra belum ada untuk jenis ini; model tetap dibuat dengan mesin Detail tanpa bulu 3D."
        : "Susunan bentuk mengikuti kelompok hewan. Perlu foto depan dan samping; burung terbang, reptil, katak, " +
          "laba-laba, dan pari juga perlu foto atas.";
};
form.addEventListener("change", e => { if (e.target.name === "mode3d") { infoGaya(); aturMata(); } });
form.addEventListener("input", e => { if (e.target.id !== "deskripsi") angka(); });
$("#deskripsi").addEventListener("change", () => {
  const { setelan, dikenali } = bacaDeskripsi($("#deskripsi").value);
  if (setelan.bahan && jenis) {                    // kata bahan pada deskripsi mengalahkan perkiraan
    form.elements.bahan.value = setelan.bahan;
    isiBahan(jenis);
  }
  isiForm(setelan);
  $("#dikenali").textContent = dikenali.length
    ? "Dikenali: " + dikenali.join(", ") + " (setelan sudah disesuaikan)"
    : $("#deskripsi").value ? "Tidak ada kata kunci yang dikenali; setelan tidak berubah." : "";
});
$("#reset").onclick = () => { acuanDipilihSendiri = false; isiForm(awalForm); };

// ---------- daftar centang pose ----------
function isiCentang(wadah, nama, tercentang) {
  wadah.replaceChildren(...nama.map(n => {
    const l = document.createElement("label"), c = document.createElement("input");
    c.type = "checkbox";
    c.value = n;
    c.checked = tercentang(n);
    l.append(c, n);
    return l;
  }));
}
const tercentang = id => [...$("#" + id).querySelectorAll("input:checked")].map(c => c.value);
document.querySelectorAll("[data-semua], [data-kosong]").forEach(b => b.onclick = () => {
  const id = b.dataset.semua ?? b.dataset.kosong;
  $("#" + id).querySelectorAll("input").forEach(c => { c.checked = "semua" in b.dataset; });
});
function isiPose() {
  const gerakan = gerakanJenis();
  // benda statis tidak perlu pose; tetap bisa dicentang bila diinginkan
  isiCentang($("#pilihPose"), gerakan, () => jenis.keluarga !== "statis" && cetakan() !== "kotak");
  $("#kotakPose").hidden = !gerakan.length || !form.elements.gerak.checked;
}
form.elements.gerak.addEventListener("change", () => {
  $("#kotakPose").hidden = !gerakanJenis().length || !form.elements.gerak.checked;
});

// ---------- 3. proses ----------
form.addEventListener("submit", async e => {
  e.preventDefault();
  if (!jenis) {
    aturMode("advanced");
    document.body.dataset.tab = "setelan";
    $("#s-jenis").scrollIntoView({ behavior: "smooth" });
    return pesan("Jenis objek belum dapat dipastikan otomatis. Pilih kategori dan sub-klasifikasi agar bentuk 3D tidak salah.", true);
  }
  if (lembar12Aktif) {
    const belum = potongan.filter(p => p.nama !== "abaikan" && !p.pilihan);
    if (belum.length) {
      $("#bilahPeriksa").scrollIntoView({ behavior: "smooth", block: "start" });
      return pesan(`${belum.length} gambar belum dipilih (Pakai / Ragu / Tidak). Bila semuanya benar, tekan "Pakai semua".`, true);
    }
  }
  const dipakai = potongan.filter(aktif);
  const nama = dipakai.map(p => p.nama);
  if (!nama.includes("depan")) return pesan("Gambar 'Depan' wajib dipakai.");
  // mesin hewan memerlukan depan, atas, dan salah satu samping; tanpanya hasil jauh lebih buruk
  const dibuang = n => potongan.some(p => p.nama === n && p.pilihan === "tidak") && !nama.includes(n);
  if (lembar12Aktif && lembarHewan() && (dibuang("atas") || (!nama.includes("kiri") && !nama.includes("kanan") && (dibuang("kiri") || dibuang("kanan")))))
    return pesan("Untuk hewan, Atas dan salah satu Samping tetap diperlukan. Pilih Ragu, bukan Tidak.", true);
  const ganda = nama.find((n, i) => nama.indexOf(n) !== i);
  if (ganda) return pesan(`Ada dua gambar berlabel '${LABEL[ganda]}'. Ubah salah satu.`);

  if (lembarHewan() && !KELUARGA_HEWAN.includes(jenis.keluarga)) {
    aturMode("advanced");
    $("#s-jenis").scrollIntoView({ behavior: "smooth" });
    return pesan("Foto ini terdeteksi sebagai hewan. Pilih klasifikasi hewan yang sesuai sebelum membuat 3D.", true);
  }

  const param = { ...bacaForm(), ...paramJenis(), gerakan: tercentang("pilihPose"), deskripsi: $("#deskripsi").value,
    acuan_utama: dipakai.filter(p => p.utama).map(p => p.nama),
    ragu: dipakai.filter(p => p.pilihan === "ragu").map(p => p.nama) };
  tahap("proses");
  if (perluMata()) {
    const mata = potongan.find(p => p.nama === "kiri").mata;
    if (mata) {
      param.titik_wajah = { mata_samping: mata };
      if (utama().mataDepan?.length === 2) param.titik_wajah.mata_depan = utama().mataDepan;
    } else if (!diingatkanMata) {
      diingatkanMata = true;
      aturMode("advanced");                       // kotak mata tersembunyi di Mode Simpel
      document.body.dataset.tab = "setelan";
      $("#kotakMata").scrollIntoView({ behavior: "smooth", block: "center" });
      return pesan("Ketuk dulu mata pada foto samping supaya wajahnya tidak ganda. Tekan lagi untuk melewati.");
    }
  }
  const dipilih = jenis;
  $("#ok").disabled = true;
  langkah(3);
  await sibuk(async () => {
    const tampilan = dipakai.map(p => ({ nama: p.nama, w: p.asli.width, h: p.asli.height, rgba: rgba(p) }));
    const p = utama();
    // figur dari database tidak membaca isi foto: lewati audit, titik rangka, dan corak
    const figur = param.mode3d === "astra" && punyaFigur(daftarAcuan.find(a => a.kode === param.acuan_astra));
    // Audit enam siluet lintas-sudut: peringatan, bukan penolakan otomatis.
    const enamNama = new Set(["depan", "belakang", "kiri", "kanan", "atas", "bawah"]);
    const dataEnam = tampilan.filter(v => enamNama.has(v.nama));
    const panelAudit = $("#hasilAuditKonsistensi");
    if (dataEnam.length >= 2 && !figur) {
      try {
        const auditLintas = await panggil("audit_konsistensi_enam_tampilan", { tampilan: dataEnam });
        const peringatan = auditLintas.warnings ?? [];
        panelAudit.hidden = false;
        panelAudit.replaceChildren();
        const judulAudit = document.createElement("strong");
        judulAudit.textContent = peringatan.length
          ? `${peringatan.length} indikasi perlu diperiksa`
          : "Tidak ditemukan konflik siluet yang jelas";
        const rincianAudit = document.createElement("p");
        rincianAudit.textContent = peringatan.length
          ? peringatan.map(x => x.message).join(" ")
          : "Pemeriksaan ukuran dan kemiripan siluet dasar selesai. Ini bukan jaminan kecocokan anatomi.";
        panelAudit.append(judulAudit, rincianAudit);
        panelAudit.dataset.status = auditLintas.status;
      } catch (err) {
        panelAudit.hidden = false;
        panelAudit.textContent = "Audit lintas-tampilan tidak tersedia: " + err.message + ". Lanjutkan hanya setelah memeriksa gambar secara manual.";
      }
    } else {
      panelAudit.hidden = true;
    }
    // pada cetakan, titik hanya dikirim bila sudah pernah dibuat (dan mungkin digeser)
    if (cetakan() === "katak" || lembarHewan() || figur) {
      // tidak ada titik rangka yang dikirim (figur sudah punya rangka sendiri)
    } else if (cetakan() ? p.titik && p.kunciTitik === kunciTitik() : param.gerak) {
      await siapkanTitik(p);
      param.titik = structuredClone(p.titik.titik);
    }
    if (p.dekat && !abaikanPanel12.wajah_depan) tampilan.push({ nama: "wajah_dekat", w: p.dekat.width, h: p.dekat.height,
      rgba: new Uint8Array(piksel(p.dekat).data) });
    if (p.petak && !abaikanPanel12.bahan) tampilan.push({ nama: "petak_bahan", w: p.petak.width, h: p.petak.height,
      rgba: new Uint8Array(piksel(p.petak).data) });
    // pilihan otomatis hanya untuk pori kulit manusia
    const corak = figur || (lembarHewan() && $("#corak").value === "auto") ? null : await ambilCorak?.(p.canvas);
    if (corak) {
      tampilan.push(corak.tampilan);
      param.corak_kuat = corak.kuat;
      param.corak_sasaran = corak.sasaran;
    }
    const hasil = await panggil("bangun", { tampilan, param });
    tahap("hasil");
    document.body.dataset.tab = "gerak";
    $("#s-gerak").hidden = $("#s-unduh").hidden = false;
    viewer ??= buatViewer($("#viewer"));
    await viewer.muat(hasil.glb, hasil.garis, riwayat.length > 0 && riwayat[versi].jenis === dipilih);
    daftarPose();
    riwayat.push({ hasil, param, foto: viewer.foto(), jenis: dipilih });
    // setelah ada hasil, deskripsi pindah ke panel aturan supaya mudah diubah
    $("#judulAturan").after($("#kotakDeskripsi"));
    versi = riwayat.length - 1;
    tampilkanInfo();
    if (param.cetakan) {                      // tampilkan titik pencocokan untuk dikoreksi
      $("#kotakTitik").open = true;
      gambarTitik();
    }
    $("#judulAturan").textContent = "Ubah aturan, lalu proses lagi";
    $("#ok").textContent = "Proses lagi";
    scrollTo({ top: 0, behavior: "smooth" });
  });
  $("#ok").disabled = false;
  langkah(riwayat.length ? 4 : 2);
});

// ---------- 4. hasil ----------
function daftarPose() {
  const nama = viewer.daftarPose();
  $("#jeda").checked = false;
  viewer.jeda(false);
  isiCentang($("#unduhPose"), nama, () => true);
  $("#kotakUnduhPose").hidden = !nama.length;
  if (!nama.length) {
    $("#pose").textContent = "Model ini dibuat tanpa gerakan.";
    return;
  }
  $("#pose").replaceChildren(...nama.map((n, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = n;
    b.className = i === 0 ? "aktif" : "";
    b.onclick = () => {
      $("#putar").checked = false;
      viewer.pose(i);
      [...$("#pose").children].forEach(x => x.classList.toggle("aktif", x === b));
    };
    return b;
  }));
}
$("#jeda").onchange = e => viewer?.jeda(e.target.checked);
$("#laju").oninput = e => { $("#o_laju").value = e.target.value + "×"; viewer?.laju(+e.target.value); };
const ACUAN_UTAMA = {
  samping: "Acuan utama: samping kiri–kanan. Tampak lain melengkapi lebar, lekuk, dan wajah.",
  depan: "Acuan utama: depan–belakang. Samping kiri–kanan melengkapi tebal dan lekuk.",
  atas: "Acuan utama: atas–bawah. Depan, belakang, dan samping melengkapi.",
  seimbang: "Dua pasang tampak sama dominan, jadi keduanya dipakai setara.",
};

const AMBANG_MIRIP = 90;
const PASANGAN = { depan: ["depan", "belakang"], samping: ["kiri", "kanan"], atas: ["atas", "bawah"] };
const NAMA_SISI = { depan: "Depan", belakang: "Belakang", kiri: "Kiri", kanan: "Kanan", atas: "Atas", bawah: "Bawah" };

// hasil putaran "potret model, cocokkan dengan acuan, perbaiki" (py/cocokkan.py)
function barisKemiripan(k) {
  const angka = x => x.toLocaleString("id", { maximumFractionDigits: 1 });
  const sisi = Object.keys(NAMA_SISI).filter(n => n in k.akhir);
  const baris = [`Kemiripan dengan gambar acuan setelah ${k.putaran} putaran (awal → akhir): ` +
    sisi.map(n => `${NAMA_SISI[n]} ${angka(k.awal[n])} → ${angka(k.akhir[n])}%`).join(", ") + "."];
  const rata = h => angka(sisi.reduce((t, n) => t + h[n], 0) / sisi.length);
  baris.push(`Rata-rata tiap putaran: ${k.riwayat.map(rata).join(" → ")}% (target ${AMBANG_MIRIP}%, naik 1% tiap putaran). ` +
    "Perbaikan hanya dipakai bila tidak ada sisi yang turun.");
  const kurang = sisi.filter(n => k.akhir[n] < AMBANG_MIRIP);
  if (!kurang.length) {
    baris.push(`Semua sisi sudah di atas ${AMBANG_MIRIP}%.`);
    return baris;
  }
  baris.push(`Masih di bawah ${AMBANG_MIRIP}%: ${kurang.map(n => NAMA_SISI[n]).join(", ")}. ` +
    (k.alasan === "batas putaran" ? "Berhenti di batas putaran." : "Berhenti karena nilainya sudah hampir tidak bisa naik lagi."));
  const beda = Object.entries(k.acuan_cocok).filter(([p, v]) => v < AMBANG_MIRIP && PASANGAN[p].some(n => kurang.includes(n)));
  if (beda.length)
    baris.push("Gambar acuannya sendiri tidak sama bentuk: " +
      beda.map(([p, v]) => `${PASANGAN[p].join("–")} hanya cocok ${angka(v)}%`).join(", ") +
      ". Satu model 3D tidak bisa persis sama dengan keduanya; samakan pose antargambar untuk nilai lebih tinggi.");
  return baris;
}

function tampilkanInfo() {
  const { hasil, jenis: j } = riwayat[versi];
  const s = hasil.statistik;
  const [x, y, z] = s.ukuran_cm;
  const baris = [
    `${j.l3} · ${s.polygon.toLocaleString("id")} ${s.jenis} · ${s.verteks.toLocaleString("id")} verteks · ` +
    `${s.segitiga_glb.toLocaleString("id")} segitiga di GLB · ${s.tertutup_rapat ? "tertutup rapat" : "ada celah"} · ` +
    `${x} × ${y} × ${z} cm · ${s.tulang} sendi · ${s.gerakan} gerakan · ${s.helai ? `bulu 3D ${s.helai.toLocaleString("id")} helai · ` : ""}${s.tampilan.length ? "tampak: " + s.tampilan.map(n => s.acuan && s.acuan !== "depan" ? LABEL[n].replace(" (utama)", "") : LABEL[n]).join(", ") : "bentuk dari database"}`];
  if (s.cetakan?.jenis === "manusia") {
    const k = s.cetakan.kenali;
    const luar = k.luar === "mantel" ? "mantel, " : "";
    const bawah = { panjang: "celana panjang", pendek: "celana pendek", rok: "rok" }[k.bawah];
    const lengan = { panjang: "lengan panjang", pendek: "lengan pendek", tanpa: "tanpa lengan" }[k.lengan];
    baris.push(`Manusia berlapis, dikenali: kepala ${k.rambut}, ${lengan}, ${luar}${bawah}, ` +
      `${k.sepatu === "sepatu" ? "bersepatu" : "kaki telanjang"}. Bila ada yang keliru, ubah di "Cara membentuk" lalu proses lagi.`);
    baris.push(`${s.cetakan.terfoto}% permukaan memakai foto; sisanya (terutama belakang) perkiraan dari warna foto dan bahan.`);
  } else if (s.cetakan?.jenis === "katak")
    baris.push(`Cetakan katak: ${s.cetakan.jari} ujung jari dan ${s.cetakan.mata_terbaca ? "kedua mata" : "perkiraan letak mata"} `
      + `dari foto; ${s.cetakan.terfoto}% permukaan memakai foto, punggung dan bagian tersembunyi adalah perkiraan.`);
  else if (s.kepala_mata)
    baris.push("Kepala dipatok pada mata yang ditandai: dua mata dan dua telinga.");
  else if (s.cetakan?.jenis === "hewan")
    baris.push(`Cetakan hewan: wajah dari foto (${s.cetakan.terfoto}% permukaan); badan, kaki, dan ekor dari cetakan.`);
  else if (s.cetakan)
    baris.push(`Cetakan ${s.cetakan.jenis}: garis luar cocok ${s.cetakan.cocok}%, sudut kamera ${Math.abs(s.cetakan.sudut)}°. ` +
      `${s.cetakan.terfoto}% permukaan memakai foto (termasuk cerminannya); sisanya diisi warna dan gambar tiruan.`);
  if (s.astra)
    baris.push((s.acuan_astra?.bertekstur
      ? "Model Astra: bentuk bersendi dengan warna dan tekstur yang diambil dari gambar acuan."
      : "Model Astra: bentuk bersendi yang simetris dengan warna rata, tanpa tekstur foto.") +
      (s.lempeng.length ? ` Bagian di luar badan dibuat sebagai ${s.lempeng.length} lempeng tipis.` : ""));
  if (s.proporsi)
    baris.push(s.proporsi.keterangan);
  if (s.acuan_astra)
    baris.push(s.acuan_astra.keterangan);
  if (s.pindaian)
    baris.push(`Pindaian tiga pasang tampak: depan–belakang ${s.pindaian.depan}%, samping kiri–kanan ${s.pindaian.samping}%, ` +
      `atas–bawah ${s.pindaian.atas}% (100% = paling dominan).`);
  const { param } = riwayat[versi];
  const sebut = daftar => daftar.map(n => LABEL[n]).join(", ");
  if (param.acuan_utama?.length)
    baris.push(param.cetakan
      ? "Acuan utama pilihan Anda tidak berpengaruh pada cara bentuk ini (cetakan hanya membaca tampak depan/belakang)."
      : "Acuan utama pilihan Anda: " + sebut(param.acuan_utama) + ".");
  else if (s.acuan in ACUAN_UTAMA) baris.push(ACUAN_UTAMA[s.acuan]);
  if (s.lengan_kunci)
    baris.push("Lengan tidak bisa dipisahkan dari badan (memegang benda, menyatu dengan sayap / jubah, atau ada anggota tambahan), jadi lengan tidak digerakkan supaya pakaian tidak melar, dan gerakan lengan (menembak, melambai, dll.) tidak dibuat. Untuk itu, pakai gambar depan dengan kedua tangan kosong dan terpisah dari badan (pose A).");
  if (param.ragu?.length && !param.cetakan) baris.push("Ditandai ragu (hanya pelengkap): " + sebut(param.ragu) + ".");
  if (s.kemiripan) baris.push(...barisKemiripan(s.kemiripan));
  if (s.siluet)
    baris.push(`Penyempurnaan: kecocokan garis luar ${s.siluet.awal}% → ${s.siluet.akhir}% (${s.siluet.putaran} putaran).`);
  for (const m of s.miring ?? [])
    baris.push(m.dipakai
      ? `Tampak miring: sudut ${m.sudut}°, kecocokan ${m.kecocokan}%, dipakai pada ${m.dipakai} polygon.`
      : `Tampak miring tidak dipakai (kecocokan ${m.kecocokan}%). Pastikan pose dan objeknya sama dengan tampak depan.`);
  $("#statistik").replaceChildren(...baris.map(t => Object.assign(document.createElement("div"), { textContent: t })));
  $("#riwayat").replaceChildren(...riwayat.map((r, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = i === versi ? "aktif" : "";
    const img = new Image();
    img.src = r.foto;
    img.alt = "";
    b.append(img, `Versi ${i + 1}: ${r.hasil.statistik.polygon} ${r.hasil.statistik.jenis}`);
    b.onclick = async () => {
      versi = i;
      isiForm(r.param);
      $("#serong").value = r.param.cetakan === "kotak" ? "kotak" : "lurus";
      $("#caraBentuk").value = r.param.cetakan === "manusia" ? "manusia"
        : ["humanoid", "primata"].includes(r.param.keluarga) ? "siluet" : "auto";
      for (const e of document.querySelectorAll("[data-manusia]")) e.value = r.param.manusia?.[e.dataset.manusia] ?? "";
      aturManusia();
      if (r.param.keluarga === "kaki4") $("#sudutHewan").value = r.param.cetakan === "hewan" ? "depan" : "samping";
      if (r.param.keluarga === "katak") $("#sudutHewan").value = r.param.cetakan === "katak" ? "depan" : "samping";
      isiCentang($("#pilihPose"), gerakanJenis(), n => r.param.gerakan.includes(n));
      $("#deskripsi").value = r.param.deskripsi;
      await viewer.muat(r.hasil.glb, r.hasil.garis, false);
      daftarPose();
      tampilkanInfo();
    };
    return b;
  }));
}

function unduh(data, nama) {
  const a = document.createElement("a");
  a.href = typeof data === "string" ? data : URL.createObjectURL(new Blob([data]));
  a.download = nama;
  a.click();
  if (typeof data !== "string") setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
async function unduhModel(format) {
  const { hasil } = riwayat[versi];
  const ada = viewer.daftarPose(), pilih = tercentang("unduhPose");
  if (ada.length && !pilih.length) return pesan("Centang minimal satu pose yang akan diunduh.");
  if (format === "glb" && pilih.length === ada.length) return unduh(hasil.glb, `model-v${versi + 1}.glb`);
  await sibuk(async () => {
    const saat = $("#jeda").checked ? { [viewer.aktif()]: viewer.saat() } : {};
    const berkas = await panggil("ekspor", { nomor: hasil.nomor, jenis: format,
      nama: JSON.stringify(pilih), saat: JSON.stringify(saat) });
    if (!berkas) throw new Error("Versi ini sudah dikeluarkan dari memori. Proses lagi untuk mengunduhnya.");
    unduh(berkas.data, `model-v${versi + 1}${berkas.akhiran.includes(".") ? "-" : "."}${berkas.akhiran}`);
  });
}
for (const format of ["glb", "obj", "stl", "ply"]) $("#u-" + format).onclick = () => unduhModel(format);
$("#u-png").onclick = () => unduh(viewer.foto(), `model-v${versi + 1}.png`);

// ---------- simpan dan buka proyek ----------
function alphaKeGambar(p) {
  const c = kanvas(p.asli.width, p.asli.height), x = c.getContext("2d");
  const img = x.createImageData(c.width, c.height);
  p.alpha.forEach((a, i) => img.data.set([a, a, a, 255], i * 4));
  x.putImageData(img, 0, 0);
  return c.toDataURL("image/png");
}
async function gambarDariUrl(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const c = kanvas(img.width, img.height);
  c.getContext("2d").drawImage(img, 0, 0);
  return c;
}
$("#simpanCheckpoint").onclick = async () => {
  if (versi < 0 || !riwayat[versi]?.hasil?.nomor) return pesan("Belum ada model yang dapat disimpan.");
  await sibuk(async () => {
    const data = await panggil("ekspor_checkpoint_geometri", { nomor: riwayat[versi].hasil.nomor });
    if (!data) throw new Error("Checkpoint tidak tersedia di memori. Proses model kembali.");
    unduh(data, `checkpoint-geometri-v${versi + 1}.zip`);
    pesan("Checkpoint geometri berhasil disiapkan. Simpan file ZIP ini sebagai cadangan geometri.", true);
  });
};
function proyekKeData() {
  return {
    aplikasi: "gambar3d", jenis: jenis?.id ?? null, lembar12Aktif, kepala: $("#kepala").value,
    sudut: { sudutFoto: $("#sudutFoto").value, hidung: $("#hidung").value, serong: $("#serong").value,
             sudutHewan: $("#sudutHewan").value, caraBentuk: $("#caraBentuk").value,
             ...Object.fromEntries([...document.querySelectorAll("[data-manusia]")].map(e => [e.id, e.value])) },
    deskripsi: $("#deskripsi").value,
    aturan: bacaForm(), pose: tercentang("pilihPose"),
    potongan: potongan.map(p => ({ nama: p.nama, asli: p.asli.toDataURL("image/png"), alpha: alphaKeGambar(p),
      titik: p.titik ?? null, kunciTitik: p.kunciTitik ?? null, dekat: p.dekat?.toDataURL("image/png") ?? null,
      hewan: p.hewan ?? false, pilihan: p.pilihan ?? null, utama: Boolean(p.utama),
      petak: p.petak?.toDataURL("image/png") ?? null })),
  };
}
function bytesKeBase64(bytes) {
  let biner = "";
  const langkah = 0x8000;
  for (let i = 0; i < bytes.length; i += langkah)
    biner += String.fromCharCode(...bytes.subarray(i, i + langkah));
  return btoa(biner);
}
function base64KeBytes(teks) {
  const biner = atob(teks), hasil = new Uint8Array(biner.length);
  for (let i = 0; i < biner.length; i++) hasil[i] = biner.charCodeAt(i);
  return hasil;
}
$("#simpanProyek").onclick = $("#simpanProyek2").onclick = async () => {
  await sibuk(async () => {
    const proyek = proyekKeData();
    let checkpoint = null;
    if (versi >= 0 && riwayat[versi]?.hasil?.nomor) {
      const bytes = await panggil("ekspor_checkpoint_geometri", { nomor: riwayat[versi].hasil.nomor });
      if (bytes) checkpoint = bytesKeBase64(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
    }
    const paket = { aplikasi: "gambar3d", jenisPaket: "proyek-lengkap", versiPaket: 1,
      proyek, checkpointGeometri: checkpoint,
      catatanCheckpoint: checkpoint ? "Cadangan geometri disertakan dan divalidasi saat dibuka; model aktif tetap dibangun ulang dari foto dan parameter." :
        "Tidak ada model aktif saat penyimpanan; foto dan parameter proyek tetap disimpan." };
    unduh(new TextEncoder().encode(JSON.stringify(paket)), "proyek-gambar3d-lengkap.json");
    pesan(checkpoint ? "Paket proyek dan cadangan geometri berhasil disimpan." :
      "Paket proyek tersimpan. Belum ada geometri aktif untuk disertakan.", true);
  });
};
$("#bukaProyek").onclick = () => $("#berkasProyek").click();
$("#berkasProyek").onchange = async e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  await sibuk(async () => {
    $("#teksProses").textContent = "Membuka proyek...";
    const paket = JSON.parse(await file.text());
    if (paket.aplikasi !== "gambar3d") throw new Error("Ini bukan file proyek Gambar3D.");
    const data = paket.jenisPaket === "proyek-lengkap" ? paket.proyek : paket;
    if (paket.jenisPaket === "proyek-lengkap" && paket.versiPaket !== 1)
      throw new Error("Versi paket proyek tidak didukung.");
    if (!data?.potongan?.length) throw new Error("Proyek tidak berisi foto referensi.");
    let infoCheckpoint = null, modelDipulihkan = null;
    if (paket.jenisPaket === "proyek-lengkap" && paket.checkpointGeometri) {
      const bytes = base64KeBytes(paket.checkpointGeometri);
      try {
        infoCheckpoint = await panggil("validasi_checkpoint_geometri", { data: bytes });
        modelDipulihkan = await panggil("pulihkan_checkpoint_geometri", { data: bytes });
      } catch (e) { console.warn("Cadangan geometri tidak dapat dipulihkan; foto proyek tetap dibuka.", e); }
    }
    const baru = [];
    for (const d of data.potongan) {
      const asli = await gambarDariUrl(d.asli), a = piksel(await gambarDariUrl(d.alpha)).data;
      const p = { asli, alpha: new Uint8Array(asli.width * asli.height), nama: NAMA.includes(d.nama) ? d.nama : "abaikan" };
      for (let i = 0; i < p.alpha.length; i++) p.alpha[i] = a[i * 4];
      segarkan(p);
      if (d.dekat) p.dekat = await gambarDariUrl(d.dekat);
      if (d.hewan) p.hewan = true;
      if (d.petak) p.petak = await gambarDariUrl(d.petak);
      p.pilihan = d.pilihan ?? (d.diperiksa ? "pakai" : undefined);
      p.utama = Boolean(d.utama);
      baru.push([p, d]);
    }
    $("#kepala").value = data.kepala;
    lembar12Aktif = Boolean(data.lembar12Aktif);
    if (data.jenis) klasifikasi.pilihId(data.jenis);
    for (const [id, v] of Object.entries(data.sudut ?? {})) $("#" + id).value = v;
    aturManusia();
    isiPose();
    isiForm(data.aturan);
    $("#deskripsi").value = data.deskripsi;
    if (jenis) isiCentang($("#pilihPose"), gerakanJenis(), n => data.pose.includes(n));
    potongan.splice(0, potongan.length, ...baru.map(([p, d]) => {
      if (d.titik) Object.assign(p, { titik: d.titik, kunciTitik: d.kunciTitik });
      return p;
    }));
    tampilkanPeriksa();
    gambarPotongan();
    if (modelDipulihkan) {
      tahap("hasil");
      document.body.dataset.tab = "gerak";
      $("#s-gerak").hidden = $("#s-unduh").hidden = false;
      viewer ??= buatViewer($("#viewer"));
      await viewer.muat(modelDipulihkan.glb, modelDipulihkan.garis, false);
      daftarPose();
      riwayat.push({ hasil: modelDipulihkan, param: modelDipulihkan.param ?? bacaForm(), foto: viewer.foto(), jenis });
      versi = riwayat.length - 1;
      tampilkanInfo();
      $("#judulAturan").textContent = "Ubah aturan, lalu proses lagi";
      $("#ok").textContent = "Proses lagi";
      pesan(`Proyek dan mesh berhasil dipulihkan ke viewer (${modelDipulihkan.vertex_count.toLocaleString("id-ID")} verteks, ${modelDipulihkan.face_count.toLocaleString("id-ID")} muka). Rig dan klip animasi tidak termasuk checkpoint ini.`, true);
    } else if (infoCheckpoint) {
      pesan(`Foto dan parameter proyek dipulihkan. Cadangan geometri terverifikasi (${infoCheckpoint.vertex_count.toLocaleString("id-ID")} verteks, ${infoCheckpoint.face_count.toLocaleString("id-ID")} muka), tetapi tidak kompatibel untuk pemulihan langsung; proses ulang model dari foto.`, true);
    } else if (paket.jenisPaket === "proyek-lengkap") pesan(paket.catatanCheckpoint || "Proyek berhasil dibuka.", true);
  });
};
function tampilkanPeriksa() {
  $("#s-unggah").hidden = true;
  $("#s-periksa").hidden = false;
  form.hidden = false;
  if (document.body.dataset.tahap !== "hasil") tahap("periksa");
}

$("#sudut").onclick = e => {
  if (!e.target.dataset.v) return;
  $("#putar").checked = false;
  viewer?.lihat(e.target.dataset.v);
};
$("#garis").onchange = e => viewer?.tampilGaris(e.target.checked);
$("#putar").onchange = e => viewer?.putarOtomatis(e.target.checked);
$("#viewer").addEventListener("disentuh", () => { $("#putar").checked = false; });
$("#tab").onclick = e => { if (e.target.dataset.tab) document.body.dataset.tab = e.target.dataset.tab; };

// ---------- pemilihan file ----------
$("#berkas").onchange = e => { terima(e.target.files); e.target.value = ""; };
$("#baru").onclick = $("#baru2").onclick = () => location.reload();
addEventListener("beforeunload", e => { if (riwayat.length) e.preventDefault(); });
$("#tambahFile").onclick = () => $("#berkas").click();
for (const acara of ["dragenter", "dragover", "dragleave", "drop"]) {
  $("#jatuh").addEventListener(acara, e => {
    e.preventDefault();
    $("#jatuh").classList.toggle("seret", acara === "dragenter" || acara === "dragover");
    if (acara === "drop") terima(e.dataTransfer.files);
  });
}

// kilap dan kelogaman mengikuti bahan
function isiBahan(j) {
  const b = klasifikasi?.bahanDari(j, form.elements.bahan.value);
  if (b) isiForm({ kasar: Math.round(b.kasar * 20) / 20, metal: Math.round(b.logam * 20) / 20 });
}
form.elements.bahan.addEventListener("change", () => jenis && isiBahan(jenis));

buatKlasifikasi(baru => {
  jenis = baru;
  if (baru) {
    isiForm(saranBentuk(baru));
    const { bahan } = bacaDeskripsi($("#deskripsi").value).setelan;
    if (bahan) form.elements.bahan.value = bahan;
    isiBahan(baru);
  }
  aturManusia();
  isiPose();
  infoGaya();
  for (const p of potongan) delete p.titik;
  periksaFoto();
  gambarTitik();
}).then(k => { klasifikasi = k; if (jenis) isiBahan(jenis); }).catch(e => pesan("Data klasifikasi gagal dimuat: " + e.message));

let ambilCorak = null;
pasangAcuan(pesan).then(f => { ambilCorak = f; })
  .catch(() => pesan("Database prompt dan corak tidak termuat. Cek folder data/."));
