// Pilihan bertingkat dari data/klasifikasi.json (dibuat dari Excel).
const $ = s => document.querySelector(s);

const ANJURAN = {
  depan: "Foto dari <b>depan</b>, lurus, seluruh objek terlihat.",
  samping: "Foto dari <b>samping</b> persis, seluruh badan terlihat, kaki tidak saling menempel.",
  serong: "Foto <b>serong depan</b> (depan agak ke samping) paling baik: seluruh mobil terlihat, latar polos.",
  atas: "Foto dari <b>atas</b> tegak lurus, <b>kepala di bagian atas gambar</b>.",
};
const TAMBAHAN = {
  humanoid: " Pose A atau T: lengan dan kaki tidak menempel.",
  primata: " Lengan dan kaki terentang, tidak menempel.",
  burung: " Sayap <b>terbentang</b> ke kiri dan kanan.",
  gurita: " Lengan terurai ke bawah.",
  engsel: " Daun pintu menghadap kamera.",
  kaki4: " Foto dari <b>depan</b> juga bisa: kepala diambil dari foto, badan dan kaki dibentuk dari cetakan.",
};

const unik = a => [...new Set(a)];

export async function buatKlasifikasi(berubah) {
  const data = await (await fetch(new URL("../data/klasifikasi.json", import.meta.url))).json();
  const ilmu = await (await fetch(new URL("../data/pengetahuan.json", import.meta.url))).json();
  for (const e of data) e.kira = ilmu.entri[e.id];
  const bahan = $("[name=bahan]");
  for (const [kode, b] of Object.entries(ilmu.bahan)) bahan.add(new Option(b.nama, kode));
  const pilih = [$("#l1"), $("#l2"), $("#l3")];
  let aktif = null;

  function isi(tingkat, pakai) {
    const nilai = [pilih[0].value, pilih[1].value, pilih[2].value];
    for (let i = tingkat; i < 3; i++) {
      const cocok = data.filter(e => [e.l1, e.l2].slice(0, i).every((v, k) => v === pilih[k].value));
      const opsi = unik(cocok.map(e => e["l" + (i + 1)]));
      pilih[i].replaceChildren(...opsi.map(v => new Option(v, v)));
      // hanya satu pilihan: langsung dipakai; lebih dari satu: minta pengguna memilih
      if (opsi.length > 1 && !pakai) pilih[i].add(new Option("— pilih —", "", true, true), 0);
      else pilih[i].value = pakai && opsi.includes(nilai[i]) ? nilai[i] : opsi[0];
      pilih[i].disabled = opsi.length === 1;
      if (!pilih[i].value) {
        for (let j = i + 1; j < 3; j++) { pilih[j].replaceChildren(); pilih[j].disabled = true; }
        break;
      }
    }
    tampil();
  }

  function tampil() {
    aktif = data.find(e => e.l1 === pilih[0].value && e.l2 === pilih[1].value && e.l3 === pilih[2].value) ?? null;
    const info = $("#infoJenis");
    info.replaceChildren();
    if (aktif) {
      for (const [judul, teks] of [["Contoh", aktif.contoh], ["Struktur", aktif.struktur], ["Gerak", aktif.gerak],
                                   ["Rig", aktif.rig], ["Catatan", aktif.catatan]]) {
        if (!teks) continue;
        const div = document.createElement("div"), b = document.createElement("b");
        b.textContent = judul + ": ";
        div.append(b, teks);
        info.append(div);
      }
      const cip = document.createElement("div");
      cip.className = "cip";
      cip.append(...aktif.gerakan.map(g => Object.assign(document.createElement("span"), { textContent: g })));
      info.append(cip);
      // yang tidak terlihat di foto diperkirakan dari klasifikasi
      const k = aktif.kira, b = ilmu.bahan[k.bahan], rinci = document.createElement("details");
      rinci.open = true;
      rinci.append(Object.assign(document.createElement("summary"), { textContent: "Perkiraan dari klasifikasi" }));
      for (const [judul, teks] of [["Bahan", `${b.nama}: ${b.tekstur}`], ["Belakang", k.belakang], ["Atas", k.atas],
                                   ["Bawah", k.bawah], ["Samping", k.samping], ["Bagian dan sendi", k.sendi]]) {
        const div = document.createElement("div");
        div.append(Object.assign(document.createElement("b"), { textContent: judul + ": " }), teks);
        rinci.append(div);
      }
      info.append(rinci);
    }
    $("#anjuran").innerHTML = aktif
      ? ANJURAN[aktif.foto] + (TAMBAHAN[aktif.keluarga] ?? "")
      : "Pilih sampai sub-klasifikasi; anjuran sudut foto muncul di sini.";
    $("#kotakKepala").hidden = aktif?.foto !== "samping";
    $("#kotakSudut").hidden = !aktif?.cetakan;
    const katak = aktif?.keluarga === "katak";
    $("#kotakHewan").hidden = !["kaki4", "katak"].includes(aktif?.keluarga);
    const sudut = $("#sudutHewan").options;
    sudut[1].text = katak ? "Depan (duduk, menghadap kamera)" : "Depan (berdiri atau duduk)";
    sudut[2].text = katak ? "Dari atas" : "Samping, berdiri";
    if (katak) $("#anjuran").textContent = "Foto katak dari depan (duduk, kedua mata dan keempat kaki terlihat) "
      + "memberi hasil paling mirip. Foto dari atas juga bisa.";
    $("#kotakSerong").hidden = !!aktif?.cetakan || aktif?.keluarga === "kaki4";
    berubah(aktif);
  }

  pilih[0].onchange = () => isi(1);
  pilih[1].onchange = () => isi(2);
  pilih[2].onchange = tampil;

  // pencarian berdasarkan contoh objek
  const kata = new Map();
  for (const e of data)
    for (const c of e.contoh.split(",").map(s => s.trim()).filter(Boolean))
      if (!kata.has(c.toLowerCase())) kata.set(c.toLowerCase(), e);
  $("#daftarContoh").append(...[...kata.keys()].sort().map(k => new Option(k)));
  function pilihEntri(e) {
    pilih[0].value = e.l1;
    isi(1);
    pilih[1].value = e.l2;
    isi(2);
    pilih[2].value = e.l3;
    tampil();
  }
  $("#cari").addEventListener("change", ev => {
    const t = ev.target.value.trim().toLowerCase();
    if (!t) return;
    const e = kata.get(t) ?? data.find(d => (d.contoh + " " + d.l3 + " " + d.l2).toLowerCase().includes(t));
    if (e) pilihEntri(e);
  });

  isi(0);
  // keterangan yang dikirim ke mesin: bahan (boleh diganti pengguna) dan perkiraan bentuk
  const kira = (e, ganti) => {
    const k = e.kira, t = k.tambah, kode = ganti || k.bahan;
    return { bahan: ilmu.bahan[kode], bentuk: k.bentuk, isi: k.isi, tambah: t,
             lain: ganti ? null : ilmu.bahan[t.lain] ?? null, kepala: ganti ? null : ilmu.bahan[t.kepala] ?? null };
  };
  const bahanDari = (e, ganti) => ilmu.bahan[ganti || e.kira.bahan];
  return { ambil: () => aktif, data, kira, bahanDari, semuaBahan: () => ilmu.bahan, pilihId: id => pilihEntri(data.find(e => e.id === id)) };
}

// bentuk awal yang disarankan: benda pipih/buatan tidak digembungkan seperti makhluk hidup
const BENTUK_KELUARGA = { engsel: [0.1, 0.6], gigi: [0.1, 0.7], jam: [0.15, 0.7], geser: [0.2, 1], kunci: [0.2, 0.8],
  konveyor: [0.3, 1], lipat: [0.3, 1], tuas: [0.3, 1], mesin: [0.3, 1], engkol: [0.4, 1], piston: [0.5, 1] };
const BENTUK_KELOMPOK = { Arsitektur: [0.15, 1.2], Furnitur: [0.2, 1] };
export function saranBentuk(e) {
  let [bulat, tebal] = BENTUK_KELUARGA[e.keluarga] ?? BENTUK_KELOMPOK[e.l2] ?? [1, 1];
  // untuk benda putar, kotak, dan pipih ketebalannya diambil dari basis pengetahuan
  if (["putar", "kotak", "pipih"].includes(e.kira?.bentuk)) tebal = Math.min(2, Math.max(0.2, e.kira.rasio));
  return { bulat, tebal, bahan: "" };
}

// opsi tambahan templat (mis. ada ekor, jumlah sayap) = semua kunci selain kolom baku
const BAKU = ["kira", "id", "l1", "l2", "l3", "contoh", "struktur", "gerak", "rig", "animasi", "catatan", "keluarga", "foto", "gerakan"];
export const opsiTemplat = e => Object.fromEntries(Object.entries(e).filter(([k]) => !BAKU.includes(k)));
