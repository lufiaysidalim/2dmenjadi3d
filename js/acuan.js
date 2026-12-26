// Gambar acuan 12 kotak: penyusun prompt untuk pembuat gambar, dan database corak bahan dari foto.
const $ = s => document.querySelector(s);
const data = n => new URL(`../data/${n}`, import.meta.url);

export function susunPrompt({ kostum, ciri, bahan, tambahan }) {
  const t = (tambahan || "").trim();
  return `Buat SATU gambar acuan 2D untuk dijadikan model 3D. Ikuti tata letak gambar acuan yang saya lampirkan.

SUBJEK
- Orang dewasa memakai ${kostum || "[nama kostum]"}.
- Kepala: ${ciri || "[ciri tudung / kepala]"}.
- Bahan dan warna: ${bahan || "[bahan dan warna]"}.
- Anggota tambahan: ${t || "tidak ada"}.
- Wajah terlihat utuh, tidak tertutup bagian kostum.

TATA LETAK
- Gambar mendatar 4:3, 4 kolom x 3 baris = 12 kotak sama besar, dipisah garis tipis.
- Judul kotak di bagian atas tiap kotak, persis seperti gambar acuan.
- Orang, wajah, kostum, warna, dan proporsi HARUS SAMA di semua kotak.

ISI KOTAK
1. Tampak depan, seluruh badan.
2. Tampak belakang, seluruh badan.
3. Tampak atas, lurus dari atas, pose berdiri sama (bukan berbaring).
4. Samping kiri, seluruh badan, menghadap ke KIRI gambar.
5. Samping kanan, seluruh badan, menghadap ke KANAN gambar.
6. Tampak bawah, lurus dari bawah, pose berdiri sama (bukan berbaring).
7. Close up wajah dari depan.
8. Close up wajah dari samping kiri.
9. Close up kulit, memenuhi kotak.
10. Close up bahan kostum, datar, memenuhi kotak, tanpa latar.
11. Pose melangkah, serong depan kiri: lengan KANAN dan kaki KANAN ke DEPAN, lengan KIRI dan kaki KIRI ke BELAKANG.
12. Semua anggota gerak${t ? " (termasuk " + t + ")" : ""} terentang ke samping, serong depan kanan.

ATURAN UNTUK KOTAK 1, 2, 4, 5
- Pose A yang persis sama: berdiri tegak, lengan turun miring 30 derajat dari badan, kaki selebar bahu.
- Ada celah jelas antara lengan dan badan serta antara kedua kaki.
- Tinggi badan sama persis, kepala dan telapak kaki pada garis yang sama.
- Proyeksi ortografis, kamera lurus setinggi pinggang, tanpa perspektif.
- Seluruh badan dan anggota tambahan masuk kotak, tidak terpotong.

LATAR DAN CAHAYA
- Latar polos abu-abu muda (#E6E6E6), tanpa garis kisi, tanpa bayangan lantai.
- Cahaya rata dari depan, tanpa bayangan keras.
- Tanpa tulisan lain, tanpa watermark.

Resolusi setinggi mungkin (minimal 2304 x 1728).`;
}

export function susunPromptHewan({ kostum, ciri, bahan, tambahan }) {
  return `Buat SATU gambar acuan 2D seekor hewan untuk dijadikan model 3D. Ikuti tata letak gambar acuan yang saya lampirkan.

SUBJEK
- Hewan: ${kostum || "[nama hewan]"}.
- Ciri kepala: ${ciri || "[bentuk kepala, telinga, mata, moncong]"}.
- Bulu / kulit dan warna: ${bahan || "[bahan dan warna]"}.
- Anggota khusus: ${(tambahan || "").trim() || "tidak ada"}.

TATA LETAK
- Gambar mendatar 4:3, 4 kolom x 3 baris = 12 kotak sama besar, dipisah garis tipis.
- Hewan, warna, corak, dan proporsi HARUS SAMA di semua kotak.

ISI KOTAK
1. Tampak depan, seluruh badan.
2. Tampak belakang, seluruh badan.
3. Tampak atas, lurus dari atas.
4. Samping kiri, kepala menghadap ke KIRI gambar.
5. Samping kanan, kepala menghadap ke KANAN gambar.
6. Tampak bawah, lurus dari bawah.
7. Close up wajah dari depan.
8. Close up wajah dari samping kiri.
9. Close up telapak kaki / cakar.
10. Close up bulu atau kulit, memenuhi kotak, tanpa latar.
11. Pose bergerak, serong depan kiri.
12. Pose lain, serong depan kanan.

ATURAN UNTUK KOTAK 1 SAMPAI 6 (PALING PENTING)
- Pose yang PERSIS SAMA di keenam kotak: berdiri alami dan diam (hewan berkaki empat menapak empat kaki, burung berdiri dengan sayap terlipat kecuali sedang dibuat terbang). Jangan duduk di satu kotak lalu berjalan di kotak lain.
- Ular atau hewan panjang: posisi tubuh yang sama di semua kotak.
- Proyeksi ortografis tanpa perspektif; seluruh badan, ekor, dan sayap masuk kotak.
- Ada celah jelas antar kaki, antara ekor dan badan.
- Tanpa dahan, batu, alas, atau benda lain.

LATAR DAN CAHAYA
- Latar polos abu-abu muda (#E6E6E6); untuk hewan putih pakai abu-abu sedang (#9A9A9A).
- Tanpa bayangan lantai, tanpa garis kisi, tanpa tulisan, tanpa watermark.
- Cahaya rata dari depan.

Resolusi setinggi mungkin (minimal 2304 x 1728).`;
}

export async function pasangAcuan(pesan) {
  const ambil = async n => (await fetch(data(n))).json();
  const [{ daftar: karakter }, { daftar: tekstur }] = await Promise.all([ambil("prompt.json"), ambil("tekstur.json")]);

  const pilih = $("#acuanKarakter");
  pilih.append(...karakter.map(k => new Option(k.nama, k.id)));
  const isian = ["kostum", "ciri", "bahan", "tambahan"];
  const hewan = () => $("#acuanJenis").value === "hewan";
  const tulis = () => {
    $("#acuanPrompt").value = (hewan() ? susunPromptHewan : susunPrompt)(
      Object.fromEntries(isian.map(n => [n, $("#acuan_" + n).value])));
  };
  const petunjuk = isian.map(n => [$("#acuan_" + n).placeholder, $("#acuan_" + n).previousSibling.textContent]);
  $("#acuanJenis").onchange = () => {
    $("#acuanContoh").hidden = hewan();
    pilih.value = "";
    const h = [["mis. harimau", "Nama hewan"], ["mis. telinga bulat, moncong pendek", "Ciri kepala"],
      ["mis. bulu jingga bergaris hitam", "Bulu / kulit dan warna"], ["mis. ekor panjang", "Anggota khusus"]];
    isian.forEach((n, i) => {
      const kotak = $("#acuan_" + n);
      [kotak.placeholder, kotak.previousSibling.textContent] = hewan() ? h[i] : petunjuk[i];
      kotak.value = "";
    });
    tulis();
  };
  pilih.onchange = () => {
    const k = karakter.find(x => x.id === pilih.value);
    for (const n of isian) $("#acuan_" + n).value = k ? k[n] : "";
    tulis();
  };
  for (const n of isian) $("#acuan_" + n).oninput = tulis;
  tulis();
  $("#salinPrompt").onclick = async () => {
    try {
      await navigator.clipboard.writeText($("#acuanPrompt").value);
      pesan("Prompt disalin. Lampirkan juga gambar acuan kosongnya.", true);
    } catch {
      $("#acuanPrompt").select();
      pesan("Salin teks prompt yang sudah disorot.", true);
    }
  };

  const corak = $("#corak");
  corak.append(new Option("Otomatis: pori kulit sesuai warna kulit foto", "auto"));
  for (const [jenis, judul] of [["kulit_manusia", "Kulit manusia"], ["kulit_kostum", "Kulit kostum & makhluk"], ["kulit_hewan", "Bulu & sisik hewan (foto asli)"], ["bahan", "Bahan lain"]]) {
    const kelompok = document.createElement("optgroup");
    kelompok.label = judul;
    kelompok.append(...tekstur.filter(t => t.jenis === jenis).map(t => new Option(t.nama, t.id)));
    corak.append(kelompok);
  }
  const contoh = t => {
    $("#contohCorak").hidden = !t;
    if (t) $("#contohCorak").src = data(t.file);
  };
  corak.onchange = () => contoh(tekstur.find(x => x.id === corak.value));

  // petak foto terpilih sebagai piksel, untuk dikirim ke mesin Python.
  // foto: kanvas tampak depan (latar transparan), dipakai oleh pilihan otomatis
  return async foto => {
    let t = tekstur.find(x => x.id === corak.value);
    if (corak.value === "auto") t = kulitTerdekat(tekstur, foto);
    contoh(t);
    if (!t) return null;
    const bmp = await createImageBitmap(await (await fetch(data(t.file))).blob());
    const c = document.createElement("canvas");
    c.width = bmp.width; c.height = bmp.height;
    const x = c.getContext("2d");
    x.drawImage(bmp, 0, 0);
    return { kuat: t.kuat, sasaran: t.sasaran || "bahan", tampilan: { nama: "corak", w: c.width, h: c.height,
      rgba: new Uint8Array(x.getImageData(0, 0, c.width, c.height).data) } };
  };
}

// kulit manusia di database yang warnanya paling dekat dengan kulit pada foto; null bila tidak ada kulit
function kulitTerdekat(tekstur, foto) {
  const px = foto.getContext("2d").getImageData(0, 0, foto.width, foto.height).data;
  let r = 0, g = 0, b = 0, n = 0, semua = 0;
  for (let i = 0; i < px.length; i += 4) {
    if (px[i + 3] < 128) continue;
    semua++;
    const [R, G, B] = [px[i], px[i + 1], px[i + 2]];
    const y = 0.299 * R + 0.587 * G + 0.114 * B;
    const cr = (R - y) * 0.713 + 128, cb = (B - y) * 0.564 + 128;
    if (y < 80 || cr < 137 || cr > 175 || cb < 90 || cb > 127) continue;
    r += R; g += G; b += B; n++;
  }
  if (n < 0.04 * semua) return null;
  const rata = [r / n, g / n, b / n];
  const jarak = t => {
    const w = parseInt(t.warna[0].slice(1), 16);
    return Math.hypot((w >> 16) - rata[0], ((w >> 8) & 255) - rata[1], (w & 255) - rata[2]);
  };
  return tekstur.filter(t => t.otomatis).sort((a, b) => jarak(a) - jarak(b))[0] || null;
}
