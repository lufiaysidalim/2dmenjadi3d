# Rancangan Gambar3D

## 1. Alur
```mermaid
flowchart TD
  B[Unggah] --> C[Pisahkan latar dan tampak]
  C --> D[Periksa: nama tampak, kuas, peta pindai]
  D --> A[Klasifikasi 3 tingkat + deskripsi]
  A --> E[Typologi + polygon + pose + titik rangka] --> F[Proses]
  F --> G[Viewer 360, gerakan, riwayat]
  G -->|ubah setelan| F
  G --> H[Unduh GLB / OBJ / STL / PLY]
```

## 2. Berkas
| Berkas | Tugas |
|---|---|
| `index.html`, `css/style.css` | antarmuka, tiga tata letak |
| `js/app.js` | alur, unggah, potongan, riwayat, unduh |
| `js/klasifikasi.js` | menu bertingkat, pencarian, anjuran foto |
| `js/editor.js` | geser titik rangka, kuas latar |
| `js/deskripsi.js` | kata kunci deskripsi → setelan |
| `js/viewer.js` | three.js: putar, sudut pandang, animasi |
| `js/worker.js` | menjalankan Python (Pyodide) |
| `py/cetakan.py` | cetakan mobil/kotak untuk foto serong: cari sudut kamera, cocokkan, proyeksikan foto |
| `data/klasifikasi.json` | 94 entri dari Excel + 11 entri KENDARAAN: keluarga rangka, foto, gerakan |
| `py/pindai.py` | GrabCut, kontur, bayangan, peta pindai |
| `py/views.py` | latar polos, pemisahan dan penamaan sisi |
| `py/mesher.py` | volume 3D, mesh quad, tekstur |
| `py/templat.py` | letak titik rangka per keluarga |
| `py/gerak.py`, `py/mekanik.py`, `py/pose.py` | gerakan hewan, mekanik, humanoid |
| `py/rangka.py` | sendi humanoid dan bobot kulit |
| `py/properti.py` | kursi, kasur, pistol, sniper, palu |
| `py/alur.py`, `py/jembatan.py` | menyatukan proses, penghubung JavaScript |
| `py/miring.py` | sudut tampak miring dan teksturnya |
| `py/export.py` | GLB, OBJ, STL, PLY |
| `py/ekspor_pose.py` | unduhan per pose |

## 3. Pemindaian dan pembentukan (tanpa AI)
1. **Latar**: warna polos atau GrabCut, bisa dikoreksi dengan kuas.
2. **Kontur dalam**: tepi kuat di dalam siluet menandai batas antar bagian.
3. **Penggembungan**: persamaan Poisson di dalam siluet; kontur dalam menahan
   tinggi sehingga bagian terpisah. Dengan foto samping/atas, ketebalan dibaca langsung.
4. **Relief dari bayangan**: beda terang-gelap pada beberapa skala.
5. **Surface nets**: quad murni, tertutup rapat, jumlah mendekati target (2.000–50.000).
6. **Penyempurnaan berulang** (0, 10, 25, atau 60 putaran): verteks tepi ditarik ke
   garis luar foto utama, pergeserannya diratakan, lalu kecocokan siluet diukur.
   Berhenti sendiri bila tidak membaik lagi. Yang diperbaiki garis luar, bukan sisi
   yang tidak difoto.
7. **Tekstur** atlas 6 petak dan **normal map**.
8. **Tampak miring**: model diputar ke ratusan sudut, siluet dan terang-gelapnya
   dibandingkan dengan foto. Foto dipasang pada quad yang terlihat lebih tegak dari
   sudut itu; bercak kecil dan warna yang bertolak belakang dibuang. Bila hanya satu
   foto miring, cerminannya mengisi sisi seberang (mengandaikan objek simetris).

"Lihat hasil pemindaian" menampilkan peta kontur, bagian (superpiksel),
kedalaman, dan arah permukaan.

## 4. Rangka dan gerakan
Setiap entri klasifikasi menunjuk satu **keluarga**:

- **Humanoid/primata**: 17 sendi, inverse kinematics, benda pendukung.
- **Berantai**: kaki empat, burung, ikan, paus, pari, belut, kadal, kura, katak,
  laba-laba, serangga, kupu, ulat, kepiting, lobster, lipan, gurita, ubur-ubur,
  anemon, bintang laut, tanaman, lengan robot.
- **Mekanik**: engsel, geser, tuas, katup, lipat, pegas, roda, kunci, roda gigi,
  engkol, piston, kipas, pompa, konveyor, kendaraan, mesin, jam.
- **Statis**: putar, angkat, dorong.

Templat ditempelkan ke siluet memakai titik terjauh mengikuti bentuk tubuh;
roda dan roda gigi dicari dengan Hough circle. Semua titik bisa digeser.

## 5. Batasan
- Bagian yang tidak difoto **ditebak**. Dari satu foto, sisi belakang dan
  ketebalan adalah perkiraan.
- Tanpa AI, kedalaman hanya berasal dari bentuk siluet, kontur, dan bayangan;
  cekungan dalam dan bagian yang saling menutupi tidak terbaca.
- Anggota badan yang menempel di foto menyatu dan ikut tertarik saat bergerak.
- Satu keluarga rangka dipakai banyak spesies; gerakannya pendekatan, bukan
  studi gerak tiap hewan. Tidak ada rangka jari atau ekspresi wajah.
- Titik rangka otomatis bisa meleset pada pose miring; geser di editor.
- Pendeteksian mekanik mengandaikan foto lurus dari depan atau samping.
- Tampak miring hanya menambah tekstur. Uji sudutnya memakai gambar buatan; foto
  nyata (perspektif, cahaya berbeda) bisa kurang tepat dan meninggalkan sambungan.
- Nama tampak ditebak dari ukuran potongan; "miring" harus dipilih sendiri.

## 6. Status uji
- `tests/test_mesin.py` membangun model untuk semua 105 entri dari **siluet
  buatan** dan memeriksa mesh tertutup serta setiap gerakan bergerak.
- Antarmuka diuji di Chromium pada ukuran PC, HP tegak, dan HP mendatar.
- Belum diuji di GitHub Pages sungguhan, di perangkat HP fisik, dan dengan foto
  nyata untuk sebagian besar klasifikasi.
- Cetakan manusia berlapis (`manusia.py`, lihat `RANCANGAN_MANUSIA.md`): 123/123 kasus uji mesin lulus, termasuk empat
  variasi pakaian; diuji di browser pada ukuran PC dan HP.
