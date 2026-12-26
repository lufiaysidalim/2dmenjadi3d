# Rancangan: manusia 3D dari satu foto depan

Berkas mesin: `py/manusia.py`. Semua Python (NumPy, SciPy, OpenCV), berjalan di browser, tanpa API AI.

## 1. Skema

    Foto depan
      -> potong latar
      -> titik tubuh + wajah (bisa digeser pengguna)
      -> kenali pakaian, rambut, alas kaki (bisa diganti pengguna)
      -> bentuk tiap bagian dan tiap lapisan dari TEMPLAT, ukurannya dibaca dari foto
      -> tekstur: depan dari foto; samping, belakang, atas, bawah dari warna foto + BAHAN
      -> rangka, bobot, gerakan, kain jatuh dan berayun
      -> GLB

**Mengapa tidak seperti balon:** cara lama menggelembungkan garis luar foto, sehingga samping selalu rata.
Di sini foto tidak menentukan bentuk 3D-nya. Foto hanya memberi **ukuran** (lebar bahu, panjang lengan,
panjang mantel) dan **warna**. Bentuk dari samping dan belakang (dada, punggung, pantat, hidung, tumit)
berasal dari templat anatomi.

## 2. Dua basis pengetahuan

| Basis | Isi | Lokasi |
|---|---|---|
| Templat bentuk | potongan melintang tiap bagian tubuh dan lapisan pakaian | kode: `manusia.py`, `hewan.py`, `cetakan.py` |
| Bahan dan tekstur | pola, kekasaran, kilap, besar butir, variasi warna (32 bahan) | `data/pengetahuan.json`, `docs/Basis_Pengetahuan.xlsx` |

Ya, templat memang perlu disusun per klasifikasi. Satu templat tidak bisa dipakai untuk semua bentuk.

| Klasifikasi | Cara membentuk saat ini |
|---|---|
| Manusia dewasa dan anak | templat manusia berlapis (otomatis) |
| Robot, elf, golem, primata | ikut garis luar foto; templat manusia bisa dipilih |
| Hewan berkaki empat, foto depan | cetakan hewan |
| Mobil | cetakan mobil |
| Naga, burung, ikan, serangga, tanaman, mesin, dan lain-lain | ikut garis luar foto; **belum punya templat khusus** |

Bahan: kulit manusia, kain, denim, wol, kulit samak, rambut, bulu binatang, bulu kucing, bulu unggas,
sisik ikan, sisik reptil, sisik ular, sisik naga, kulit amfibi, kulit monster, kayu, besi, karet, dan
lainnya. Pilih lewat **Bahan permukaan**, atau tulis di deskripsi (mis. "jaket kulit", "denim", "sisik naga").

## 3. Kepala dan wajah

- **Kepala**: bentuk tengkorak, pipi, rahang, dan dagu dari templat; tinggi dan lebarnya dari posisi mata
  dan dagu.
- **Mata**: rongga mata cekung, bola mata terpisah. Selaput putih, iris, pupil, dan titik pantul dilukis;
  terang gelapnya mengikuti wajah di foto. Alis dan kelopak dilukis di kulit.
- **Hidung**: batang, ujung, dan cuping menonjol ke depan, sehingga terlihat dari samping.
- **Mulut**: bibir atas, celah, bibir bawah.
- **Warna wajah**: diambil dari foto, bayangannya diratakan sebagian.
- **Telinga** (perkiraan penuh): tinggi dari garis alis sampai bawah hidung, agak miring ke belakang,
  tepi bergulung dan cekungan di tengah.
- **Rambut**: botak, pendek, sebahu, panjang, kuncir, topi, atau tudung. Atas dan belakang tumbuh dari
  garis rambut; helainya mengalir dari ubun-ubun. Rambut panjang tergerai di depan punggung baju, punya tebal.

## 4. Tangan dan jari

- Telapak pipih yang menyempit di pergelangan, lima jari, tiap jari tiga ruas (46 : 30 : 24) dengan
  benjolan buku jari.
- Panjang berbeda: tengah > manis > telunjuk > kelingking. Posisi netral sedikit menekuk (7, 13, 9 derajat)
  dan sedikit merenggang.
- **Ibu jari berbeda**: pangkalnya dekat pergelangan, menyerong sekitar 45 derajat keluar, lebih gemuk,
  dan menekuk ke arah jari lain (bukan sejajar).
- Telapak menghadap depan atau ibu jari menghadap depan ditentukan dari lebar tangan di foto.
- Jari tidak digerakkan sendiri-sendiri; seluruh tangan mengikuti pergelangan.

## 5. Pakaian: lapisan, sendi, dan gravitasi

Urutan lapisan dari dalam: kulit -> celana / rok -> baju -> sabuk dan kerah -> mantel -> tudung.
Tiap lembar pakaian punya permukaan luar, permukaan dalam (lebih gelap), dan tepi, sehingga batas antar
lapisan tegas. Mantel terbuka di depan mengikuti bukaan pada foto.

- **Sendi**: siku, bahu, lutut, dan pangkal paha dibobot halus di antara dua tulang, dengan lipatan kain
  di dekat siku, lutut, dan ujung celana.
- **Ujung mantel dan rok**: empat tulang tambahan (depan kiri, depan kanan, belakang kiri, belakang
  kanan). Arahnya tiap frame = gravitasi + dorongan paha dan betis + ayunan berpegas (tertinggal lalu
  melambai).
- **Lengan dan celana**: melekat mengikuti anggota badan, dengan jarak tebal kain.

## 6. Sisi yang tidak terlihat

1. Warna dasar tiap tinggi badan diambil dari foto pada tinggi yang sama.
2. Di atasnya diberi pola bahan yang diproyeksikan dari tiga arah, ditambah butiran dari foto.
3. Jahitan, kelim, belahan belakang, dan saku ditambahkan sebagai warna dan relief (normal map).
4. Wajah, kancing, dan logo depan tidak disalin ke belakang.
5. Jika ada foto belakang, foto itu dipakai untuk permukaan belakang.

## 7. Batasan

- Sisi samping, belakang, atas, dan bawah tetap **perkiraan**. Satu foto depan tidak memuat informasi itu.
  Saku, ransel, sulaman, atau kepangan di belakang tidak mungkin diketahui.
- Foto yang cocok: satu orang, seluruh badan, berdiri, dari depan, lengan agak terbuka. Foto duduk, miring,
  atau tangan menempel badan akan salah.
- Pengenalan pakaian dan wajah memakai aturan warna dan proporsi, jadi bisa keliru. Perbaiki lewat
  **Cara membentuk** dan titik wajah.
- Gerak kain adalah pendekatan berbasis tulang, bukan simulasi fisika. Saat jongkok atau duduk, lutut bisa
  menembus sisi mantel.
- Kemiripan wajah hanya kuat dari depan; dari samping bentuk hidung dan dagu adalah bentuk umum.
- Kacamata, janggut tebal, perhiasan, senjata, dan baju zirah belum dibentuk sebagai benda 3D sendiri.
- Polygon 2.000 diminta menghasilkan sekitar 2.700, karena jumlah bagiannya banyak. Untuk wajah dan jari
  yang halus pakai 15.000 atau lebih.

## 8. Tahap berikutnya

1. Templat naga / monster (sayap, ekor, tanduk, sisik timbul).
2. Templat hewan untuk foto samping, dan templat burung.
3. Aksesori terpisah: kacamata, ransel, senjata, zirah.
4. Foto kedua dari samping untuk mengunci profil hidung, perut, dan rambut.
