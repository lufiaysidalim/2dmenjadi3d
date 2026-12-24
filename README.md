# Gambar3D — 2D ke 3D (GLB) langsung di browser

Pilih klasifikasi objek, unggah foto, lalu dapatkan model 3D bertulang yang bisa
diputar 360° dan diunduh. Semua dikerjakan Python di browser Anda: **tanpa API
dan tanpa model AI**, dan foto tidak dikirim ke server.

File utama aplikasinya: **`index.html`**.

## Pasang di GitHub Pages
1. Buat repository baru (**Public**) di github.com, misalnya `gambar3d`.
2. **Add file → Upload files**, lalu seret **seluruh isi** folder ini
   (`index.html` harus di paling atas, bukan di dalam subfolder).
3. **Commit changes**.
4. **Settings → Pages → Deploy from a branch → main / (root) → Save**.
5. Tunggu 1–2 menit, buka `https://NAMA_ANDA.github.io/gambar3d/`.

Coba di komputer sendiri: `python -m http.server 8000`, lalu buka
http://localhost:8000 (klik ganda pada `index.html` tidak akan jalan).
Pemakaian pertama butuh internet untuk mengunduh Python dan pustakanya.

## Cara pakai
1. **Unggah** satu gambar berisi beberapa tampak, beberapa file, atau tampak depan saja.
2. **Periksa** potongan per tampak (depan, belakang, samping kiri/kanan, atas, bawah,
   miring). Ganti namanya bila salah; rapikan latar dengan kuas.
3. **Klasifikasi & deskripsi**: pilih Kategori → Klasifikasi → Sub-klasifikasi (atau cari
   contoh, mis. "kucing"), lalu tulis deskripsi.
4. Atur **typologi, polygon, pose**, dan **penyempurnaan berulang**, lalu **OK, buat 3D**.
5. Putar modelnya 360°, coba posenya. Ubah aturan dan **Proses lagi** sampai cocok;
   versi lama ada di riwayat.
6. **Unduh** semua atau sebagian pose. **Simpan proyek** agar bisa dilanjutkan nanti.

## Menyiapkan foto
- Seluruh objek terlihat, lurus, sedikit perspektif, resolusi 1000 px atau lebih.
- Latar polos atau transparan paling rapi; latar rumit dipisah dengan GrabCut.
- **Kaki, lengan, atau sayap jangan saling menempel** — bagian yang menempel di
  foto akan menyatu di model.
- Foto **samping** untuk hewan berkaki dan ikan; foto **atas** (kepala di atas)
  untuk serangga, laba-laba, cicak, kura-kura, gurita kecil, dan sejenisnya.
- Sisi lain boleh ditambahkan (satu lembar atau file `belakang.png`, `kiri.png`, …):

| Sisi | Arah gambar |
|---|---|
| belakang | dilihat dari belakang |
| kiri | depan objek di kanan gambar |
| kanan | depan objek di kiri gambar |
| atas | depan objek di bawah gambar |
| bawah | depan objek di atas gambar |

## Foto serong (mobil dan benda kotak)

- **Mobil:** pilih kategori **KENDARAAN → Mobil**, lalu *Sudut foto mobil* (bawaan:
  serong depan). Cetakan mobil (badan + 4 roda) dicocokkan ke foto, lalu foto
  ditempelkan. Satu foto sudah cukup; potongan lain tidak dipakai.
- **Gedung, lemari, kardus:** pilih *Sudut foto → Serong, benda berbentuk kotak*.
- Bila tekstur meleset, geser titik di *Titik pencocokan foto*, lalu **Proses lagi**.
- Sisi yang tidak terfoto dicerminkan; bagian yang tetap tak terlihat (misalnya
  belakang mobil) diisi warna badan dan gambar tiruan, bukan bentuk asli mobil Anda.
- Benda bebas (makhluk, orang) tetap memakai foto lurus sesuai anjuran.

## Tampak miring
Foto sudut 3/4 dipakai untuk **tekstur** sisi yang tidak terlihat dari depan. Sudut
kameranya dicari otomatis dari siluet. Objek dan posenya harus sama dengan foto depan;
kalau kecocokannya rendah, foto itu tidak dipakai. Sudutnya bisa diisi manual di
Setelan lanjutan. Foto miring tidak mengubah bentuk atau ketebalan.

## Hasil
- **GLB** bertekstur, normal map, rangka, dan pose terpilih sebagai animasi.
  GLB hanya menyimpan segitiga, jadi quad tersimpan sebagai 2 segitiga.
- **OBJ (.zip)**, **STL** (mm, untuk cetak 3D), **PLY**: model diam pada tiap pose
  terpilih. Pose yang sedang dijeda diambil persis seperti yang tampil; lainnya
  diambil di tengah gerakan.

Daftar pose tiap klasifikasi: [docs/POSE.md](docs/POSE.md)

## Tampilan layar
- **PC**: klasifikasi dan setelan di kiri, 3D di tengah, gerakan dan unduh di kanan.
- **HP mendatar**: 3D di kiri setinggi layar, kontrol bertab di kanan.
- **HP tegak**: 3D di atas, tab Gerakan / Setelan / Unduh di bawahnya.

## Mengubah klasifikasi
Edit Excel, sesuaikan tabel pemetaan di `alat/excel_ke_json.py`, lalu:

    pip install openpyxl
    python alat/excel_ke_json.py File.xlsx

## Uji mesin (untuk pengembang)
    pip install numpy scipy opencv-python-headless
    python tests/test_mesin.py

Rancangan dan batasan: [docs/RANCANGAN.md](docs/RANCANGAN.md) · Lisensi: [KREDIT.md](KREDIT.md)

## Hewan berkaki empat dari foto depan

Foto kucing, anjing, dan hewan lain yang tampak depan (berdiri atau duduk) memakai **cetakan hewan**: kepala dan wajah
diambil dari foto, sedangkan badan, empat kaki, dan ekor dibentuk dari cetakan dengan warna bulu dari foto. Corak di
badan dan proporsi kaki tidak bisa persis, karena tidak terlihat dari depan. Pilihan **Tampak foto hewan** bisa diubah
bila deteksi otomatisnya keliru.

## Perkiraan bagian yang tidak terlihat

`data/pengetahuan.json` berisi perkiraan untuk tiap klasifikasi: bahan dan teksturnya, isi tiap sisi, bentuk dasar, dan
sendi. Yang dipakai saat memproses: corak dan kilap bahan, isi sisi belakang (tanpa menyalin wajah), bentuk dasar
(benda putar, kotak, pipih), rambut dan ujung kaki pada sosok tegak, serta perut terang pada foto dari atas. Uraian lain
(misalnya telinga, saku, atau lampu) adalah keterangan acuan dan belum dibentuk otomatis.

Untuk mengubahnya, sunting `docs/Basis_Pengetahuan.xlsx`, jalankan `python alat/excel_ke_pengetahuan.py`, lalu unggah
`data/pengetahuan.json`.
