# Uji Gambar3D melalui GitHub Pages (v0.3.26)

## Pemeriksaan setelah deployment
1. Pastikan label aplikasi menunjukkan `v0.3.26`.
2. Klik **Advanced** dan pastikan panel pengaturan lanjutan terbuka; klik kembali untuk Mode Simpel.
3. Klik **Pilih gambar dari perangkat** dan pastikan dialog pemilihan file terbuka.
4. Pilih satu gambar. Pastikan tahap Periksa muncul dan thumbnail dibuat.
5. Periksa tab Periksa, Proses, dan Hasil 3D.
6. Buka `contoh/` untuk menguji viewer GLB terpisah.

## Cara deployment
1. Unduh `Gambar3D_v0.3.26_GitHubPages_Root.zip`.
2. Ekstrak seluruh isi arsip langsung ke root repository GitHub Pages, sehingga `index.html`, `js/`, `css/`, `data/`, `py/`, dan `contoh/` berada langsung di root yang sesuai. Jangan menaruh seluruh isi di dalam folder tambahan.
3. Commit dan push perubahan ke branch dan folder yang dipakai GitHub Pages.
4. Pastikan Settings → Pages menunjuk ke branch dan folder root yang benar.
5. Tunggu deployment selesai, lalu muat ulang halaman dengan hard refresh. Pastikan label versi sudah `v0.3.26`.

## Persyaratan dan batas
- Browser modern dengan dukungan JavaScript modules dan WebGL.
- Koneksi internet diperlukan untuk memuat Three.js dan Pyodide dari CDN.
- GitHub Pages adalah hosting statis. Pemrosesan Python berjalan melalui Pyodide di browser, bukan backend server; proses berat dapat dibatasi RAM, CPU, browser, atau jaringan.
- Jika label masih menunjukkan versi lama, repository/branch/folder deployment belum memuat paket baru atau browser masih menggunakan cache.

## Sampel
Aset `discover/KND-001.glb` tersedia untuk pengujian struktur dan viewer.
