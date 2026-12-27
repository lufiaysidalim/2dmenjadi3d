# Uji Gambar3D melalui GitHub Pages (v0.3.22)

## Yang dapat dicoba
1. Halaman utama aplikasi: unggah referensi dan periksa alur antarmuka yang tersedia.
2. Halaman `contoh/`: muat aset `-q/KND-001.glb`, putar kamera, pilih klip animasi, dan aktif/nonaktifkan wireframe.

## Cara deployment
1. Buat/pilih repository GitHub.
2. Ekstrak isi arsip `Gambar3D_v0.3.22_GitHubPages_Root.zip` langsung ke root repository (pastikan `index.html` berada di root, bukan di dalam folder tambahan).
3. Commit dan push ke branch yang dipakai.
4. Buka Settings → Pages, pilih Deploy from a branch, pilih branch dan folder `/ (root)`, lalu Save.
5. Tunggu URL Pages aktif. Uji halaman utama dan tambahkan `/contoh/` untuk membuka galeri GLB.

## Persyaratan dan batas
- Browser modern dengan WebGL.
- Koneksi internet diperlukan karena Three.js dimuat dari jsDelivr CDN.
- GitHub Pages hanya hosting statis. Modul Python pada `py/`, pemrosesan Blender, dan rekonstruksi berat tidak berjalan di GitHub Pages tanpa backend/worker terpisah.
- Keberhasilan viewer memuat GLB hanya membuktikan kompatibilitas aset dan penampil, bukan kualitas rekonstruksi otomatis dari gambar.

## Sampel yang disertakan
`-q/KND-001.glb` adalah satu aset contoh dalam paket. Metadata GLB diperiksa saat pembuatan paket; pemeriksaan visual akhir tetap perlu dilakukan pada browser dan perangkat pengguna.
