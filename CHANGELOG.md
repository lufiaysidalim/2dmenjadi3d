## 0.2.86 — Detail Texture Extraction and Animal Skinning Audit Fix

- Ekstraktor lembar 12 panel kini mengambil panel tekstur/bulu (panel 10) sebagai `petak_bahan`; pipeline satwa meneruskannya ke proses baking atlas/relief mikro.
- Memperbaiki ketidaksesuaian validator rig: runtime menyimpan empat pengaruh skinning secara sparse `[vertex, 4]`, sedangkan validator membutuhkan matriks padat `[vertex, bone]`. Kini dikonversi sementara untuk audit; representasi runtime tetap hemat memori.
- Menambahkan regresi untuk ekstraksi panel tekstur dan konversi bobot skinning sparse-ke-dense.
- Diuji pada tarantula, minotaur/banteng, dan gorila monster: keenam tampilan diekstrak; mesh Detailed dan Astra berhasil dibuat; ketiga keluarga berhasil menghasilkan rig Astra setelah perbaikan validator.
- Astra tetap merupakan preset kualitas pada mesin rekonstruksi yang sama dengan Detailed, bukan engine anatomi yang terpisah.
- Audit menemukan keterbatasan nyata: beberapa proyeksi siluet masih berbeda dari referensi; model laba-laba dan minotaur terutama memerlukan peningkatan geometri semantik. Dua quad Astra laba-laba juga memicu peringatan self-intersection/diagonal dan perlu perbaikan topologi.

