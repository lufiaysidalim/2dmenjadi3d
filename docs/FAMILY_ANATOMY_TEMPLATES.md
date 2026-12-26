# Template anatomi per keluarga

Versi 0.2.6 menambahkan registry spesifikasi keluarga berdasarkan `data/satwa.json`.
Setiap keluarga memuat bagian wajib, bagian opsional, prioritas tampilan, dan checklist
validasi. Registry mencakup kaki4, primata, katak, kadal, kura, burung, burung_darat,
ikan, paus, pari, belut, dan laba.

`daftar_keluarga()` membaca keluarga aktif dari konfigurasi aplikasi.
`validasi_template(family, observed_parts)` melaporkan bagian wajib yang belum ada,
label yang tidak dikenal, status template, dan checklist.

Batasan:
- Daftar bagian merupakan hipotesis kerja yang perlu divalidasi per spesies.
- Tidak ada klasifikasi gambar otomatis pada modul ini.
- Tidak ada mesh yang dibuat atau dimodifikasi oleh registry.
- Komponen yang tidak dikenali harus ditinjau, bukan otomatis dihapus.
- Untuk keluarga yang belum memiliki template eksplisit, statusnya `needs_template`.

Integrasi browser:
- `daftar_template_anatomi`
- `validasi_template_anatomi`

Keduanya tersedia melalui worker. UI belum memiliki panel khusus untuk menampilkan
manifest; integrasi UI dan pemetaan klasifikasi-spesies merupakan pekerjaan lanjutan.


## Gerbang rencana rekonstruksi terpadu (v0.2.8)

Fungsi `buat_rencana_rekonstruksi` menggabungkan template keluarga, daftar tampilan, dan provenance bagian ke satu laporan. Gerbang `ready_for_geometry_review` hanya terbuka jika template terdefinisi, seluruh bagian wajib berstatus `observed`, enam tampilan tersedia, serta tidak ada bagian wajib yang dikarantina atau label tak dikenal.

Gerbang ini adalah pemeriksaan kesiapan data sebelum tahap geometri, bukan klaim bahwa geometri telah dibangun atau benar. Status `inferred` tetap dibedakan dari `observed`; ia tidak dapat melewati gerbang bagian wajib.


## Audit struktural mesh (v0.2.9)

Mesin satwa sekarang menambahkan `statistik.audit_geometri` setelah mesh terbentuk. Audit memeriksa nilai verteks finite, indeks face, dimensi degenerat, jumlah face, pemakaian edge, dan tampilan referensi yang tersedia. Status `structurally_valid` hanya berarti lolos pemeriksaan struktur yang diimplementasikan; status tersebut tidak membuktikan proporsi anatomi atau kemiripan dengan gambar referensi.
