# Rancangan optimasi 3D iteratif enam tampak

## Prinsip inti

Pembuatan model bukan proses sekali jalan. Mesin membuat kandidat model, merendernya secara ortografis pada enam arah (depan, belakang, atas, bawah, kiri, kanan), membandingkan setiap hasil dengan gambar acuan yang sepadan, lalu memperbaiki parameter/geometri dan mengulang siklus.

## Target progresif

Target setiap tampak dimulai dari 90%. Kenaikan 1% yang dimaksud adalah kenaikan relatif terhadap skor target siklus sebelumnya:

`target_baru = min(100, target_lama * 1.01)`

Contoh: 90.000 -> 90.900 -> 91.809 -> 92.72709 -> ... -> 100.000. Ini berbeda dari kenaikan satu poin persentase.

## Gerbang penerimaan anti-regresi

Skor disimpan terpisah untuk keenam tampak. Kandidat hanya diterima jika:
1. minimal satu tampak meningkat;
2. tidak satu pun dari enam tampak mengalami penurunan;
3. semua skor dihitung dengan metode, kamera ortografis, skala, posisi, dan normalisasi yang konsisten.

Jika satu tampak membaik tetapi tampak lain menurun, kandidat ditolak atau diproses melalui optimasi multi-objektif/rollback. Model terakhir yang lolos tetap menjadi checkpoint aktif.

## Urutan parameter yang dapat diperbaiki

1. Siluet dan proporsi global.
2. Posisi, panjang, lebar, dan ketebalan bagian anatomi.
3. Lekukan, kontur, dan volume lokal.
4. Pemisahan bagian dan sambungan anatomi.
5. Tekstur, pola, roughness/normal, dan warna.
6. Detail halus yang tidak merusak siluet atau struktur.

Optimasi warna/tekstur tidak boleh dipakai untuk menutupi kesalahan geometri. Setiap kelompok parameter harus punya kontribusi skor yang terukur.

## Definisi skor yang diperlukan sebelum integrasi penuh

Skor per tampak sebaiknya merupakan gabungan terukur, bukan penilaian visual bebas: siluet (mis. IoU/Dice), kontur/jarak tepi, landmark anatomi, proporsi/bounding geometry, dan penampilan material untuk komponen tekstur/warna. Bobot dan prapemrosesan harus ditetapkan per keluarga anatomi. Skor geometri dan material juga perlu dilaporkan terpisah agar satu tidak menutupi yang lain.

Perbandingan harus memakai gambar acuan dan render dengan resolusi, framing, skala, orientasi, latar, serta pencahayaan yang dinormalisasi. Tampak yang tidak memiliki acuan tidak boleh diberi skor tebakan; statusnya `belum_dinilai` dan model belum dapat dinyatakan lolos enam tampak.

## Batasan implementasi saat ini

Modul `py/optimasi_iteratif.py` pada versi ini menyediakan pengelolaan target progresif, validasi enam skor, pemeriksaan anti-regresi, dan status kelulusan. Ia belum merender mesh enam arah, belum menghitung skor kemiripan gambar, dan belum mengubah vertex/tekstur secara otomatis. Integrasi tersebut memerlukan renderer ortografis deterministik, metrik visual tervalidasi, strategi optimasi parameter per keluarga anatomi, serta checkpoint/rollback yang terhubung ke pipeline model.

## Kriteria berhenti

Satu siklus mencapai target hanya bila keenam tampak mencapai target siklus yang sama atau lebih tinggi. Siklus berikutnya menaikkan target 1% relatif. Batas iterasi, waktu, atau stagnasi harus menjadi status eksplisit (`stagnan`, `batas_iterasi`, `perlu_review`), bukan dilaporkan sebagai berhasil. Nilai 100% tidak selalu realistis karena perbedaan perspektif, occlusion, dan informasi yang tidak tersedia pada gambar acuan.
