# Audit Anomali dan Rekonstruksi Astra

## Prinsip dasar
Gambar masukan adalah bukti visual, bukan kebenaran mutlak. Mask dapat mengandung objek terpotong, komponen terpisah, oklusi, perspektif, bayangan, atau bagian yang salah tersegmentasi. Karena itu, sistem harus mengaudit masukan sebelum menggunakannya untuk membentuk mesh.

## Status bukti per bagian
Setiap bagian anatomi idealnya menyimpan provenance:
- `observed`: terlihat dan terverifikasi pada gambar.
- `inferred`: tidak terlihat utuh; direkonstruksi dari keluarga anatomi dan bukti lain.
- `quarantined`: terdeteksi tetapi belum boleh membentuk mesh.
- `unknown`: belum ada bukti cukup untuk menyimpulkan bentuk.

Komponen kecil tidak otomatis dihapus. Ia ditandai/ dikarantina agar ekor, jari, antena, duri, atau detail kecil tidak hilang akibat aturan ukuran sederhana.

## Audit heuristik saat ini
`py/audit_rekonstruksi.py` menandai:
- mask kosong;
- kemungkinan objek terpotong di tepi;
- beberapa komponen terpisah;
- komponen kecil yang perlu verifikasi;
- resolusi mask rendah;
- tampilan yang tidak tersedia.

Deteksi ini adalah alarm untuk pemeriksaan lanjutan, bukan pengenal anatomi. Ia tidak dapat memastikan apakah komponen terpisah adalah ekor, bayangan, atau artefak tanpa model segmentasi/klasifikasi anatomi dan bukti lintas tampilan.

## Kebijakan Detailed dan Astra
### Detailed
Sumber kebenaran utama adalah bukti visual yang telah diverifikasi. Bagian tersembunyi tidak boleh dikarang; beri status `unknown` atau `inferred` dengan keyakinan dan alasan.

### Astra Minimalist
Sumber kebenaran untuk geometri adalah model anatomi hasil rekonstruksi. Gambar masukan hanya menjadi bukti karakteristik dan kendala, bukan cetak biru enam sisi. Bagian tersembunyi boleh diinferensikan berdasarkan keluarga anatomi, dengan provenance `inferred`.

Keenam tampilan harus dirender dari satu mesh bersama: depan, belakang, kiri, kanan, atas, bawah. Jangan membuat enam model independen.

## Batas implementasi
Versi ini menambahkan audit heuristik dan kebijakan mode serta mengekspos `audit_masukan` melalui jembatan Python. Belum ada segmentasi semantik otomatis untuk mengenali ekor/sayap/kaki, belum ada rekonstruksi mesh dari label provenance, dan belum ada renderer enam arah atau optimasi otomatis yang terhubung ke Build. Skor kemiripan Astra harus dibandingkan dengan target rekonstruksi anatomi yang disetujui, bukan disamakan dengan kemiripan piksel terhadap foto input.
