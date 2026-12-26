# Rekonstruksi anatomi berbasis bukti

## Tujuan
Memisahkan apa yang benar-benar terlihat dari apa yang hanya diduga. Foto masukan tidak dianggap sebagai enam proyeksi sempurna.

## Status provenance bagian
- `observed`: bagian teramati pada bukti gambar yang telah diperiksa.
- `inferred`: bagian diusulkan dari pengetahuan keluarga anatomi; bukan observasi langsung.
- `quarantined`: bukti konflik/meragukan; tidak boleh dimasukkan ke mesh.
- `unknown`: informasi belum cukup.

## Perbedaan mode
**Detailed** memakai bukti visual terverifikasi. Bagian tersembunyi tidak boleh diam-diam diisi sebagai fakta; inferensi harus ditandai dan direview.

**Astra** memakai model anatomi rekonstruksi sebagai sasaran. Gambar hanya menjadi bukti karakteristik dan kendala. Bagian yang tidak terlihat boleh diusulkan sebagai inferensi, tetapi tetap harus ditandai.

## Modul
`py/audit_rekonstruksi.py` melakukan audit heuristik pada mask, seperti objek kosong, potensi potongan di tepi, komponen terpisah, komponen kecil, resolusi rendah, dan tampilan hilang. Ini bukan pemahaman semantik: modul tidak dapat mengetahui apakah komponen kecil adalah ekor, antena, bayangan, atau noise.

`py/rekonstruksi.py` membuat manifest rencana per bagian, menentukan tindakan untuk status provenance, dan mengarantina kandidat ketika bukti saling bertentangan. Modul ini belum membuat mesh.

## Batasan dan langkah berikut
1. Segmentasi semantik perlu model terlatih atau anotasi bagian; heuristik mask saja tidak cukup.
2. Inferensi anatomi perlu template keluarga tervalidasi, bukan tebakan generik.
3. Generator geometri harus mengonsumsi manifest, lalu menghasilkan satu mesh bersama.
4. Renderer ortografis enam arah perlu membandingkan mesh terhadap target rekonstruksi Astra atau bukti terverifikasi Detailed.
5. Optimizer harus menyimpan checkpoint dan menolak regresi enam arah.

Jangan menyatakan skor kemiripan 90% sebelum metrik visual dan target pembanding benar-benar tersedia serta diuji.
