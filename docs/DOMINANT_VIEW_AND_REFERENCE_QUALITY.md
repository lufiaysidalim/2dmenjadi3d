# Dominant View & Reference Quality — v0.2.1

## Tujuan

Meningkatkan pemilihan pasangan tampak utama pada pipeline hewan tanpa mengganti
algoritma pembentukan mesh, mengubah gambar masukan, atau membuang tampak secara
otomatis. Implementasi mempertahankan pemindaian luas geometri lama dan memakai
kualitas mask sebagai koreksi konservatif.

## Alur

1. `py/satwa.py::_siapkan()` menyiapkan dan mengarahkan tampak sesuai aturan keluarga.
2. `pindai_pasangan()` menghitung skor geometris dasar untuk pasangan depan,
   samping, dan atas.
3. `py/reliabilitas.py::nilai_pasangan()` menilai kualitas mask tampak yang tersedia.
4. Skor pasangan dihitung sebagai:

   `skor_terkoreksi = skor_geometri × (0.70 + 0.30 × kualitas_rata_rata)`

   Kualitas berada pada rentang 0–1. Jika tidak ada mask anggota pasangan yang
   tersedia, faktor konservatif 0.70 dipakai dan daftar tampak kosong dicatat.
5. `kelompok_utama()` memilih skor tertinggi. Bila dua skor teratas berbeda tidak
   lebih dari 6%, hasilnya `seimbang`. Override `dominan` eksplisit di
   `data/satwa.json` tetap menang.
6. Statistik model menyimpan `kualitas_tampilan`, `skor_pasangan`,
   `keyakinan_acuan`, `sumber_acuan`, dan `status_referensi`.

## Makna diagnostik

- `kualitas_tampilan`: skor 0–1 dari reliabilitas tiap mask.
- `skor_pasangan`: luas/geometri awal, kualitas rata-rata, faktor koreksi, skor akhir,
  serta nama tampak yang ikut dinilai.
- `keyakinan_acuan`: margin skor pasangan tertinggi terhadap posisi kedua,
  dinormalisasi ke 0–1. Ini bukan probabilitas statistik.
- `sumber_acuan`: `manual` jika konfigurasi memaksa pasangan; selain itu `otomatis`.
- `status_referensi`: `perlu_review` bila kualitas rata-rata pasangan terpilih < 0.60.

## Batasan yang diketahui

- Skor kualitas mask bukan pengenal anatomi dan tidak membuktikan pose antarfoto sama.
- Penilaian belum mendeteksi orientasi anatomi yang salah, perubahan pose, perspektif,
  atau apakah bagian tubuh tertutup/terpotong tetapi masih menghasilkan mask besar.
- Faktor 0.70/0.30 dan ambang 6% adalah parameter awal yang harus dievaluasi dengan
  set uji berlabel manusia sebelum dianggap optimal.
- Mesin utama satwa masih memiliki kebutuhan tampak tertentu menurut keluarga. Perubahan
  ini tidak menghilangkan kebutuhan tersebut.
- Override manual dipertahankan untuk reproduksibilitas dan koreksi pengguna.

## Kompatibilitas

- API lama `kelompok_utama(D, luas)` tetap berfungsi.
- `kelompok_utama(D, luas, diagnostik)` memakai skor terkoreksi.
- Modul baru tidak memerlukan dependensi tambahan di luar NumPy yang sudah dipakai.
- `js/worker.js` telah memuat `reliabilitas.py`; tidak diperlukan perubahan worker.

## Pengujian

Jalankan:

```bash
python -m unittest discover -s tests -p 'test_reliabilitas.py' -v
python -m unittest discover -s tests -p 'test_dominansi.py' -v
python -m compileall -q py tests
```

Suite penuh `tests/test_mesin.py` membuat model dan GLB untuk banyak klasifikasi;
jalankan pada mesin dengan waktu dan memori memadai. Timeout bukan bukti lulus/gagal.
