## 0.2.88 — Conservative Human/Animal Sheet Classification

- Memperbaiki deteksi otomatis lembar hewan yang sebelumnya memakai rasio bounding-box global pada dua tampak samping.
- Bounding-box global dapat membesar oleh senjata, tongkat, ekor tipis, ornamen, atau aksesori karakter sehingga manusia berkostum salah dikenali sebagai hewan.
- Klasifikasi baru mengukur lebar tubuh per baris pada rentang vertikal inti dan memakai persentil ke-75; deteksi hewan memerlukan bukti lebar yang konsisten dari kedua tampak samping.
- Kasus ambigu kini lebih konservatif: tidak otomatis diarahkan ke pipeline hewan. Pengguna masih dapat memilih mode lembar hewan secara manual.
- Menambahkan 3 uji regresi: manusia dengan senjata mendatar, hewan berbadan lebar, dan mask yang tidak memadai.
- 57 unit test terpilih lulus; kompilasi Python lulus.
- Batas validasi: gambar sumber asli yang menyebabkan salah klasifikasi tidak tersedia sebagai unggahan di sesi ini; perbaikan diuji dengan kasus regresi sintetis dan pengujian lembar hewan yang sudah ada. Perlu konfirmasi ulang pada lembar prajurit asli setelah deploy.

