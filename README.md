### Pembaruan v0.2.81\nAudit kontinuitas animasi kini menangani array frame dan face ragged secara terkendali. Input tidak beraturan menghasilkan `review_required` alih-alih exception dari NumPy; face dikonversi sekali di batas masuk dan digunakan konsisten pada seluruh transisi.\n\n### Pembaruan v0.2.80
Audit kontinuitas animasi kini memvalidasi dtype vertex dan parameter sebelum operasi, menolak boolean/kompleks/object serta parameter non-skalar, dan memakai norma `hypot` yang lebih stabil untuk perpindahan dan percepatan antar-frame.

### Pembaruan v0.2.79
Audit integritas animasi kini memeriksa deformasi pada setiap frame terhadap geometri dasar frame pertama, bukan hanya membandingkan frame pertama dengan frame terakhir. Ringkasan endpoint tetap dipertahankan untuk kompatibilitas. Temuan deformasi sementara—misalnya face kolaps di frame tengah lalu kembali normal pada frame akhir—masuk ke laporan dan daftar issue per frame. Pemeriksaan ini diagnostik dan tidak memperbaiki mesh otomatis.

### Pembaruan v0.2.78
Parameter orkestrasi audit animasi kini divalidasi sebelum audit geometri dijalankan. Toleransi irisan harus berupa skalar numerik real finite non-negatif; batas pasangan harus integer positif dan bukan boolean; flag mesh tertutup harus boolean. Aturan yang sama diterapkan pada audit irisan mandiri. Ini mencegah parameter salah tipe lolos terutama ketika audit hanya memiliki satu bagian mesh.

### Pembaruan v0.2.77
Audit integritas animasi kini mengkanonisasi input pada batas masuk: vertex numerik real menjadi float64 dan face integer-valued menjadi int64. Boolean, kompleks, object, nilai non-finite, serta koordinat yang terlalu ekstrem ditolak sebelum audit per-frame. Representasi kanonis disimpan terpisah sehingga input pemanggil tidak dimutasi. Ini memperkuat keamanan jalur audit, bukan penilaian kualitas anatomi.

### Pembaruan v0.2.67
Validasi masukan geometri kini hanya menerima dtype numerik real (integer/float). Input kompleks, boolean, dan object ditolak secara eksplisit sebelum konversi. Ini mencegah bagian imajiner koordinat hilang diam-diam saat NumPy mengubah data kompleks menjadi float64, serta menyamakan aturan pada audit mesh dan orientasi muka.

### Pembaruan v0.2.64
Validasi rentang indeks face kini dilakukan sebelum cast ke int64, sehingga nilai integer sangat besar tidak dapat mengalami overflow dan salah ditafsirkan. Input invalid dilaporkan tanpa dipakai untuk mengakses vertex.

### Pembaruan v0.2.63
Validasi indeks face pada audit animasi kini konsisten dengan audit geometri: float tepat-bulat diterima, sedangkan pecahan dan nilai non-finite ditolak sebelum konversi integer.

### Pembaruan v0.2.62
Audit integritas animasi kini memvalidasi jumlah frame seluruh bagian sebelum menjalankan pemeriksaan. Jika bagian tubuh memiliki jumlah frame berbeda, proses berhenti lebih awal dan melaporkan jumlah yang diharapkan serta aktual. Ringkasan jumlah frame hanya diterbitkan setelah konsistensi durasi seluruh bagian dipastikan.

### Pembaruan v0.2.61
Audit diagonal triangulasi quad kini menolak dua kondisi: segitiga hasil pembagian berorientasi berlawanan atau salah satunya degenerat (luas mendekati nol). Ini menangkap quad dengan tiga titik segaris yang sebelumnya dapat lolos karena luas total quad masih besar. Pemeriksaan berskala dan tetap diagnostik; mesh tidak diubah otomatis.

### Pembaruan v0.2.60
Audit topologi quad memeriksa apakah diagonal triangulasi 0-2 menghasilkan dua segitiga yang konsisten pada proyeksi bidang. Laporan menambahkan `invalid_quad_02_diagonal_faces`; temuan hanya berupa peringatan diagnostik dan tidak mengubah mesh.

# Gambar3D — 2D ke 3D (GLB) langsung di browser

Pilih klasifikasi objek, unggah foto, lalu dapatkan model 3D bertulang yang bisa
diputar 360° dan diunduh. Semua dikerjakan Python di browser Anda: **tanpa API
dan tanpa model AI**, dan foto tidak dikirim ke server.

File utama aplikasinya: **`index.html`**.

## Ketuk mata pada lembar hewan

Untuk mamalia (berkaki empat dan primata), aplikasi meminta satu ketukan pada mata di foto samping. Titik itu
dipakai supaya mata dari foto depan dan foto samping jatuh di tempat yang sama, sehingga wajah tidak ganda.
Mata pada foto wajah dicari otomatis dan bisa diketuk ulang bila meleset.

## Hewan berkaki empat yang berdiri

Untuk hewan yang berdiri pada lembar 12 kotak (misalnya kucing dan beruang), `py/anatomi.py` membentuk
torso, kepala, moncong, telinga, keempat kaki, dan ekor satu per satu lalu menyambungnya. Kaki kiri dan kanan
selalu diberi sela. Hewan yang duduk atau meringkuk masih memakai cara lama.

## Tampak utama dan tampak pelengkap

Setiap hewan pada lembar 12 kotak dipindai dulu per pasangan tampak: depan–belakang, kiri–kanan, dan
atas–bawah. Pasangan yang paling banyak memperlihatkan badan menjadi acuan utama (hasil pindai tampil di
bawah model). Acuan utama menentukan bentuk dan warna; pasangan lain memberi lekuk, tebal bagian, dan
mengisi warna yang tidak terlihat. Pada hewan yang utama atas–bawah (kadal, katak, buaya), garis luar model
dari atas mengikuti foto atas. Untuk memaksa pilihan, tambahkan `"dominan"` di `data/satwa.json`.
Manusia tetap memakai depan–belakang sebagai acuan dan samping sebagai pelengkap.

## Keluaran evaluasi pada statistik model

Pada jalur pembentukan satwa yang mengaktifkan pencocokan acuan, ringkasan enam tampilan
juga tersedia langsung di `statistik.evaluasi_enam_tampilan`. Ringkasan memisahkan jumlah
arah yang benar-benar dinilai, kelengkapan enam arah, skor minimum terukur, dan pencapaian
target. Jalur model non-satwa belum terhubung ke evaluator ini. Skor adalah kemiripan
render terhadap foto acuan, bukan sertifikasi anatomi.

## Evaluasi enam tampilan dan batas skor

Laporan pencocokan model kini mencantumkan cakupan enam arah secara eksplisit. Setiap arah
ditandai `dinilai` bila foto acuannya benar-benar tersedia untuk pembandingan, atau
`belum_dinilai` bila tidak tersedia. Kelengkapan enam arah tidak disamakan dengan
kelulusan target: seluruh arah harus dinilai dan masing-masing mencapai target untuk
status `semua_lolos_target` menjadi benar. Skor ini mengukur kemiripan render (bentuk,
warna, dan corak), bukan kebenaran anatomi atau kualitas artistik secara menyeluruh.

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

## Manusia dari foto depan

Untuk klasifikasi Manusia (Dewasa, Anak), bentuk disusun berlapis: wajah, mata, telinga, rambut / tudung, lima jari,
celana / rok, baju, sabuk, mantel, sepatu. Bila pengenalannya keliru, ubah di **Cara membentuk**. Humanoid lain bisa
memilih cara ini juga. Rincian dan batasannya ada di `docs/RANCANGAN_MANUSIA.md`.

## Perkiraan bagian yang tidak terlihat

`data/pengetahuan.json` berisi perkiraan untuk tiap klasifikasi: bahan dan teksturnya, isi tiap sisi, bentuk dasar, dan
sendi. Yang dipakai saat memproses: corak dan kilap bahan, isi sisi belakang (tanpa menyalin wajah), bentuk dasar
(benda putar, kotak, pipih), rambut dan ujung kaki pada sosok tegak, serta perut terang pada foto dari atas. Uraian lain
(misalnya telinga, saku, atau lampu) adalah keterangan acuan dan belum dibentuk otomatis.

Untuk mengubahnya, sunting `docs/Basis_Pengetahuan.xlsx`, jalankan `python alat/excel_ke_pengetahuan.py`, lalu unggah
`data/pengetahuan.json`.

## Bulu 3D

Untuk binatang berbulu dari foto tampak depan, program menumbuhkan sekitar 30.000 helai bulu (`py/bulu.py`).
Helai hanya ikut ke GLB (ukuran berkas sekitar 10 MB), tidak ke STL, OBJ, atau PLY. Matikan lewat centang **Bulu 3D**.

## Kepala kucing

Untuk Felidae dengan foto depan yang matanya terbaca, kepala dibentuk dari cetakan anatomi (`py/kepala_kucing.py`): moncong, hidung, mulut, mata, telinga, dagu, dan kumis, menyatu dengan leher. Perbandingan wajah mengikuti foto (tinggi mata, hidung, mulut, dagu, ubun-ubun, jarak dan ukuran mata, lebar kepala, ujung telinga), dan mata serta wajah depan dilukis dari foto; kedalaman profil samping berasal dari cetakan. Bila mata tidak terbaca, dipakai kepala dari garis luar foto.

## Katak dari foto depan

Untuk Katak dan Kodok, foto yang lebih lebar daripada tinggi dianggap tampak depan (`py/katak.py`). Diukur dari foto: kedua mata dan arah pupilnya, lubang hidung, garis mulut, garis luar, dan ujung jari. Badan, punggung, dan kaki belakang terlipat dibentuk dari cetakan; permukaan yang terlihat dilukis dari foto, sisanya diisi warna sekitarnya dengan corak kulit katak. Gerakan: Hop, Jump, Swim, Idle. Foto dari atas tetap bisa dipakai: pilih "Dari atas" pada Tampak foto hewan.

Pakai foto yang latarnya polos, kedua mata dan keempat kakinya terlihat, serta bebas tanda air (tanda air ikut tercetak pada tekstur).

## Lembar 12 kotak hewan

1. Di halaman unggah buka **Buat gambar acuan 12 kotak (prompt)**, pilih **Untuk: Hewan asli**, isi, lalu salin prompt-nya.
2. Unggah hasilnya. Lembar hewan dikenali otomatis (atau pilih *Lembar 12 kotak: hewan*). Kotak 1–6 menjadi depan, belakang, atas, kiri, kanan, bawah; kotak 10 menjadi corak bulu/sisik.
3. **Pilih klasifikasi hewannya sendiri** (kucing, gajah, burung, ikan, dan seterusnya), lalu buat 3D.

Cara membentuk tiap keluarga hewan ada di `data/satwa.json`; mesinnya di `py/satwa.py` dan `py/satwa_potong.py`.

Batasan yang diketahui: hasil terbaik bila keenam tampak memakai pose yang sama. Bila depan duduk tetapi samping berjalan, badan menjadi kaku dan ada sisi yang dicat kira-kira. Celah sempit, kaki tipis, dan permukaan yang tidak terlihat dari foto mana pun belum sempurna.

## Lembar acuan 12 kotak (cara paling akurat untuk karakter berkostum)

1. Di halaman unggah buka **Buat gambar acuan 12 kotak (prompt)**, pilih contoh karakter atau isi sendiri.
2. Unduh gambar acuan kosong (`data/template12.png`), salin prompt, lalu tempel keduanya di pembuat gambar pilihan Anda. Aplikasi ini tidak membuat gambar dan tidak memakai API AI.
3. Unggah hasilnya. Lembar dikenali otomatis (atau pilih *Jenis gambar: Lembar acuan 12 kotak*). Kotak 1, 2, 4, 5 menjadi tampak depan, belakang, samping kiri, dan samping kanan; arah hadap foto samping dibaca dari gambarnya.
4. Kotak 7 (wajah depan) mempertajam wajah. Kotak 3, 6, dan 8 sampai 12 belum dipakai membentuk model.

Database: `data/prompt.json` (20 contoh karakter) dan `data/tekstur.json` + `data/tekstur/` (54 tekstur dari lembar contoh: 10 kulit manusia, 22 kulit kostum dan makhluk, 20 bulu dan sisik hewan asli, 2 bahan lain). Pilih pada **Corak bahan dari database foto**; yang dipinjam hanya relief dan pola terang-gelapnya, warna tetap dari foto Anda. Kulit manusia hanya dikenakan pada kulit, dengan butiran halus; pilihan **Otomatis** mencari yang warnanya paling dekat dengan kulit pada foto. Untuk menambah tekstur: taruh petak 256×256 di `data/tekstur/` dan tambahkan entrinya di `data/tekstur.json`.

### Kepala dan wajah dari lembar 12 kotak
Bila wajah terbaca (`py/wajah.py`, `py/wajah.xml`), hidung, mata, bibir, dan telinga dipahat tipis; foto close-up (kotak 7) dipakai untuk mempertajam wajah; kulit kepala dilukis menyatu dari foto depan, belakang, dan samping (`py/kepala.py`). Pada badan ramping tanpa kostum tebal, badan diwarnai dari depan dan belakang saja supaya lengan tidak tercetak di pinggul.

Batasan: profil wajah adalah perkiraan, lipatan ketiak bisa tampak sebagai garis tipis, dan sambungan depan-belakang masih bisa terlihat dari samping.

Batasan: sambungan antar tampak masih terlihat bergaris pada sudut serong; lengan yang dekat dengan badan membuat ketiak meregang saat diangkat tinggi, jadi beri jarak lengan-badan yang lebar pada gambar acuan.

## Putaran pencocokan dengan acuan (hewan)

Setelah model hewan jadi, `py/cocokkan.py` memotretnya dari enam sisi lalu membandingkan tiap potret dengan gambar acuan:

`kemiripan = 55% bentuk garis luar + 30% warna + 15% kerapatan corak`

Selama ada sisi di bawah target, satu putaran perbaikan dijalankan. Perbaikannya kecil dan satu per satu: menggeser titik model pada satu bidang (depan/belakang, samping, atas/bawah), menambahkan selisih warna, lalu **coba-coba bentuk**: tiap bagian badan ditebalkan atau ditipiskan sedikit dan tiap sumbu diregangkan sedikit. Target putaran ke-k adalah 90% × 1,01^(k−1) (90 → 90,9 → 91,8 → 92,7 …).

Sebuah perbaikan hanya dipakai bila keenam sisi tidak ada yang turun, rata-ratanya naik, dan tidak ada petak (gambar dibagi 3×3) yang jadi lebih buruk lebih dari 2 poin. Kalau ditolak, langkahnya diperkecil. Berhenti bila target tercapai, nilainya hampir tidak naik lagi, atau sudah 12 putaran. Tahap ini paling lama: beberapa menit di browser.

Garis luar acuan dibandingkan pada posisi dan skala yang paling berimpit (satu skala untuk lebar dan tinggi). Cara lama (menyamakan kotak luar) membuat satu ekor yang tegak menggeser seluruh badan.

Catatan:

- Gambar acuan yang berseberangan sering tidak sama bentuk (pose ekor atau kaki berbeda). Aplikasi menampilkan angka kecocokan antar-acuan itu karena membatasi nilai yang bisa dicapai.
- Daerah kepala tidak diubah oleh putaran ini, karena angka bisa naik sementara wajahnya justru rusak.
- Angka kemiripan adalah ukuran program (garis luar dan warna), bukan penilaian mata manusia.
- Jalur manusia dan benda belum memakai putaran ini.


## Generator modes (incremental update)

The UI now offers two modes:
- **Detailed 3D** (default): preserves the original pipeline and settings.
- **Astra Minimalist v0.1**: applies a conservative low-detail preset to the existing anatomy-aware pipeline (polygon cap, scan resolution, smoothing, relief and iterative refinement). It is an initial lightweight mode, **not yet a fully independent primitive-geometry engine**. The original Detailed path remains unchanged when the mode is `detailed`.

## Reference quality diagnostics
Each extracted view receives a 0–100 diagnostic score based on mask coverage, object dimensions, bounding-box fill, edge contact and disconnected components. The score is advisory only: the app does not silently discard any user view. Low scores show warnings for manual review. This first release evaluates each view independently; cross-view pose/scale/anatomy consistency is a later milestone.

## Updated developer tests
Run the lightweight diagnostics tests:

    python -m unittest discover -s tests -p 'test_reliabilitas.py'

The full `tests/test_mesin.py` suite is computationally expensive and may take several minutes depending on CPU.

## Master karakter Sniper Arena dan crosswalk

Gambar3D menyertakan `data/karakter_sniper_arena.json` sebagai master 118 karakter dengan ID stabil `SA-001`–`SA-118`. ID master ini tidak menggantikan ID pada `data/klasifikasi.json`. Pemetaan final sengaja belum diisi sampai keluarga anatomi, tampak referensi, skeleton, dan gerak divalidasi. Lihat `docs/CROSSWALK_SNIPER_ARENA.md`. Workbook review crosswalk disediakan terpisah dari source code.



## Input anomaly audit and Astra reconstruction policy (v0.2.4)

- `py/audit_rekonstruksi.py` performs conservative mask-level checks before geometry is trusted.
- Suspicious detached components are flagged/quarantined for review, not silently deleted.
- Anatomy parts can carry provenance: observed, inferred, quarantined, or unknown.
- Detailed uses verified visual evidence as its primary reference. Astra uses a reconstructed anatomical model as its geometry target; uploaded images provide constraints and character cues rather than a literal six-view blueprint.
- Six orthographic views must ultimately be rendered from one shared mesh.
- See `docs/ANOMALY_AUDIT_AND_ASTRA_RECONSTRUCTION.md` for scope and limitations.

## Iterative six-view optimization (v0.2.3)

Fondasi pengendali siklus enam tampak tersedia di `py/optimasi_iteratif.py`. Target meningkat 1% secara relatif per siklus (90 -> 90.9 -> 91.809 ...). Kandidat yang menurunkan salah satu tampak ditolak oleh gerbang anti-regresi. Baca `docs/ITERATIVE_SIX_VIEW_OPTIMIZATION.md`.

Catatan: modul ini belum terhubung ke renderer/model builder; ia belum menghitung kemiripan render atau memperbaiki geometri/material secara otomatis.


## Rekonstruksi anatomi dan audit anomali (v0.2.5)

Lihat `docs/ANATOMY_RECONSTRUCTION_PLAN.md`. Modul `py/audit_rekonstruksi.py` menandai risiko pada mask, sedangkan `py/rekonstruksi.py` menyusun manifest provenance per bagian. Keduanya belum merupakan segmentasi semantik AI atau generator mesh anatomi otomatis. Komponen kecil/terpisah tidak boleh dihapus tanpa verifikasi karena dapat berupa ekor, antena, jari, atau duri.


## Template anatomi keluarga (v0.2.6)

Registry awal 12 keluarga tersedia di `py/template_anatomi.py` dan `docs/FAMILY_ANATOMY_TEMPLATES.md`. Registry memberi daftar bagian wajib/opsional dan checklist, tetapi tidak menggantikan segmentasi semantik atau validasi mesh.


### Audit provenance anatomi (v0.2.7)

Worker menyediakan perintah `audit_provenance_template_anatomi` untuk memeriksa bagian anatomi per keluarga beserta status bukti. Setiap bagian memakai status `observed`, `inferred`, `quarantined`, atau `unknown`. Hasil audit membedakan bagian yang dapat dipertimbangkan untuk mesh, bagian yang perlu ditinjau, bagian yang harus dikeluarkan, dan bagian yang belum diketahui. Fitur ini memvalidasi metadata yang diberikan; ia belum melakukan segmentasi semantik otomatis atau membuktikan kebenaran geometri.


### Rencana rekonstruksi terpadu (v0.2.8)

Perintah worker `buat_rencana_rekonstruksi_anatomi` menggabungkan template keluarga, tampilan yang tersedia, dan bukti per bagian. Hasilnya adalah gerbang kesiapan sebelum pekerjaan geometri. Semua enam tampilan dan bukti observed untuk setiap bagian wajib diperlukan. Fungsi ini belum menghasilkan mesh atau mengukur kemiripan visual.


### Audit struktural mesh hewan (v0.2.9)

Hasil pembentukan mesh pada jalur satwa kini menyertakan `statistik.audit_geometri`. Laporan ini memeriksa struktur dasar mesh dan cakupan tampilan. Ia tidak menggantikan evaluasi anatomi, visual, atau similarity.


### Checkpoint geometri portabel (v0.2.16)

Arsip checkpoint divalidasi dengan batas ukuran, daftar field yang diizinkan, jumlah maksimum verteks/muka, dan pemeriksaan bentuk UV/normal. Arsip ini tetap hanya cadangan data geometri dan statistik; belum memulihkan rig, klip animasi, foto acuan, atau sesi proyek lengkap.


### Pemulihan checkpoint mesh

Paket proyek yang menyertakan checkpoint geometri lengkap dapat memulihkan mesh statis langsung ke viewer melalui ekspor GLB ulang. Checkpoint yang tidak lengkap tetap diperiksa; foto dan parameter proyek dapat dibuka untuk proses ulang. Rig dan klip animasi tidak termasuk dalam checkpoint geometri saat ini.


Versi pengembangan: **0.2.76** (Astra Deformation Audit Parameter Canonicalization).


### Penghalusan visual hull (v0.2.28)

`py/visual_hull.py` menyediakan `haluskan_mesh(vertices, faces, iterasi=5)` untuk penghalusan Taubin pada salinan mesh segitiga. `bangun_visual_hull(..., penghalusan=0)` dapat menerima 0–50 iterasi; nilai default 0 mempertahankan hasil voxel asli. Worker `bangun_visual_hull_enam_tampilan` menerima properti `penghalusan`. Penghalusan hanya mengurangi kekasaran voxel; tidak menyimpulkan anatomi, tidak memulihkan cekungan yang hilang dari siluet, dan tidak menjamin kualitas produksi tanpa pemeriksaan hasil.

### v0.2.29 — Validated Visual Hull Smoothing
`py/visual_hull.py` kini menyediakan `ringkasan_kualitas_mesh` dan `haluskan_mesh_tervalidasi`. Kandidat Taubin diperiksa sebelum/sesudah berdasarkan muka degenerat, boundary edges, non-manifold edges, dan perpindahan maksimum vertex. Jika kualitas struktural memburuk atau perpindahan melewati batas konservatif, fungsi mengembalikan mesh asli dengan status `rejected_original_preserved`. Boundary vertex pada mesh terbuka dapat dikunci. Endpoint tersedia melalui Python bridge dan worker. Fitur ini menjaga struktur dasar, bukan memperbaiki anatomi atau mengisi lubang.

## v0.2.31 — Face Normals & Surface Area

- Visual Hull kini menghasilkan normal unit dan luas untuk setiap muka segitiga, selain normal vertex.
- Muka degenerat ditandai secara eksplisit; hasil tersedia pada laporan dan melalui Python bridge/JavaScript worker.
- Data ini mendukung shading, evaluasi permukaan, dan tahap ekspor mesh berikutnya; tidak menambah anatomi atau tekstur.


### v0.2.32 – Validasi reproyeksi enam tampilan
Hasil Visual Hull kini menyertakan `silhouette_validation`: IoU, precision, recall, dan mismatch untuk enam arah. Ini adalah validasi siluet pada resolusi grid, bukan validasi anatomi.

### v0.2.33 – Audit konsistensi enam mask
Hasil Visual Hull menyertakan `alignment_audit` untuk mendeteksi indikasi perbedaan skala/bingkai. Audit tidak melakukan koreksi otomatis dan bukan pengganti kalibrasi kamera.


### v0.2.34 – Audit posisi pusat enam tampilan
Audit alignment kini memeriksa kesesuaian pusat objek lintas tampilan setelah orientasi dinormalisasi ke sumbu X/Y/Z. Ini membantu mendeteksi translasi, tetapi bukan registrasi kamera otomatis.
\n\n### v0.2.35 – Audit tepi mask\nLaporan `edge_audit` menandai mask yang menyentuh batas bingkai sebagai kemungkinan terpotong. Sentuhan tepi bukan bukti pasti pemotongan; periksa konteks foto sebelum memperbaiki mask.\n

### v0.2.36 – Audit fragmentasi mask
Hasil Visual Hull menyertakan `component_audit`, pemeriksaan connected-components 4-neighbour untuk enam mask. Audit mengidentifikasi mask yang terfragmentasi tanpa menghapus komponen secara otomatis.


### v0.2.37 – Audit fragmentasi mask
Hasil Visual Hull menyertakan `component_audit`, pemeriksaan connected-components 4-neighbour untuk enam mask. Audit mengidentifikasi mask yang terfragmentasi tanpa menghapus komponen secara otomatis.

## Audit struktur template rangka

`templat.audit_struktur_template()` memeriksa seluruh keluarga rantai rangka yang terdaftar,
termasuk koordinat ternormalisasi, nama rantai, jumlah titik, metadata, dan referensi induk
ke sendi yang tersedia. Audit dapat dipanggil dari worker melalui
`audit_struktur_template_rangka({ keluarga, opsi })`. Pemeriksaan ini non-destruktif dan
bertujuan menemukan kesalahan definisi template sebelum penempatan pada siluet; status
valid tidak berarti anatomi biologis sudah benar atau sudah cocok dengan foto.

## Validasi template rangka pada saat digunakan

Sebelum rantai sendi ditempelkan ke siluet, aplikasi memvalidasi ulang template sesuai keluarga dan opsi aktif. Template dengan koordinat atau referensi induk yang tidak valid dihentikan sebelum pencarian jalur dilakukan. Validasi ini melindungi proses dari definisi template yang cacat; pemeriksaan tersebut tidak menggantikan penilaian anatomi terhadap foto dan hasil mesh.


### v0.2.40 — Runtime rig integrity
Sebelum rig hewan dibangun, aplikasi memeriksa koordinat bone, hierarki parent, segmen bone nol, serta normalisasi bobot skinning. Pemeriksaan yang gagal menghentikan proses agar rig cacat tidak diteruskan. Ini bukan pengganti evaluasi anatomi oleh referensi visual atau ahli.


### v0.2.41 — Audit deformasi mesh
Setelah pose diterapkan, fungsi audit dapat membandingkan mesh istirahat dengan mesh terdeformasi. Pemeriksaan melaporkan perpindahan vertex dan face yang kolaps, serta menolak data vertex/indeks yang tidak valid. Audit ini bersifat diagnostik dan tidak menyatakan bahwa pose sudah anatomis atau estetis benar.


### Audit deformasi pose v0.2.42
Audit pose memeriksa validitas vertex/face, face segitiga dan quad, face kolaps, serta perubahan luas face ekstrem. Hasil bersifat diagnostik dan tidak memperbaiki mesh otomatis.
\n\n### Validasi skinning v0.2.43\nSebelum rangka digunakan, bobot skinning per vertex diperiksa: indeks sendi, bobot negatif/non-finite, vertex tanpa bobot, dan jumlah bobot. Data tidak diperbaiki diam-diam; data tidak valid ditolak agar sumber masalah dapat ditelusuri.\n

### Audit kontinuitas animasi v0.2.44
Audit memeriksa konsistensi mesh antar-frame, lonjakan perpindahan vertex, dan face yang kolaps/berubah luas ekstrem. Ambang perpindahan bersifat heuristik dan hasilnya perlu ditinjau secara visual.


### Deteksi jitter animasi v0.2.45
Audit kontinuitas juga menghitung perubahan perpindahan antar-frame untuk menandai indikasi jitter. Ambang harus ditafsirkan sesuai FPS, skala objek, dan jenis gerakan.


### Audit volume animasi v0.2.46
Untuk mesh yang dinyatakan tertutup dan berorientasi konsisten, aplikasi menghitung perubahan volume antar-frame serta menandai kolaps, perubahan volume ekstrem, dan perubahan tanda volume. Mesh terbuka tidak dievaluasi dengan metrik volume.


### Audit kedekatan antarbagian v0.2.47
Audit membandingkan jarak vertex permukaan antarbagian pada setiap frame. Status near-contact adalah indikator untuk inspeksi, bukan bukti penetrasi mesh.


### Audit kedekatan permukaan mesh v0.2.48
Gunakan `audit_kedekatan_permukaan_mesh_pose` dengan tiap bagian berisi `vertices` per frame dan `faces`. Pemeriksaan mengukur jarak vertex terhadap permukaan segitiga bagian lain; hasil near-contact perlu inspeksi lanjutan.


### Audit irisan mesh antarbagian v0.2.49
`audit_irisan_mesh_antarbagian_pose` memeriksa kandidat irisan segitiga antarbagian pada setiap frame dengan broad-phase AABB dan narrow-phase edge/triangle. Kasus koplanar dan tangensial masih memerlukan pemeriksa khusus.


### Deteksi irisan koplanar v0.2.50
Audit irisan antarbagian kini memeriksa tumpang tindih segitiga koplanar melalui proyeksi 2D, termasuk edge crossing dan containment. Tetap merupakan pemeriksaan kandidat, bukan sertifikasi geometri bebas cacat.
\n\n### Audit integritas mesh animasi terpadu v0.2.51\n`audit_integritas_mesh_animasi_pose` menerima mapping bagian berisi `vertices` per frame dan `faces`, lalu mengembalikan audit deformasi, kontinuitas, volume, serta irisan antarbagian dalam satu laporan.\n

### Audit topologi per frame v0.2.52
Laporan integritas animasi kini juga memeriksa topologi pada setiap frame dan menggabungkan peringatan struktur mesh ke daftar issue. Pemeriksaan topologi tidak memerlukan enam foto referensi.


### Validasi indeks mesh ketat v0.2.53
Audit topologi kini menolak indeks face pecahan/non-finite dan hitungan penggunaan sisi yang pecahan atau negatif. Indeks numerik integral tetap diterima.


### Pemeriksaan silang edge-use v0.2.54

`audit_mesh` kini menghitung status keter-tutupan mesh dari insidensi sisi pada data `faces`. Parameter `edge_use_counts`, bila diberikan, hanya dipakai sebagai pemeriksaan silang dan tidak dapat menggantikan hasil topologi aktual. Laporan menyertakan `topology.external_edge_counts_match`; ketidakcocokan ditandai dengan `edge_use_counts_tidak_cocok_dengan_faces`.


### Deteksi sisi geometris panjang-nol v0.2.55
Audit topologi menghitung sisi unik dan menandai sisi yang menghubungkan indeks vertex berbeda tetapi memiliki posisi geometris berimpit. Toleransi dihitung relatif terhadap diagonal bounding box; jumlah temuan tersedia pada `topology.zero_length_edges`. Ini merupakan indikator cacat geometri yang perlu ditinjau, bukan perbaikan otomatis.


### Audit geometri yang sadar skala v0.2.56

Ambang luas muka degenerat kini dihitung relatif terhadap kuadrat diagonal bounding box, sedangkan ambang dimensi mesh mengikuti skala diagonal. Perubahan ini mengurangi ketergantungan pada satuan koordinat sehingga model sangat kecil tidak otomatis dianggap rusak hanya karena luas absolutnya kecil, sementara muka yang nyaris kolinear pada model berskala besar tetap dapat ditandai. Audit tetap bersifat diagnostik dan tidak mengubah geometri.


### Deteksi quad yang saling menyilang v0.2.57

Audit geometri kini memeriksa quad yang urutan vertex-nya membentuk poligon silang (bow-tie). Empat titik diproyeksikan ke bidang best-fit menggunakan SVD, lalu dua pasang sisi berhadapan diuji terhadap perpotongan, termasuk sentuhan/kolinearitas. Temuan dilaporkan melalui `topology.self_intersecting_quad_faces` dan peringatan `quad_self_intersecting`. Pemeriksaan ini diagnostik; tidak melakukan triangulasi atau perubahan mesh otomatis. Quad cekung yang valid tidak ditandai hanya karena bentuknya cekung.


### Audit ketidakplanaran quad v0.2.58

Audit geometri memeriksa deviasi empat titik quad terhadap bidang best-fit menggunakan SVD. Deviasi maksimum dinormalisasi terhadap diagonal lokal quad, sehingga pemeriksaan lebih konsisten pada skala koordinat berbeda. Laporan menyediakan `topology.non_planar_quad_faces` dan `topology.max_quad_planarity_deviation`; temuan memunculkan peringatan `quad_non_planar`. Karena quad non-planar dapat disengaja pada permukaan lengkung, hasilnya merupakan indikator untuk ditinjau dan tidak otomatis membatalkan mesh atau mengubah geometri. Pemeriksaan quad silang dan ketidakplanaran memakai satu SVD per muka.


### Koreksi toleransi geometri 2D v0.2.59
Uji perpotongan sisi quad kini memisahkan toleransi orientasi yang berdimensi panjang kuadrat dari toleransi jarak titik-ke-batas yang berdimensi panjang. Ini mencegah toleransi yang terlalu longgar atau terlalu ketat ketika model berubah skala.


### v0.2.65 — Validasi sebelum konversi integer

Audit hitungan insidensi sisi dan orientasi muka kini memeriksa batas rentang pada data sumber sebelum konversi ke int64. Ini mencegah integer unsigned yang sangat besar mengalami overflow dan berubah menjadi indeks/hitungan yang tampak valid.


### v0.2.66 — Guard rentang numerik geometri float64

Audit mesh kini membedakan koordinat finite dari koordinat yang aman diproses oleh operasi geometri float64. Skala ekstrem dapat menyebabkan overflow pada cross product, norma, luas, dan SVD meskipun seluruh koordinat masih finite. Kondisi tersebut ditolak sebelum perhitungan dengan error `skala_koordinat_di_luar_rentang_numerik`; laporan menambahkan `geometric_range_safe` dan mengosongkan `bounds` yang tidak aman. Ini merupakan batas numerik eksplisit, bukan koreksi otomatis atau validasi anatomi.


Versi 0.2.70 memperketat validasi tipe numerik real, indeks sendi, dan bobot skinning sebelum rangka digunakan.


Versi 0.2.71 memperbaiki akumulasi linear blend skinning agar selalu memakai float64. Ini mencegah koordinat pecahan hasil transformasi terpotong ketika vertex sumber disimpan sebagai integer.

### Kanonisasi input skinning v0.2.72

Setelah lolos audit, konstruktor rangka mengubah vertex dan bobot ke float64 serta indeks sendi ke int64 sebelum data dipakai pada perhitungan rig. Ini memastikan indeks bertipe float yang bernilai bulat tetap dapat digunakan secara aman dan mencegah nilai yang overflow saat konversi masuk ke rig. Kanonisasi ini tidak mengoreksi bobot atau membuktikan ketepatan anatomi.

## Pembaruan v0.2.73

Konstruktor rangka kini memvalidasi kelengkapan dan bentuk koordinat semua sendi, menolak nilai yang tidak aman, serta menyimpan posisi istirahat sebagai salinan `float64`.


## Pembaruan v0.2.74

Konstruktor rangka kini menolak koordinat vertex dan posisi sendi yang meskipun finite, terlalu besar untuk operasi geometri float64 yang aman. Hal ini mencegah overflow pada pengurangan koordinat, norma Euclidean, rentang mesh, dan pengukuran panjang tulang. Perhitungan panjang tulang juga menggunakan posisi kanonis yang telah disalin ke `self.P`. Guard ini adalah perlindungan numerik, bukan pengukuran anatomi atau skala dunia nyata.


## Pembaruan v0.2.75

Audit deformasi mesh kini menerapkan validasi tipe numerik real secara ketat, menolak face boolean dan indeks di luar rentang sebelum konversi, serta memeriksa rentang koordinat sebelum operasi geometri. Norma perpindahan dan luas menggunakan `hypot` untuk mengurangi risiko overflow pada perhitungan norma. Perubahan ini memperkuat keandalan diagnostik deformasi, tetapi tidak menggantikan evaluasi visual atau penilaian anatomi.


## Pembaruan v0.2.76
Validasi parameter pada audit deformasi kini memastikan toleransi luas dan batas rasio berupa skalar numerik real finite. Input string, boolean, array, kompleks, NaN/tak hingga, serta hubungan batas yang tidak valid ditolak secara terkontrol.
\n\n### Catatan rilis v0.2.82\n\nGenerator visual-hull enam tampilan kini menghasilkan winding segitiga berorientasi keluar. Ini penting agar pencahayaan, back-face culling, ekspor mesh, dan proses lanjutan yang bergantung pada normal muka tidak memperlakukan permukaan tertutup seolah-olah menghadap ke dalam. Perbaikan ini tidak menambah detail anatomi atau mengatasi keterbatasan visual hull pada cekungan yang tidak terlihat.\n\n\n### Pembaruan v0.2.83 — retensi enam tampilan\n\nPada lembar 12 kotak, keenam panel proyeksi utama (depan, belakang, atas, kiri, kanan, bawah) kini diteruskan ke pipeline rekonstruksi. Sebelumnya parser hanya mengembalikan empat tampilan sehingga data atas dan bawah yang disediakan pengguna hilang sebelum proses pembentukan volume. Ini memperbaiki kelengkapan masukan, tetapi tidak otomatis menjamin registrasi antartampilan atau akurasi anatomi; hasil tetap perlu diperiksa pada tahap Periksa.\n

### Panduan unggah GitHub untuk v0.2.83

Unduh arsip `Gambar3D_v0.2.83_GitHubPages_Root.zip`, ekstrak, lalu unggah **isi folder hasil ekstrak** ke root repository GitHub (pastikan `index.html` berada langsung di root repository). Aktifkan **Settings → Pages → Deploy from a branch → main → /(root)**. Untuk pengembangan lokal, ekstrak `Gambar3D_v0.2.83_Source.zip` dan jalankan `python -m http.server 8000` dari folder `Gambar3D`.

### Enam tampilan pada lembar 12 panel

Parser lembar 12 panel kini mempertahankan tampak depan, belakang, atas, kiri, kanan, dan bawah. Pada lembar hewan, jalur segmentasi `satwa_potong` memproses keenam proyeksi tersebut; pada jalur lembar umum/kostum, `lembar.tampilan` juga meneruskan panel atas dan bawah. Pastikan keenam gambar menggambarkan objek dan pose yang sama. Panel close-up dan pose gerak tidak digunakan sebagai pengganti proyeksi ortografis.


Versi pengembangan saat ini: **0.2.84**. Perbaikan terbaru mencakup preservasi titik endpoint rangka humanoid untuk pembuatan klip animasi.


Versi pengembangan saat ini: **0.2.85**. Astra kini menggunakan profil kualitas lebih tinggi dan audit konsistensi tampak atas/bawah. Tampilan dengan pose/skala yang tidak selaras akan ditandai dan tidak dipaksakan menjadi kendala geometri.


Catatan v0.2.85: pada humanoid berdiri, panel atas/bawah dicatat tetapi tidak dijadikan kendala volume karena bukan siluet footprint seluruh tubuh yang sebanding dengan tampak depan/samping. Kualitas Astra ditingkatkan ke target sekitar 12.000 quad.


Versi pengembangan: **0.2.86**. Ekstraktor kini memanfaatkan panel close-up tekstur/bulu untuk baking atlas hewan, dan audit skinning hewan diperbaiki agar sesuai dengan penyimpanan bobot sparse top-4. Perbaikan validator tidak berarti kualitas deformasi anatomi telah tervalidasi.


Versi pengembangan: **0.2.87**. Ekspor GLB memilih diagonal quad berdasarkan kualitas triangulasi. Peringatan quad silang pada mesh sumber tetap dipertahankan dan harus diperbaiki pada tahap pembentukan geometri.


Versi pengembangan: **0.2.88**. Klasifikasi otomatis lembar manusia/hewan dibuat lebih konservatif dengan ukuran lebar tubuh per baris untuk mengurangi salah deteksi akibat senjata atau aksesori yang melebar.
