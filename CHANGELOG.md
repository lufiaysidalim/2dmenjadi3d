## 0.3.38 — 2026-12-27

- Figur SA-088 MC dibuat ulang dari pencocokan terukur terhadap tiga sudut gambar acuan: bentuk, letak sendi, rambut, wajah, dan tekstur.
  - Bentuk (tumpang-tindih siluet): 94% depan, 90% belakang, 95% serong.
  - Warna (piksel yang cocok): 86% depan, 85% belakang, 86% serong. Target 90% untuk warna belum tercapai.
  - Skor hanya dapat diukur pada tiga sudut acuan; sisi lain diperiksa dengan mata.
  - Catatan acuan: pada tampak belakang, busur dan pisau ada di tangan yang berlawanan dengan tampak depan. Model mengikuti tampak depan.
- Figur boleh bertekstur sendiri (satu petak per bidang, figur.uv_petak).

## 0.3.37 — 2026-12-27

- SA-088 MC kini punya figur sendiri (py/figur_orang.py) mengikuti gambar acuan: rambut, wajah, hoodie bertudung, sendi bola, sepatu, busur, dan pisau, dengan 17 sendi dan gerakan Idle, Walk, Run, Jump, Attack, Crouch.
  - Saat acuan MC dipilih, foto tidak menentukan bentuk.

## 0.3.36 — 2026-12-27

- 26 acuan hewan (SA-001 s.d. SA-025 dan SA-030) kini punya figur sendiri (py/figur.py, figur_kaki4.py, figur_lain.py): kepala, telinga, badan, sendi, kaki, ekor, proporsi, warna, corak, dan pose dibangun mengikuti gambar acuan.
  - Saat acuan hewan dipilih, foto yang diunggah tidak menentukan bentuk. "Tanpa acuan" tetap membentuk dari foto.
  - Cukup foto depan; lembar samping/atas tidak wajib untuk figur acuan.
- Acuan manusia tidak berubah. SA-014 pada jenis humanoid tetap memakai mesin orang.
- Uji baru: tests/test_figur.py (mesh rapat, rangka, gerakan).

## 0.3.35 — 2026-12-27

- Database karakter Astra: 34 dari 118 karakter Sniper Arena (data/astra_karakter.json, gambar di data/astra_acuan/).
  - Pilihan "Acuan karakter" pada gaya Astra: warna tiap bagian, corak (loreng, bintik, belang, sisik), dan jumlah kepala manusia mengikuti acuan. Bentuk tetap dari foto.
  - Mata hewan Astra kini manik gelap tanpa putih mata, seperti gambar acuan.
- Perbaikan: kaki belakang hewan berekor besar bisa melayang di belakang badan.

## 0.3.34 — 2026-12-27

- Model Astra mengikuti Panduan Proporsi Astra Minimalist (data/proporsi_astra.json).
  - Manusia: dewasa 7,5 kepala, anak 6 kepala (jenis "Anak" atau kepala besar di foto): panjang badan, lengan, kaki, lebar bahu dan panggul.
  - Kepala yang sengaja besar (alien, kartun) dipertahankan sebagai varian.
  - Hewan berkaki empat, primata, reptil, kura, dan burung darat: rasio kepala, kaki, ekor, dan lebar badan ditarik ke rentang panduan.
  - Katak, ikan, ular, burung terbang, kelelawar, dan laba-laba belum diubah.
- Keterangan proporsi yang dipakai tampil di halaman hasil.

## 0.3.33 — 2026-12-27

Astra manusia/humanoid, dari lima lembar contoh baru:

- Ukuran kepala diambil dari foto bila lehernya terlihat (kepala besar alien dan anak tetap besar).
- Mata gelap besar (alien) dibentuk sebagai mata besar.
- Rambut panjang sewarna kulit/baju dan gaun panjang satu potong kini dikenali; bayangan lantai tidak jadi lempeng.
- Senjata panjang yang melintang di dada dibentuk (peredam, laras, teropong, popor) dan dipegang dua tangan; lengan terkunci saat bergerak.
- Sosok bertudung dengan wajah tertutup: tudung, mantel bergerigi, dan kacamata.
- Telinga makhluk yang menjulang jadi kerucut runcing.
- Garis ban pinggang dipakai untuk memisahkan celana yang sewarna kulit pucat.
- Gaun panjang mengikuti paha dan betis, sehingga tidak tertarik saat jalan atau duduk.

## 0.3.32 — 2026-12-27

- Astra manusia/humanoid dibentuk ulang mengikuti contoh acuan:
  - Kepala lonjong dengan dagu meruncing halus; hidung segitiga lancip; mata lonjong gelap.
  - Leher pendek yang selalu terlihat, dengan cincin kerah sebagai pemisah dari badan.
  - Pinggang ramping, bahu lebih datar, lengan lebih kurus dan menempel di bahu.
  - Rambut panjang: poni dua lempeng berbelah tengah dan rambut samping lurus.
  - Rok pendek jadi pelat-pelat terpisah dengan kain depan berwarna lebih gelap.
- Diperbaiki (Astra): potongan jubah, kaki, dan bayangan lantai tidak lagi menjadi lempeng tak beraturan; jubah kini satu lembar di belakang badan.

## 0.3.31 — 2026-12-27

- Baru: gaya **Astra** (simpel, simetris, sendi bola, warna rata). Pilihannya tampil sebagai dua kartu "Detail / Astra" di Mode Simpel maupun Advanced.
  - Manusia dan humanoid: badan bersegi, sendi bola, wajah sederhana, rambut dan rok berbentuk pelat; sayap, telinga, dan benda di luar badan jadi lempeng tipis.
  - Hewan: susunan berbeda per kelompok (kaki empat, kera, burung berdiri, burung terbang / kelelawar, ikan / paus, pari, ular / belut, kadal, kura-kura, katak, laba-laba). Ciri yang terbaca dari foto ikut dibuat: belalai dan gading gajah, surai dan moncong kuda, sayap terbuka, duri landak, ekor monyet.
- Diperbaiki (mesin hewan, Detail dan Astra): arah foto samping terbaca terbalik sehingga wajah menempel di pantat. Arah kepala kini dibaca dari gambarnya (19 dari 19 lembar contoh benar; aturannya disetel pada lembar-lembar itu).
- Diperbaiki (Detail): karakter bersayap tidak lagi menggembung; sayap jadi lempeng tipis di belakang badan.

## 0.3.30 — 2026-12-27

- Diperbaiki: kulit dan kain pucat di depan latar abu muda tidak lagi berlubang (cara pemotongan latar kedua, dipakai otomatis bila cara biasa melubangi objek). Sisa latar putih di sekitar rambut dan sela tangan dikupas.
- Baru: lengan dibentuk sebagai bagian terpisah dari badan dan pakaian, sehingga gerakan lengan tidak menarik kain. Tangan yang menempel pakaian dipotong menurut lengan di atasnya; lengan yang menempel penuh dipisahkan menurut lipatan / bayangan di foto.
- Lengan yang menyatu dengan sayap atau kostum berkaki banyak dikunci (gerakan lengan tidak dibuat).
- Diperbaiki: lekuk wajah orang berkulit pucat / abu-abu hanya diterapkan 40%.
- Diperbaiki: sisi kepala (telinga, rambut) kini diwarnai dari foto samping.

## 0.3.29 — 2026-12-27

- Diperbaiki: orang tampak gemuk dari samping bila memegang senjata/tongkat. Tonjolan kurus pada foto samping kini tidak menentukan tebal badan.
- Diperbaiki: gerakan menarik badan/kain sampai rusak. Bila lengan menempel badan atau memegang benda, lengan dikunci ke dada dan gerakan lengan tidak dibuat (ada keterangan di catatan hasil).
- Belum bisa: senjata dan aksesori masih menyatu dengan badan sebagai satu permukaan.

## 0.3.28 — 2026-12-27

- Halaman Periksa dirapikan: daftar 6 centang di atas dihapus, tiap gambar punya satu kartu persegi 1:1 yang besar.
- Pilihan per gambar: **Pakai / Ragu / Tidak**, tombol "Pakai semua", dan **Acuan utama** (boleh lebih dari satu).
- Acuan utama dan Ragu dipakai mesin: bobot bentuk samping/atas, pemilihan foto untuk warna, dan pencocokan hewan.
- Petak arsip (belum dipakai mesin) dipindah ke bagian terlipat.
- Diperbaiki: "Tidak" pada gambar detail kini benar-benar berlaku; mengganti wajah samping tidak lagi menimpa wajah depan.
- Diperbaiki: "Simpan proyek" gagal untuk hasil lembar orang yang memakai foto wajah.

## 0.3.27 — perbaikan agar aplikasi berjalan (tanpa fitur baru)
- File yang terunggah ke akar repositori dikembalikan ke `js/` dan `py/`. Folder `js/app.js` lama berisi `\n` harfiah yang mematikan seluruh tombol.
- `py/validasi_panel.py` dan `py/registrasi_tampilan.py` kini dimuat oleh `js/worker.js`; sebelumnya seluruh mesin Python gagal dimuat.
- Audit enam tampilan menerima data `memoryview`.
- Buka proyek: cadangan geometri dengan UV per sudut muka kini lolos validasi; bila cadangan bermasalah, foto tetap dibuka.
- Mode Simpel: permintaan mengetuk mata membuka Advanced, karena kotaknya tersembunyi di Mode Simpel.
- Pesan info hilang sendiri setelah 8 detik agar tidak menutupi tombol di HP.
- Teks `\n` yang tercetak di layar dihapus; keterangan mode Astra disamakan dengan setelan sebenarnya.
- Halaman contoh memakai `discover/KND-001.glb`; empat fungsi audit di worker kini menyiapkan Python dulu.

## 0.3.26 — JavaScript startup hotfix
- Fixed a literal `\n` sequence accidentally inserted between two JavaScript statements in `js/app.js`; this caused a fatal module parse error and prevented all application event handlers from being registered.
- Added a regression test that checks the affected source fragment and validates the expected upload/Advanced control wiring remains present.
- Updated visible application and sample-viewer version labels to 0.3.26.
- This is a runtime hotfix, not the planned UV/material quality-control milestone.
- GitHub Pages remains a static host: image upload and UI navigation should work after deployment, while Python reconstruction still depends on the browser worker, CDN availability, and browser resource limits.

## 0.3.21
- Added `py/detail_pipeline.py` to connect generic detail-family instance validation with adaptive LOD planning.
- Each instance is validated against its registered family schema before LOD allocation; unknown families, invalid parameters, missing fields, and duplicate IDs are rejected.
- Preserves deterministic global/device budget allocation and returns family identity plus validated instance contract in each plan item.
- Added seven integration tests covering valid instances, invalid family/parameters, missing fields, duplicate IDs, budget limits, and input immutability.
- Registered `optimization.detail_instance_lod_bridge` and raised the adaptive LOD planner's registry maturity to 42/100 to reflect the new tested contract bridge.
- Scope remains planning-only: no mesh generation, material creation, renderer integration, camera projection, or live frame-time measurement.

# Changelog

## 0.3.20
- Added `py/adaptive_density.py` with deterministic LOD selection from projected size and visual importance.
- Added global element-cost budgeting, per-device budget caps, quality scaling, custom LOD profiles, and explicit budget-limited reporting.
- Registered `optimization.adaptive_detail_lod` in the detail capability registry.
- Added tests for LOD selection, deterministic budget allocation, validation, zero-budget, empty input, and device profiles.
- Scope: planning only; no automatic mesh generation, live frame-time measurement, renderer integration, or camera projection integration yet.


## 0.3.18
- Menambahkan `resolusi_collision_guide_radius` untuk mengurangi overlap antar-guide berbasis model kapsul melalui translasi iteratif terbatas.
- Mendukung guide terkunci (`fixed`), relaksasi, batas perpindahan kumulatif, toleransi, dan laporan jumlah collision per iterasi.
- Menambahkan pencarian titik terdekat dua segmen 3D dan normal pemisah deterministik untuk sumbu yang berimpit.
- Solver mengembalikan kandidat posisi baru tanpa memutasi input; collision yang belum terselesaikan tetap dilaporkan.
- Menambahkan kontrak registry `validation.guide_collision_resolution` dan empat pengujian solver.
- Batasan: translasi guide belum mempertahankan ikatan pangkal pada parent surface, belum memperhitungkan anatomi/volume penghalang, dan bukan solver global. Hasil wajib diaudit ulang.

## 0.3.17
- Menambahkan `audit_titik_inside_outside_mesh` untuk menghitung jarak unsigned terdekat melalui BVH dan generalized winding number untuk klasifikasi bertanda.
- Signed distance hanya diaktifkan setelah preflight edge memastikan mesh tertutup 2-manifold dan orientasi face konsisten.
- Mesh terbuka atau winding tidak konsisten menghasilkan klasifikasi `unknown`, bukan dugaan inside/outside; titik pada toleransi permukaan diberi status `surface`.
- Menambahkan audit jumlah edge batas/non-manifold, batas jumlah query, penanganan face degenerat, dan kontrak registry `validation.point_inside_outside`.
- Menambahkan lima pengujian untuk tetrahedron tertutup, mesh terbuka, winding tidak konsisten, input kosong/invalid, dan face degenerat.
- Batasan: self-intersection dan shell bertumpuk dapat membuat winding ambigu; klasifikasi titik belum menjadi pemeriksaan volume guide atau collision resolution.

## 0.3.16
- Menambahkan `audit_collision_guide_radius` untuk audit tabrakan antar-guide dengan model kapsul berjari-jari konstan.
- Mendukung radius skalar maupun radius individual per guide serta clearance tambahan.
- Broad-phase memakai AABB spatial hash konservatif berdasarkan radius maksimum; narrow-phase memakai jarak minimum segmen 3D.
- Laporan memuat jarak sumbu, jarak yang disyaratkan, kedalaman overlap, jumlah kandidat, dan segmen overflow.
- Menambahkan kontrak registry `validation.guide_radius_collision` dan enam pengujian termasuk pembandingan 25 kasus acak terhadap brute-force.
- Batasan: model kapsul belum sama dengan mesh tabung poligonal; belum ada collision terhadap parent surface atau resolusi/geser otomatis.


## 0.3.15
- Mengganti pencarian jarak titik-ke-seluruh-segitiga pada audit guide-parent surface dengan binary AABB tree (BVH) median-split.
- Query nearest-triangle memakai lower-bound jarak titik-ke-AABB untuk pruning; leaf melakukan uji jarak titik-ke-segitiga yang sama seperti metode sebelumnya.
- Mempertahankan indeks face asli walau face degenerat diabaikan.
- Menambah uji pembandingan BVH terhadap brute-force pada query acak dan uji pemetaan indeks face.
- Batasan: audit tetap sampling sepanjang guide, belum signed distance/inside-outside, belum radius-aware, dan belum menyelesaikan collision.

### v0.3.14
- Menambahkan `audit_guide_terhadap_permukaan`: audit clearance guide terhadap parent mesh menggunakan sampling sepanjang guide dan jarak titik-ke-segitiga.
- Audit mengembalikan jarak sampel minimum per guide, indeks segitiga terdekat, parameter posisi sepanjang guide, dan daftar pelanggaran clearance.
- Menambahkan batas `max_samples` untuk mencegah permintaan sampling yang tidak terkendali.
- Menambahkan kontrak registry `validation.guide_parent_surface_clearance`.
- Menegaskan keterbatasan: bukan signed distance/inside-outside, bukan uji kontinu di antara sampel, belum memakai BVH, dan belum memperhitungkan radius geometri.

### v0.3.13
- Menambahkan audit kedekatan sepanjang segmen guide dengan AABB spatial hash dan jarak segmen 3D.

## v0.3.19
- Menambahkan `py/generic_detail.py`: kontrak keluarga detail generik berbasis skema parameter, port input/output, dependensi, katalog keluarga, validasi nilai instance, dan ekspor manifest.
- Menyediakan dua kontrak contoh netral (`strand` dan `sheet`) sebagai ilustrasi pola ekstensi, bukan daftar keluarga yang dibatasi.
- Menambahkan kontrak registry `geometry.generic_detail_framework`.
- Menegaskan batas implementasi: katalog memvalidasi definisi dan parameter; belum memuat dynamic plugin loader, generator geometri final, material, atau integrasi UI.
- Menambahkan pengujian untuk tipe/rentang parameter, default, required, duplikasi, salinan manifest, dan penambahan keluarga baru.

## 0.3.22
- Corrected the visible application version label to match the release version.
- Added a standalone GitHub Pages sample viewer at `contoh/` for the bundled `KND-001.glb` asset, including orbit controls, animation selection, wireframe toggle, and basic asset counts.
- Added explicit deployment/testing notes distinguishing static web preview from Python/Blender reconstruction modules.
- No claim of automatic reconstruction or renderer-integrated adaptive LOD; those remain separate development tasks.

## 0.3.23
- Added `py/audit_glb.py`, a dependency-free structural auditor for GLB 2.0 containers.
- Validates GLB header/chunk lengths, JSON parsing, buffer and bufferView bounds, accessor references, mesh attributes/materials, node/mesh/skin links, skin joints, animation sampler/node references, and texture/image links.
- Reports structural counts, file and BIN sizes, and an estimated triangle count from indexed/non-indexed triangle primitives.
- Audited bundled `discover/KND-001.glb`: structurally valid, 6,164 estimated triangles, 1 mesh, 1 primitive, 1 material, 2 textures/images, 1 skin, and 4 animations; no structural errors or warnings.
- Added seven unit tests for valid assets and malformed header, mesh reference, bufferView bounds, skin joint, invalid container, and input type.
- Scope: structural validation only. It does not assess visual quality, anatomy, UV correctness, deformation quality, animation quality, or game-engine compatibility.


## 0.3.24
- Menambahkan `py/audit_mesh.py` untuk memeriksa geometri mesh aktual dari accessor GLB, bukan hanya struktur kontainer.
- Menghitung vertex, segitiga, edge unik, boundary edge, non-manifold edge, dan segitiga degenerat (indeks berulang atau luas mendekati nol).
- Memeriksa keberadaan NORMAL dan TEXCOORD_0, rentang UV, serta jumlah bobot `WEIGHTS_0` per vertex terhadap toleransi jumlah 1,0 ± 0,02.
- Mengelompokkan vertex dengan posisi identik saat menghitung edge untuk mengurangi false-positive boundary pada seam UV.
- Mengintegrasikan ringkasan audit mesh ke laporan `audit_glb.py`; hasil KND-001: 3.820 vertex, 6.164 segitiga, 0 boundary edge, 0 non-manifold edge, 0 segitiga degenerat, UV dan normal tersedia, seluruh jumlah bobot skin berada pada 1,0.
- Menambahkan enam pengujian geometri: tetrahedron tertutup, triangle terbuka, segitiga degenerat, edge non-manifold, UV/bobot skin, dan UV hilang.
- Batasan: audit tidak memperbaiki mesh, tidak menilai bentuk anatomi/visual, tidak mengevaluasi kualitas normal secara numerik, dan belum menangani accessor sparse atau primitive selain TRIANGLES secara penuh.


## 0.3.25
- Memperluas `py/audit_mesh.py` dengan pemeriksaan konsistensi winding face pada edge manifold (dua face yang berbagi edge harus memiliki arah edge berlawanan).
- Menghitung posisi vertex non-finite serta NORMAL yang nol/non-finite dan NORMAL yang panjang vektornya menyimpang lebih dari 0,02 dari satu.
- Menambahkan metrik agregat baru ke laporan `audit_glb.py` tanpa mengubah mesh sumber.
- Menambahkan tiga pengujian untuk winding tidak konsisten, posisi NaN, dan kualitas panjang normal.
- Batasan: pemeriksaan winding bukan deteksi self-intersection; orientasi global shell dan kualitas shading visual masih perlu pemeriksaan lanjutan. Audit tetap diagnostik, bukan perbaikan otomatis.
