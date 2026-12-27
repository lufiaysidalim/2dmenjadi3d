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
