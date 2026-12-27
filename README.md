## Guide-to-Parent-Surface Clearance Audit — v0.3.15

Modul `audit_guide_terhadap_permukaan(vertices, faces, origins, directions, lengths, clearance, samples_per_guide=12, max_samples=250000)` mengukur jarak setiap sampel pada guide lurus terhadap seluruh segitiga valid pada mesh induk. Laporan mencakup jarak minimum yang tersampel, indeks segitiga terdekat, posisi relatif sepanjang guide, dan status pelanggaran clearance.

Contoh:

```python
from guide_detail import audit_guide_terhadap_permukaan

report = audit_guide_terhadap_permukaan(
    vertices, faces, origins, directions, lengths,
    clearance=0.01,
    samples_per_guide=16,
)
```

**Batas interpretasi:** ini adalah audit jarak sampel, bukan signed distance atau klasifikasi inside/outside. Bagian lintasan di antara sampel dapat luput. Pencarian segitiga terdekat menggunakan BVH/AABB tree. Radius/ketebalan guide dan geometri tabung akhir belum diperhitungkan. Tingkat sampling perlu disesuaikan dengan skala geometri dan kelengkungan permukaan.

Lihat `CHANGELOG.md` untuk riwayat versi. Registry menyimpan kontrak metadata dan dependensi, bukan pemuat plugin otomatis.


### v0.3.15 — Akselerasi audit permukaan
Audit clearance guide terhadap mesh induk kini menggunakan BVH/AABB tree untuk mempercepat pencarian segitiga terdekat. Hasil tetap berbasis sampel sepanjang guide dan tidak mengklasifikasikan inside/outside atau melakukan collision resolution.


### v0.3.16 — Audit collision berbasis radius guide

Modul `audit_collision_guide_radius` memodelkan setiap guide sebagai kapsul berjari-jari konstan. Radius dapat berupa satu nilai umum atau nilai individual per guide. Broad-phase AABB spatial hash memakai ambang konservatif dari radius maksimum, kemudian narrow-phase mengukur jarak segmen 3D dan membandingkannya dengan jumlah radius kedua guide ditambah clearance. Hasil melaporkan pasangan yang beririsan/terlalu dekat dan estimasi kedalaman overlap.

**Batas interpretasi:** model kapsul adalah pendekatan terhadap ketebalan guide, bukan pemeriksaan mesh tabung poligonal. Audit belum memperbaiki posisi guide, belum memeriksa tabrakan dengan parent surface, dan belum menangani bentuk dengan radius yang berubah sepanjang guide.


### v0.3.17 — Signed distance dan inside/outside dengan preflight topologi

Fungsi `audit_titik_inside_outside_mesh(vertices, faces, points, surface_tolerance=1e-8, max_points=100000)` menghitung jarak titik-ke-permukaan memakai BVH. Untuk mesh tertutup 2-manifold dengan orientasi face konsisten, generalized winding number menentukan sisi permukaan: signed distance negatif berarti inside dan positif berarti outside. Titik dalam toleransi permukaan dilabeli `surface`.

Mesh terbuka, non-manifold, atau winding tidak konsisten tidak diberi tanda jarak; klasifikasinya `unknown` dan hanya jarak unsigned yang disediakan. Ini disengaja agar sistem tidak mengarang kepastian. Self-intersection dan shell yang saling tumpang tindih masih memerlukan penanganan khusus. Fungsi ini mengklasifikasikan titik, bukan volume guide atau tabung hasil ekstrusi.


### v0.3.18 — Resolusi collision guide berbasis kapsul

`resolusi_collision_guide_radius(origins, directions, lengths, radii, ...)` menghasilkan kandidat posisi pangkal guide baru dengan translasi iteratif agar overlap kapsul berkurang. Guide dapat dikunci melalui `fixed`, dan perpindahan kumulatif dibatasi oleh `max_displacement`. Fungsi tidak mengubah input, arah, panjang, atau radius guide.

Contoh:

```python
from guide_detail import resolusi_collision_guide_radius, audit_collision_guide_radius

result = resolusi_collision_guide_radius(
    origins, directions, lengths, radii,
    clearance=0.005, fixed=fixed_guides,
    max_iterations=30, relaxation=0.7, max_displacement=0.02,
)
# Selalu audit ulang kandidat sebelum dipakai pada pipeline.
check = audit_collision_guide_radius(
    result["origins"], directions, lengths, radii, clearance=0.005
)
```

**Batas keselamatan geometri:** solver ini hanya menerjemahkan guide dan tidak mempertahankan pangkal pada permukaan induk. Ia tidak menjamin solusi global atau bebas collision pada semua konfigurasi; collision tersisa dilaporkan secara eksplisit. Belum ada proyeksi kembali ke parent surface.

### Generic detail geometry framework (v0.3.19)

`py/generic_detail.py` menyediakan katalog kontrak keluarga detail yang extensible. Setiap keluarga mendeskripsikan `id`, `family`, port input/output, dependensi, serta skema parameter bertipe (`number`, `integer`, `boolean`, `string`, `enum`, `vector3`). Parameter instance divalidasi terhadap tipe, rentang, default, dan kewajiban field. Keluarga baru dapat didaftarkan tanpa mengubah daftar jenis objek inti.

Contoh:

```python
from generic_detail import katalog_detail_contoh
catalog = katalog_detail_contoh()
instance = catalog.instantiate("detail.generic_strand", {
    "radius": 0.025,
    "segments": 12,
})
```

Status `validated_instance_contract` berarti kontrak dan parameternya valid; bukan berarti mesh akhir telah dibuat. Katalog ini bukan dynamic code/plugin loader dan belum mengintegrasikan generator khusus, material, collision, LOD, simulasi, atau UI.

## Adaptive Detail Density / LOD (v0.3.20)

`py/adaptive_density.py` menyediakan perencana LOD deterministik berdasarkan ukuran proyeksi dalam piksel, kepentingan visual, biaya per elemen, serta anggaran perangkat. Fungsi `rencana_kepadatan_adaptif()` menghasilkan tingkat LOD, jumlah elemen yang diinginkan dan dialokasikan, serta laporan pemakaian anggaran. Profil perangkat dapat membatasi `budget_units` dan menyesuaikan `quality_scale`.

Modul ini masih berupa **planner**: ia tidak membuat mesh, tidak mengukur frame time GPU/CPU secara langsung, dan belum terhubung ke kamera atau renderer browser. Ukuran proyeksi harus disediakan oleh pemanggil.


### v0.3.21 — Jembatan instance detail dan LOD

`py/detail_pipeline.py` menyediakan `rencana_lod_instansi(catalog, instances, budget_units, ...)`.
Fungsi ini memvalidasi setiap instance melalui `GenericDetailCatalog.instantiate()` sebelum
meneruskan kebutuhan ukuran proyeksi, kepentingan visual, jumlah dasar, dan biaya elemen ke
perencana LOD. Keluarga yang tidak terdaftar, parameter yang tidak sesuai skema, field wajib
yang hilang, dan ID duplikat ditolak. Hasil menyertakan kontrak instance tervalidasi,
identitas keluarga, alokasi LOD, serta laporan anggaran.

**Batas implementasi:** keluaran masih berupa rencana; tidak ada mesh yang dibuat. Integrasi
renderer, proyeksi kamera aktual, material, pengukuran frame time, dan uji pada perangkat
fisik masih menjadi pekerjaan berikutnya.

## GLB 2.0 structural audit (v0.3.23)

Modul `py/audit_glb.py` memeriksa kontainer GLB 2.0 dan konsistensi referensi internal tanpa dependensi eksternal. Audit meliputi header/chunk, JSON, buffer, bufferView, accessor, mesh attributes/material, node, skin/joint, animation sampler/target, serta texture/image. Laporan juga memuat jumlah komponen dan estimasi segitiga untuk primitive mode TRIANGLES.

Pada v0.3.24, `py/audit_mesh.py` memperluas audit ke data geometri aktual: jumlah vertex/segitiga, boundary edge, non-manifold edge, segitiga degenerat, keberadaan NORMAL dan TEXCOORD_0, rentang UV, serta jumlah bobot skin per vertex. Vertex dengan posisi identik dikelompokkan saat menghitung edge agar seam UV tidak otomatis dianggap sebagai boundary. Ini adalah audit diagnostik; tidak mengubah mesh dan tidak menyatakan kualitas anatomi/visual. Accessor sparse dan primitive non-TRIANGLES belum dianalisis penuh.

```python
from audit_glb import audit_glb
report = audit_glb("discover/KND-001.glb")
print(report["valid"], report["metrics"]["triangle_count_estimate"])
```

Hasil audit contoh tersimpan di `reports/KND-001_glb_audit.json`. Audit ini hanya memeriksa struktur file dan referensi; bukan penilaian anatomi, bentuk, tekstur, rig deformation, animasi, atau kompatibilitas engine. Lihat `CHANGELOG.md` untuk batasan versi.


## Surface quality audit (v0.3.25)

Audit mesh kini juga mengukur konsistensi arah winding pada edge manifold, posisi non-finite, serta panjang vektor NORMAL. Normal dianggap non-unit bila deviasi panjangnya melebihi 0,02; normal nol atau non-finite dilaporkan terpisah. Ringkasan metrik tersedia pada `mesh_audit.totals` dan `metrics` laporan GLB. Pemeriksaan winding hanya bermakna untuk edge yang dipakai tepat dua face; boundary dan non-manifold tetap dilaporkan tersendiri. Audit bersifat diagnostik dan tidak membalik face atau menghitung ulang normal otomatis.


## Runtime hotfix (v0.3.26)
Memperbaiki kesalahan sintaks JavaScript pada `js/app.js` yang menghentikan pemuatan modul utama. Perbaikan ini memulihkan pemasangan event handler untuk kontrol antarmuka, termasuk mode Advanced dan pemilihan berkas. Setelah mengunggah paket GitHub Pages baru, verifikasi label `v0.3.26` dan jalankan checklist di `GITHUB_PAGES_UJI.md`.
