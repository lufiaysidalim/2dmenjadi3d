# Crosswalk karakter Sniper Arena ke taxonomy Gambar3D

Versi data: 0.1 (2026-12-26)

## Tujuan

File `data/karakter_sniper_arena.json` menyimpan 118 karakter dari master daftar karakter Sniper Arena. Setiap karakter diberi ID stabil `SA-001` sampai `SA-118`. ID tersebut terpisah dari ID taxonomy Gambar3D (`OBJ-*`, `KND-*`, dan ID lain).

## Aturan integrasi

- Data deskriptif asli dari Excel dipertahankan.
- `classification_id` sengaja bernilai `null` sampai pemetaan disetujui melalui validasi anatomi.
- `keluarga_anatomi_usulan` adalah hipotesis kerja berdasarkan deskripsi dan gerak, bukan klasifikasi final.
- `status_pemetaan` dimulai sebagai `belum_divalidasi`.
- Kandidat pada workbook crosswalk adalah hasil pencarian heuristik; skor bukan probabilitas dan tidak boleh diperlakukan sebagai persetujuan otomatis.
- Jika skor kandidat rendah, karakter ditandai `TIDAK ADA PADANAN KUAT`. Ini bukan bukti bahwa model tidak dapat dibuat; bisa berarti taxonomy belum memiliki keluarga yang sesuai.

## Hasil inventarisasi

- 118 karakter dari master Excel.
- 109 entri taxonomy yang sudah ada.
- 118 ID karakter unik dibuat.
- Tidak ada ID taxonomy yang ditetapkan otomatis pada master JSON.
- Karakter seperti bekicot menunjukkan kebutuhan penting: taxonomy biologis saat ini belum memiliki gastropoda yang sesuai, sehingga perlu diputuskan apakah menambah kelas atau membuat template khusus.

## Tahapan validasi wajib

1. Anatomi: bentuk tubuh, jumlah anggota gerak, simetri, segmentasi, sayap, ekor, cangkang, dan komponen khusus.
2. Tampak referensi: tentukan foto depan/samping/atas atau serong yang benar-benar dibutuhkan oleh keluarga model.
3. Skeleton: tentukan apakah memakai rig humanoid, quadruped, sayap, segmental, mekanis, atau root-only.
4. Gerak: pastikan rig mendukung gerak utama yang tercantum pada master (misalnya melompat, merayap, terbang, berenang, melayang, atau beroda).
5. Keputusan taxonomy: tetapkan satu ID yang ada, atau usulkan kelas baru dengan alasan teknis.
6. Regression: uji mesh, deformasi, ekspor GLB, dan performa untuk karakter representatif sebelum batch penuh.

## Batasan

Kecocokan nama tidak menjamin kecocokan topologi atau rig. Monster hibrida, zombie, robot berbentuk hewan, objek melayang, dan agen dengan deskripsi gerak yang belum jelas memerlukan keputusan desain tersendiri. Jangan memaksa mereka ke template terdekat hanya agar semua baris memiliki ID.
