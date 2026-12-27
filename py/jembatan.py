"""Penghubung antara JavaScript (Pyodide) dan modul Python."""

import json

import numpy as np

import alur
import ekspor_pose
import export
import kepala_mata
import lembar
import validasi_panel
import pindai
import reliabilitas
import audit_rekonstruksi
import satwa_potong
import template_anatomi
import checkpoint
import audit_geometri
import views
import visual_hull
import templat


def _larik(buf, *bentuk):
    return np.frombuffer(bytes(buf.to_py() if hasattr(buf, "to_py") else buf), np.uint8).reshape(*bentuk).copy()


def latar(buf, w, h, isi_celah, metode):
    """Alpha objek. metode: otomatis / polos / rumit. None jika gagal."""
    rgba = _larik(buf, h, w, 4)
    alpha = None if metode == "rumit" else views.latar_polos(rgba, isi_celah)
    cara = "polos"
    if alpha is None and metode != "polos":
        alpha, cara = pindai.grabcut(rgba, isi_celah), "rumit"
    return None if alpha is None else dict(alpha=alpha.tobytes(), cara=cara)


def rapikan(buf, w, h, alpha, kuas, isi_celah):
    """Koreksi pemisahan latar dengan coretan pengguna (GrabCut diulang)."""
    hasil = pindai.grabcut(_larik(buf, h, w, 4), isi_celah, awal=_larik(alpha, h, w), kuas=_larik(kuas, h, w))
    return None if hasil is None else hasil.tobytes()


def pisahkan(buf, w, h, satukan=False):
    kotak = views.deteksi(_larik(buf, h, w), satukan)
    return [dict(x=k[0], y=k[1], w=k[2], h=k[3], nama=n)
            for k, n in zip(kotak, views.tebak_label(kotak))]


def _panel_rgba(gambar, nama="panel"):
    """Normalisasi panel RGB/RGBA menjadi uint8 RGBA kontigu untuk Canvas ImageData."""
    a = np.asarray(gambar, dtype=np.uint8)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(
            f"Panel '{nama}' harus berupa gambar RGB/RGBA; bentuk diterima {a.shape}."
        )
    if a.shape[2] == 3:
        alpha = np.full(a.shape[:2] + (1,), 255, dtype=np.uint8)
        a = np.concatenate((a, alpha), axis=2)
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.nbytes != w * h * 4:
        raise ValueError(f"Ukuran RGBA panel '{nama}' tidak konsisten.")
    return a


def pisah_lembar(buf, w, h, paksa=False, isi="auto"):
    """Lembar acuan 12 kotak -> foto tiap tampak yang sudah tanpa latar. isi: auto / manusia / hewan.
    Lembar hewan menghasilkan enam tampak ditambah close-up bulu/sisik ("petak_bahan")."""
    rgba = _larik(buf, h, w, 4)
    hewan = isi == "hewan" or (isi == "auto" and satwa_potong.lembar_hewan(rgba, paksa))
    if hewan:
        potongan = satwa_potong.potong_lembar(rgba, paksa)
        if potongan is None:
            return None
        hasil, detail, _ = potongan
        bahan = detail["bahan"]
        hasil = dict(hasil, petak_bahan=np.dstack([bahan, np.full(bahan.shape[:2], 255, np.uint8)]))
        wajah = detail["wajah_depan"]                      # untuk mata, hidung, dan mulut yang tajam
        hasil["wajah_dekat"] = np.dstack([wajah, np.full(wajah.shape[:2], 255, np.uint8)])
    else:
        hasil = lembar.tampilan(rgba, paksa)
    if not hasil or "depan" not in hasil:
        return None

    # Kontrak JavaScript: setiap panel dikirim sebagai RGBA uint8.
    bagian = []
    for nama, gambar in hasil.items():
        a = _panel_rgba(gambar, nama)
        h_panel, w_panel = a.shape[:2]
        bagian.append(dict(nama=nama, w=w_panel, h=h_panel, rgba=a.tobytes()))
    audit = validasi_panel.audit(rgba, paksa)
    # Kirim pratinjau ringkas seluruh 12 petak agar pengguna dapat memverifikasi
    # isi aktual, bukan hanya mengandalkan label dan indikator teknis.
    pratinjau_panel = validasi_panel.pratinjau(rgba, paksa)
    return dict(hewan=hewan, bagian=bagian, audit_panel=audit,
                pratinjau_panel=pratinjau_panel)


def mata(buf, w, h):
    """Usulan letak kedua mata pada foto wajah dekat (bagian 0..1), atau None."""
    hasil = kepala_mata.mata_depan(np.ascontiguousarray(_larik(buf, h, w, 4)[..., :3]))
    if hasil is None:
        return None
    return json.dumps([[hasil[0][0] / w, hasil[0][1] / h], [hasil[1][0] / w, hasil[1][1] / h]])


def titik(buf, w, h, param_json):
    return json.dumps(alur.titik_editor(_larik(buf, h, w, 4), json.loads(param_json)))



def nilai_referensi(buf, w, h):
    """Nilai kualitas mask setiap tampak; tidak mengubah gambar asli."""
    return reliabilitas.nilai(_larik(buf, h, w))


def audit_masukan(daftar):
    """Audit tampilan masukan sebelum rekonstruksi; hasil tidak mengubah foto."""
    gambar = {}
    for item in (daftar.to_py() if hasattr(daftar, "to_py") else daftar):
        nama, w, h = item["nama"], int(item["w"]), int(item["h"])
        gambar[nama] = _larik(item["rgba"], h, w, 4)
    hasil = audit_rekonstruksi.audit_semua_tampilan(gambar)
    # Mask internal tidak dikirim kembali ke JavaScript.
    for nilai in hasil["views"].values():
        nilai.pop("mask", None)
    return hasil


def audit_referensi_enam_tampilan(daftar):
    """Preflight enam foto sebelum proses pembentukan geometri."""
    gambar = {}
    for item in (daftar.to_py() if hasattr(daftar, "to_py") else daftar):
        nama, w, h = item["nama"], int(item["w"]), int(item["h"])
        gambar[nama] = _larik(item["rgba"], h, w, 4)
    return audit_rekonstruksi.audit_referensi_enam_tampilan(gambar)



def audit_konsistensi_enam_tampilan(daftar):
    """Peringatan kasar konsistensi ukuran dan siluet enam tampilan."""
    gambar = {}
    for item in (daftar.to_py() if hasattr(daftar, "to_py") else daftar):
        nama, w, h = item["nama"], int(item["w"]), int(item["h"])
        gambar[nama] = _larik(item["rgba"], h, w, 4)
    return audit_rekonstruksi.audit_konsistensi_enam_tampilan(gambar)


def peta(buf, w, h):
    return [dict(nama=n, png=data) for n, data in pindai.peta_pindai(_larik(buf, h, w, 4))]


def daftar_template_anatomi():
    """Daftar spesifikasi template keluarga anatomi."""
    return template_anatomi.daftar_keluarga()


def audit_struktur_template_rangka(keluarga=None, opsi_json="{}"): 
    """Audit struktur definisi rantai rangka templat."""
    return templat.audit_struktur_template(keluarga, json.loads(opsi_json))


def validasi_template_anatomi(keluarga, bagian_json):
    """Validasi kelengkapan daftar bagian terhadap template keluarga."""
    return template_anatomi.validasi_template(keluarga, json.loads(bagian_json))


SIMPAN = {}             # nomor versi -> model, untuk unduhan pose terpilih
MAKS_SIMPAN = 6


def ekspor(nomor, jenis, nama_json, saat_json):
    if nomor not in SIMPAN:
        return None
    data, akhiran = ekspor_pose.unduhan(SIMPAN[nomor], jenis, json.loads(nama_json), json.loads(saat_json))
    return dict(data=data, akhiran=akhiran)


def bangun(daftar, param_json, lapor):
    tampilan = {}
    for d in (daftar.to_py() if hasattr(daftar, "to_py") else daftar):
        tampilan[d["nama"]] = np.frombuffer(bytes(d["rgba"]), np.uint8).reshape(d["h"], d["w"], 4).copy()
    m = alur.bangun(tampilan, json.loads(param_json), lapor)
    lapor("Menyimpan GLB...", 92)
    glb = export.glb(m)
    nomor = max(SIMPAN, default=0) + 1
    SIMPAN[nomor] = m
    for lama in sorted(SIMPAN)[:-MAKS_SIMPAN]:
        del SIMPAN[lama]
    return dict(glb=glb, nomor=nomor, garis=m["garis_glb"].tobytes(), statistik=m["statistik"])



def audit_provenance_template_anatomi(keluarga, bagian_json):
    """Audit anatomi per keluarga dengan provenance bagian."""
    return template_anatomi.audit_provenance(keluarga, json.loads(bagian_json))



def buat_rencana_rekonstruksi_anatomi(mode, keluarga, tampilan_json, bukti_json):
    """Buat rencana rekonstruksi terpadu dari keluarga, tampilan, dan provenance."""
    return template_anatomi.buat_rencana_rekonstruksi(
        mode, keluarga, json.loads(tampilan_json), json.loads(bukti_json)
    )


def ekspor_checkpoint_geometri(nomor):
    """Ekspor checkpoint geometri dari model yang masih tersimpan di sesi."""
    if nomor not in SIMPAN:
        return None
    return checkpoint.ekspor_checkpoint(SIMPAN[nomor])


def validasi_checkpoint_geometri(buf):
    """Validasi arsip checkpoint portabel tanpa memasukkannya ke scene aktif."""
    hasil = checkpoint.baca_checkpoint(buf)
    return dict(valid=True, format=hasil["metadata"]["format"],
                version=hasil["metadata"]["version"],
                fields=hasil["metadata"]["fields"],
                vertex_count=int(len(hasil["arrays"]["v"])),
                face_count=int(len(hasil["arrays"]["muka"])),
                catatan=hasil["metadata"].get("catatan", ""))


def pulihkan_checkpoint_geometri(buf):
    """Pulihkan mesh checkpoint menjadi GLB yang dapat dimuat viewer."""
    model = checkpoint.model_dari_checkpoint(buf)
    glb = export.glb(model)
    nomor = max(SIMPAN, default=0) + 1
    SIMPAN[nomor] = model
    for lama in sorted(SIMPAN)[:-MAKS_SIMPAN]:
        del SIMPAN[lama]
    return dict(glb=glb, garis=model["garis_glb"].tobytes(), nomor=nomor,
                statistik=model["statistik"], param=model["param"],
                vertex_count=int(len(model["v"])), face_count=int(len(model["muka"])))


def orientasikan_mesh(vertices_json, faces_json):
    """Usulkan koreksi winding muka tanpa mengubah model aktif."""
    return audit_geometri.orientasikan_muka(
        json.loads(vertices_json), json.loads(faces_json)
    )


def bersihkan_topologi_mesh(vertices_json, faces_json, toleransi_luas=1e-12):
    """Buat usulan pembersihan muka tanpa mengubah model aktif."""
    return audit_geometri.bersihkan_muka_konservatif(
        json.loads(vertices_json), json.loads(faces_json), toleransi_luas
    )


def usulkan_perbaikan_topologi_mesh(vertices_json, faces_json, toleransi_luas=1e-12, views_json="[]"):
    """Usulkan rangkaian perbaikan topologi tanpa mengubah model aktif."""
    return audit_geometri.usulkan_perbaikan_topologi(
        json.loads(vertices_json), json.loads(faces_json), toleransi_luas, json.loads(views_json)
    )


def haluskan_mesh_visual_hull_tervalidasi(vertices_json, faces_json, iterasi=5):
    """Smoothing mesh kandidat dengan audit kualitas dan rollback otomatis."""
    return visual_hull.haluskan_mesh_tervalidasi(
        json.loads(vertices_json), json.loads(faces_json), iterasi=iterasi
    )


def bangun_visual_hull_enam_tampilan(masks_json, resolusi=32, penghalusan=0):
    """Bangun kandidat visual-hull dari enam mask yang sudah disejajarkan."""
    return visual_hull.bangun_visual_hull(json.loads(masks_json), resolusi, penghalusan=penghalusan)




def audit_tepi_mask_visual_hull(masks_json, margin_piksel=1):
    return visual_hull.audit_mask_tepi_enam_tampilan(
        json.loads(masks_json), margin_piksel=margin_piksel
    )


def audit_komponen_mask_visual_hull(masks_json, minimum_komponen=2):
    """Audit fragmentasi komponen pada enam mask."""
    return visual_hull.audit_komponen_mask_enam_tampilan(
        json.loads(masks_json), minimum_komponen=minimum_komponen
    )


def audit_alignment_mask_visual_hull(masks_json, toleransi=0.15):
    return visual_hull.audit_konsistensi_mask_enam_tampilan(json.loads(masks_json), toleransi=toleransi)

def evaluasi_proyeksi_siluet_visual_hull(occupied_json, masks_json):
    """Audit proyeksi siluet enam arah pada grid voxel."""
    return visual_hull.evaluasi_proyeksi_siluet(
        json.loads(occupied_json), json.loads(masks_json)
    )

def hitung_normal_visual_hull(vertices_json, faces_json):
    """Hitung normal vertex untuk kandidat mesh visual-hull."""
    return visual_hull.hitung_normal_vertex(json.loads(vertices_json), json.loads(faces_json))


def hitung_normal_muka_visual_hull(vertices_json, faces_json):
    """Hitung normal dan luas per muka segitiga kandidat mesh."""
    return visual_hull.hitung_normal_muka(json.loads(vertices_json), json.loads(faces_json))


def audit_deformasi_pose(vertices_awal_json, vertices_pose_json, faces_json=None):
    """Audit deformasi pose melalui data mesh JSON."""
    import pose
    awal = np.asarray(json.loads(vertices_awal_json), dtype=float)
    posed = np.asarray(json.loads(vertices_pose_json), dtype=float)
    faces = None if faces_json is None else np.asarray(json.loads(faces_json))
    return pose.audit_deformasi_mesh(awal, posed, faces)


def audit_kontinuitas_animasi_pose(frames_vertex_json, faces_json=None):
    """Audit kesinambungan mesh antar-frame animasi."""
    import pose
    frames = np.asarray(json.loads(frames_vertex_json), dtype=float)
    faces = None if faces_json is None else np.asarray(json.loads(faces_json))
    return pose.audit_kontinuitas_animasi(frames, faces)


def audit_volume_animasi_pose(frames_vertex_json, faces_json, mesh_tertutup=False):
    """Audit perubahan volume antar-frame untuk mesh tertutup."""
    import pose
    frames = np.asarray(json.loads(frames_vertex_json), dtype=float)
    faces = np.asarray(json.loads(faces_json))
    return pose.audit_volume_animasi(frames, faces, mesh_tertutup=mesh_tertutup)


def audit_kedekatan_bagian_pose(frames_bagian_json, ambang_kedekatan=0.01,
                                jumlah_sampel_maks=5000):
    """Audit jarak permukaan antarbagian pada seluruh frame animasi."""
    import pose
    bagian = json.loads(frames_bagian_json)
    return pose.audit_kedekatan_bagian_animasi(
        bagian, ambang_kedekatan, jumlah_sampel_maks
    )


def audit_kedekatan_permukaan_mesh_pose(frames_bagian_json, ambang_kedekatan=0.01,
                                         jumlah_sampel_maks=2000):
    """Audit vertex-ke-permukaan segitiga antarbagian pada setiap frame."""
    import pose
    return pose.audit_kedekatan_permukaan_mesh_animasi(
        json.loads(frames_bagian_json), ambang_kedekatan, jumlah_sampel_maks
    )


def audit_irisan_mesh_antarbagian_pose(frames_bagian_json, toleransi=1e-9,
                                        batas_pasangan=100000):
    """Audit kandidat irisan segitiga antarbagian pada setiap frame."""
    import pose
    return pose.audit_irisan_mesh_antarbagian(
        json.loads(frames_bagian_json), toleransi, batas_pasangan
    )


def audit_integritas_mesh_animasi_pose(frames_bagian_json, mesh_tertutup=False,
                                        toleransi_irisan=1e-9, batas_pasangan=100000):
    """Laporan terpadu integritas mesh animasi per bagian."""
    import pose
    return pose.audit_integritas_mesh_animasi(
        json.loads(frames_bagian_json), mesh_tertutup,
        toleransi_irisan, batas_pasangan
    )
