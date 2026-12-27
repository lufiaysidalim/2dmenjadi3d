"""Pose dan gerakan: diterapkan pada rangka, lalu disimpan sebagai animasi GLB.

Kerangka badan: x ke kanan gambar, y ke atas, z ke depan.
Pose ditulis sebagai ARAH tulang atau TARGET tangan/kaki (inverse kinematics),
sehingga tidak bergantung pada pose awal di foto.
"""

import numpy as np
from collections.abc import Mapping
from scipy.spatial.transform import Rotation

import properti
from rangka import INDUK, SENDI, UJUNG

PI = np.pi


def _n(a):
    a = np.asarray(a, float)
    return a / max(np.linalg.norm(a), 1e-9)


def _busur(a, b):
    """Rotasi terpendek yang membawa arah a ke arah b."""
    a, b = _n(a), _n(b)
    c = np.cross(a, b)
    s, d = np.linalg.norm(c), float(a @ b)
    if s < 1e-8:
        if d > 0:
            return np.eye(3)
        t = _n(np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0]))
        return Rotation.from_rotvec(t * PI).as_matrix()
    return Rotation.from_rotvec(c / s * np.arctan2(s, d)).as_matrix()


def rx(a):
    return Rotation.from_euler("x", a).as_matrix()


def _halus(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)



def audit_deformasi_mesh(vertices_awal, vertices_pose, faces=None, toleransi_luas=1e-8,
                         rasio_luas_min=0.05, rasio_luas_maks=20.0):
    """Audit deformasi pose tanpa mengubah geometri.

    Memeriksa validitas vertex/face, perpindahan vertex, face kolaps, serta
    perubahan luas face yang ekstrem. Face segitiga dan quad didukung; quad
    dipecah menjadi dua segitiga untuk pengukuran luas.
    """
    a_raw = np.asarray(vertices_awal)
    b_raw = np.asarray(vertices_pose)
    masalah = []
    if a_raw.ndim != 2 or a_raw.shape[1:] != (3,) or b_raw.shape != a_raw.shape or len(a_raw) == 0:
        return {"status": "review_required", "issues": ["bentuk_vertex_tidak_cocok"],
                "vertex_count": int(len(a_raw)) if a_raw.ndim else 0}
    def numerik_real(arr):
        return (np.issubdtype(arr.dtype, np.integer) or
                np.issubdtype(arr.dtype, np.floating))
    if not numerik_real(a_raw) or not numerik_real(b_raw):
        return {"status": "review_required", "issues": ["tipe_vertex_bukan_numerik_real"],
                "vertex_count": int(len(a_raw))}
    if not np.isfinite(a_raw).all() or not np.isfinite(b_raw).all():
        return {"status": "review_required", "issues": ["vertex_tidak_finite"],
                "vertex_count": int(len(a_raw))}
    with np.errstate(over="ignore", invalid="ignore"):
        a = a_raw.astype(np.float64, copy=False)
        b = b_raw.astype(np.float64, copy=False)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"status": "review_required", "issues": ["vertex_di_luar_rentang_float64"],
                "vertex_count": int(len(a))}
    # Selisih koordinat, cross product, dan luas face harus tetap berada
    # dalam rentang representasi float64 sebelum audit menghitung metrik.
    batas_geometri = np.sqrt(np.finfo(np.float64).max) / 16.0
    if np.any(np.abs(a) > batas_geometri) or np.any(np.abs(b) > batas_geometri):
        return {"status": "review_required", "issues": ["skala_vertex_di_luar_rentang_numerik"],
                "vertex_count": int(len(a))}
    # Parameter audit harus berupa skalar numerik real. Jangan biarkan string,
    # bool, array, atau bilangan kompleks lolos ke np.isfinite/perbandingan,
    # karena sebagian tipe tersebut memunculkan TypeError/ValueError di sini.
    def skalar_real_terbatas(nilai):
        if isinstance(nilai, (bool, np.bool_)):
            return None
        try:
            arr = np.asarray(nilai)
        except (TypeError, ValueError, OverflowError):
            return None
        if arr.ndim != 0 or not (np.issubdtype(arr.dtype, np.integer) or
                                 np.issubdtype(arr.dtype, np.floating)):
            return None
        try:
            hasil = float(arr)
        except (TypeError, ValueError, OverflowError):
            return None
        return hasil if np.isfinite(hasil) else None

    toleransi_luas = skalar_real_terbatas(toleransi_luas)
    rasio_luas_min = skalar_real_terbatas(rasio_luas_min)
    rasio_luas_maks = skalar_real_terbatas(rasio_luas_maks)
    if (toleransi_luas is None or rasio_luas_min is None or rasio_luas_maks is None or
            toleransi_luas < 0 or not (0 <= rasio_luas_min < 1 < rasio_luas_maks)):
        return {"status": "review_required", "issues": ["parameter_audit_tidak_valid"],
                "vertex_count": int(len(a))}

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        delta_vec = b - a
        delta = np.hypot.reduce(delta_vec, axis=1)
        diagonal = max(float(np.hypot.reduce(np.ptp(a, axis=0))), 1e-12)
    if not np.isfinite(delta).all() or not np.isfinite(diagonal):
        return {"status": "review_required", "issues": ["metrik_perpindahan_di_luar_rentang_numerik"],
                "vertex_count": int(len(a))}
    laporan = {"status": "valid", "issues": [], "vertex_count": int(len(a)),
               "max_displacement": float(delta.max(initial=0)),
               "mean_displacement": float(delta.mean()),
               "max_displacement_ratio": float(delta.max(initial=0) / diagonal),
               "collapsed_faces": 0, "extreme_shrink_faces": 0,
               "extreme_expand_faces": 0, "face_count": 0,
               "min_area_ratio": None, "max_area_ratio": None,
               "note": "Audit numerik; bukan penilaian anatomi atau kualitas gerakan artistik."}
    if faces is not None:
        raw = np.asarray(faces)
        if (raw.ndim != 2 or raw.shape[1] not in (3, 4) or
                not (np.issubdtype(raw.dtype, np.integer) or
                     np.issubdtype(raw.dtype, np.floating))):
            laporan["issues"].append("format_face_tidak_valid")
        elif (not np.isfinite(raw).all() or
              (not np.issubdtype(raw.dtype, np.integer) and
               not np.equal(raw, np.floor(raw)).all())):
            laporan["issues"].append("indeks_face_bukan_bilangan_bulat")
        elif raw.size and (raw.min() < 0 or raw.max() >= len(a)):
            laporan["issues"].append("indeks_face_tidak_valid")
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                f = raw.astype(np.int64, copy=False)
            if f.size and (f.min() < 0 or f.max() >= len(a)):
                laporan["issues"].append("indeks_face_tidak_valid")
            else:
                tris = [f[:, [0, 1, 2]]]
                if f.shape[1] == 4:
                    tris.append(f[:, [0, 2, 3]])
                tri = np.concatenate(tris, axis=0)
                silang_awal = np.cross(a[tri[:, 1]] - a[tri[:, 0]], a[tri[:, 2]] - a[tri[:, 0]])
                silang_pose = np.cross(b[tri[:, 1]] - b[tri[:, 0]], b[tri[:, 2]] - b[tri[:, 0]])
                luas_awal = np.hypot.reduce(silang_awal, axis=1) * 0.5
                luas_pose = np.hypot.reduce(silang_pose, axis=1) * 0.5
                if not np.isfinite(luas_awal).all() or not np.isfinite(luas_pose).all():
                    laporan["issues"].append("luas_face_di_luar_rentang_numerik")
                    laporan["status"] = "review_required"
                    return laporan
                aktif = luas_awal > toleransi_luas
                kolaps = aktif & (luas_pose <= toleransi_luas)
                rasio = luas_pose[aktif] / luas_awal[aktif]
                susut = rasio < rasio_luas_min
                mengembang = rasio > rasio_luas_maks
                laporan["face_count"] = int(len(f))
                laporan["collapsed_faces"] = int(kolaps.sum())
                laporan["extreme_shrink_faces"] = int(susut.sum())
                laporan["extreme_expand_faces"] = int(mengembang.sum())
                if len(rasio):
                    laporan["min_area_ratio"] = float(rasio.min())
                    laporan["max_area_ratio"] = float(rasio.max())
                if kolaps.any():
                    laporan["issues"].append("face_kolaps_setelah_deformasi")
                if susut.any():
                    laporan["issues"].append("luas_face_menyusut_ekstrem")
                if mengembang.any():
                    laporan["issues"].append("luas_face_mengembang_ekstrem")
    laporan["status"] = "review_required" if laporan["issues"] else "valid"
    return laporan


def audit_bobot_skinning(vertices, sendi_idx, sendi_bobot, toleransi_jumlah=1e-3):
    """Validasi data skinning per-vertex sebelum rangka digunakan.

    Hanya menerima array numerik real (integer/float), menolak konversi
    lossy dari complex/object/bool, dan memeriksa bobot sebelum penjumlahan.
    Fungsi ini diagnostik: tidak menormalisasi atau mengubah data masukan.
    """
    v = np.asarray(vertices)
    idx = np.asarray(sendi_idx)
    w_raw = np.asarray(sendi_bobot)
    issues = []

    def numerik_real(arr):
        return (np.issubdtype(arr.dtype, np.integer) or
                np.issubdtype(arr.dtype, np.floating))

    if v.ndim != 2 or v.shape[1:] != (3,) or len(v) == 0:
        issues.append("bentuk_vertex_tidak_valid")
    elif not numerik_real(v):
        issues.append("tipe_vertex_bukan_numerik_real")
    elif not np.isfinite(v).all():
        issues.append("vertex_tidak_finite")

    if idx.ndim != 2 or w_raw.ndim != 2 or idx.shape != w_raw.shape:
        issues.append("bentuk_indeks_dan_bobot_tidak_cocok")
    elif v.ndim == 2 and len(idx) != len(v):
        issues.append("jumlah_bobot_tidak_sama_dengan_vertex")

    if idx.ndim == 2 and not numerik_real(idx):
        issues.append("tipe_indeks_sendi_tidak_valid")
    elif idx.ndim == 2 and numerik_real(idx):
        if not np.isfinite(idx).all():
            issues.append("indeks_sendi_tidak_finite")
        elif not np.issubdtype(idx.dtype, np.integer) and not np.equal(idx, np.floor(idx)).all():
            issues.append("indeks_sendiri_tidak_bulat")

    if w_raw.ndim == 2 and not numerik_real(w_raw):
        issues.append("tipe_bobot_tidak_valid")
    elif w_raw.ndim == 2 and numerik_real(w_raw) and not np.isfinite(w_raw).all():
        issues.append("bobot_tidak_finite")

    tol_valid = (isinstance(toleransi_jumlah, (int, float, np.integer, np.floating))
                 and not isinstance(toleransi_jumlah, (bool, np.bool_))
                 and np.isfinite(toleransi_jumlah) and 0 <= toleransi_jumlah < 1)
    if not tol_valid:
        issues.append("toleransi_tidak_valid")

    # Jangan lanjutkan operasi aritmetika pada input yang tipenya tidak aman.
    if issues:
        return {"status": "review_required", "issues": list(dict.fromkeys(issues)),
                "vertex_count": int(len(v)) if v.ndim else 0}

    # Float64 dipakai konsisten untuk audit. Nilai bobot harus finite dan
    # non-negatif; karena total yang sah mendekati satu, nilai individual
    # di atas 1+toleransi sudah pasti tidak dapat menjadi bobot valid.
    with np.errstate(over="ignore", invalid="ignore"):
        w = w_raw.astype(np.float64, copy=False)
    if not np.isfinite(w).all():
        issues.append("bobot_di_luar_rentang_float64")
        return {"status": "review_required", "issues": issues,
                "vertex_count": int(len(v))}
    if (w < 0).any():
        issues.append("bobot_negatif")

    if idx.size:
        # Perbandingan dilakukan sebelum cast agar integer unsigned besar
        # tidak mengalami wrap-around ketika dikonversi ke int64.
        if (idx < 0).any() or (idx >= len(SENDI)).any():
            issues.append("indeks_sendi_di_luar_rentang")

    if not issues and (w > 1.0 + float(toleransi_jumlah)).any():
        issues.append("jumlah_bobot_tidak_normal")
    if issues:
        return {"status": "review_required", "issues": list(dict.fromkeys(issues)),
                "vertex_count": int(len(v)), "influence_count": int(idx.shape[1])}

    # Bobot kini dibatasi sekitar [0,1], sehingga penjumlahan float64 aman.
    jumlah = np.sum(w, axis=1, dtype=np.float64)
    kosong = jumlah <= 1e-12
    tidak_normal = np.abs(jumlah - 1.0) > float(toleransi_jumlah)
    if kosong.any():
        issues.append("vertex_tanpa_bobot")
    if (tidak_normal & ~kosong).any():
        issues.append("jumlah_bobot_tidak_normal")

    return {"status": "review_required" if issues else "valid",
            "issues": list(dict.fromkeys(issues)), "vertex_count": int(len(v)),
            "influence_count": int(idx.shape[1]),
            "zero_weight_vertices": int(kosong.sum()),
            "weight_sum_min": float(jumlah.min()) if len(jumlah) else None,
            "weight_sum_max": float(jumlah.max()) if len(jumlah) else None}


def audit_kontinuitas_animasi(frames_vertex, faces=None, ambang_langkah=0.35,
                              rasio_lonjakan=4.0, ambang_jitter=0.20,
                              rasio_jitter=5.0):
    """Audit kesinambungan mesh antar-frame animasi tanpa mengubah frame.

    Input (frame, vertex, xyz). Selain lonjakan perpindahan dan face kolaps,
    audit menghitung percepatan diskret antar-frame untuk menandai jitter.
    Ambang adalah heuristik dan perlu disesuaikan dengan FPS/skala animasi.
    """
    try:
        raw = np.asarray(frames_vertex)
    except (TypeError, ValueError, OverflowError):
        return {"status": "review_required", "issues": ["bentuk_frame_tidak_valid"],
                "frame_count": 0, "vertex_count": 0}
    issues = []
    if raw.ndim != 3 or raw.shape[2:] != (3,) or raw.shape[0] < 2 or raw.shape[1] == 0:
        return {"status": "review_required", "issues": ["bentuk_frame_tidak_valid"],
                "frame_count": int(raw.shape[0]) if raw.ndim else 0}
    if not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating)):
        return {"status": "review_required", "issues": ["tipe_vertex_bukan_numerik_real"],
                "frame_count": int(raw.shape[0]), "vertex_count": int(raw.shape[1])}
    if not np.isfinite(raw).all():
        return {"status": "review_required", "issues": ["frame_tidak_finite"],
                "frame_count": int(raw.shape[0]), "vertex_count": int(raw.shape[1])}
    with np.errstate(over="ignore", invalid="ignore"):
        v = raw.astype(np.float64, copy=False)
    if not np.isfinite(v).all():
        return {"status": "review_required", "issues": ["frame_di_luar_rentang_float64"],
                "frame_count": int(raw.shape[0]), "vertex_count": int(raw.shape[1])}
    # Batas ini menjaga selisih antar-frame dan percepatan diskret tetap
    # representable; norma dihitung dengan hypot agar kuadrat komponen tidak overflow.
    batas_geometri = np.sqrt(np.finfo(np.float64).max) / 16.0
    if np.any(np.abs(v) > batas_geometri):
        return {"status": "review_required", "issues": ["skala_frame_di_luar_rentang_numerik"],
                "frame_count": int(v.shape[0]), "vertex_count": int(v.shape[1])}

    def parameter_real(nilai):
        if isinstance(nilai, (bool, np.bool_)):
            return None
        try:
            arr = np.asarray(nilai)
            if arr.ndim != 0 or not (np.issubdtype(arr.dtype, np.integer) or
                                     np.issubdtype(arr.dtype, np.floating)):
                return None
            hasil = float(arr)
        except (TypeError, ValueError, OverflowError):
            return None
        return hasil if np.isfinite(hasil) else None

    parameter = [parameter_real(x) for x in
                 (ambang_langkah, rasio_lonjakan, ambang_jitter, rasio_jitter)]
    if (any(x is None for x in parameter) or parameter[0] <= 0 or
            parameter[1] <= 1 or parameter[2] <= 0 or parameter[3] <= 1):
        return {"status": "review_required", "issues": ["parameter_audit_tidak_valid"],
                "frame_count": int(v.shape[0])}
    ambang_langkah, rasio_lonjakan, ambang_jitter, rasio_jitter = parameter

    with np.errstate(over="ignore", invalid="ignore"):
        rentang_awal = np.ptp(v[0], axis=0)
        diagonal = max(float(np.hypot.reduce(rentang_awal)), 1e-12)
        delta = np.diff(v, axis=0)
        langkah = np.hypot.reduce(delta, axis=2)
    if not np.isfinite(langkah).all() or not np.isfinite(diagonal):
        return {"status": "review_required", "issues": ["metrik_kontinuitas_di_luar_rentang_numerik"],
                "frame_count": int(v.shape[0]), "vertex_count": int(v.shape[1])}
    maks_per_frame = langkah.max(axis=1)
    rata_per_frame = langkah.mean(axis=1)
    langkah_norm = maks_per_frame / diagonal
    median = float(np.median(langkah_norm))
    lonjakan = np.flatnonzero(
        (langkah_norm > ambang_langkah) |
        (langkah_norm > max(median * rasio_lonjakan, 1e-9))
    )
    if len(lonjakan):
        issues.append("lonjakan_perpindahan_antar_frame")

    # Percepatan diskret menangkap perubahan kecepatan mendadak (jitter).
    jitter_idx = np.array([], dtype=int)
    percepatan_norm = np.array([], dtype=float)
    if len(delta) >= 2:
        percepatan_vec = np.diff(delta, axis=0)
        percepatan = np.hypot.reduce(percepatan_vec, axis=2)
        if not np.isfinite(percepatan).all():
            return {"status": "review_required", "issues": ["percepatan_di_luar_rentang_numerik"],
                    "frame_count": int(v.shape[0]), "vertex_count": int(v.shape[1])}
        percepatan_norm = percepatan.max(axis=1) / diagonal
        median_acc = float(np.median(percepatan_norm))
        jitter_idx = np.flatnonzero(
            (percepatan_norm > ambang_jitter) |
            (percepatan_norm > max(median_acc * rasio_jitter, 1e-9))
        )
        if len(jitter_idx):
            issues.append("indikasi_jitter_antar_frame")

    audit_face = []
    if faces is not None:
        try:
            faces_input = np.asarray(faces)
        except (TypeError, ValueError, OverflowError):
            return {"status": "review_required",
                    "issues": ["format_face_tidak_valid"],
                    "frame_count": int(v.shape[0]),
                    "vertex_count": int(v.shape[1])}
        for i in range(len(v) - 1):
            audit = audit_deformasi_mesh(v[i], v[i + 1], faces_input)
            audit_face.append(audit)
        if any(a["status"] != "valid" for a in audit_face):
            issues.append("perubahan_topologi_lokal_antar_frame")

    return {
        "status": "review_required" if issues else "valid",
        "issues": issues,
        "frame_count": int(v.shape[0]),
        "vertex_count": int(v.shape[1]),
        "transition_count": int(v.shape[0] - 1),
        "max_step_ratio": float(langkah_norm.max(initial=0)),
        "mean_step_ratio": float((rata_per_frame / diagonal).mean()),
        "median_step_ratio": median,
        "spike_transitions": [int(i) for i in lonjakan],
        "max_acceleration_ratio": float(percepatan_norm.max(initial=0)),
        "jitter_transitions": [int(i) for i in jitter_idx],
        "face_transition_failures": int(sum(a["status"] != "valid" for a in audit_face)),
        "note": "Audit numerik; bukan penilaian gerakan artistik atau anatomi. Ambang bergantung FPS dan skala."
    }


def audit_volume_animasi(frames_vertex, faces, mesh_tertutup=False,
                         toleransi_volume=1e-10, rasio_volume_min=0.50,
                         rasio_volume_maks=2.0):
    """Audit perubahan volume mesh tertutup antar-frame.

    Volume hanya dihitung jika pemanggil menyatakan mesh tertutup dan
    konsisten orientasinya. Face segitiga/quad didukung. Hasil diagnostik,
    tidak memperbaiki winding, lubang, atau deformasi.
    """
    v = np.asarray(frames_vertex, dtype=float)
    f = np.asarray(faces)
    issues = []
    if not mesh_tertutup:
        return {"status": "not_evaluated", "issues": ["mesh_tidak_dinyatakan_tertutup"],
                "note": "Volume tidak dapat ditafsirkan dengan andal pada mesh terbuka."}
    if v.ndim != 3 or v.shape[2:] != (3,) or v.shape[0] < 2 or v.shape[1] == 0:
        issues.append("bentuk_frame_tidak_valid")
    if f.ndim != 2 or f.shape[1] not in (3, 4) or not np.issubdtype(f.dtype, np.number):
        issues.append("format_face_tidak_valid")
    elif not np.isfinite(f).all() or not np.equal(f, np.floor(f)).all():
        issues.append("indeks_face_bukan_bilangan_bulat")
    if issues:
        return {"status": "review_required", "issues": issues}
    if not np.isfinite(v).all():
        return {"status": "review_required", "issues": ["frame_tidak_finite"]}
    if f.size and (f.min() < 0 or f.max() >= v.shape[1]):
        return {"status": "review_required", "issues": ["indeks_face_tidak_valid"]}
    if (not np.isfinite(toleransi_volume) or toleransi_volume < 0 or
            not np.isfinite(rasio_volume_min) or not np.isfinite(rasio_volume_maks) or
            not 0 < rasio_volume_min < 1 < rasio_volume_maks):
        return {"status": "review_required", "issues": ["parameter_volume_tidak_valid"]}

    tris = [f[:, [0, 1, 2]]]
    if f.shape[1] == 4:
        tris.append(f[:, [0, 2, 3]])
    tri = np.concatenate(tris, axis=0)

    def volume(frame):
        a, b, c = frame[tri[:, 0]], frame[tri[:, 1]], frame[tri[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    vols = np.asarray([volume(frame) for frame in v], dtype=float)
    abs_vols = np.abs(vols)
    awal = abs_vols[0]
    if awal <= toleransi_volume:
        return {"status": "review_required", "issues": ["volume_awal_mendekati_nol"],
                "signed_volumes": vols.tolist()}
    rasio = abs_vols / awal
    collapsed = np.flatnonzero(abs_vols <= toleransi_volume)
    shrink = np.flatnonzero(rasio < rasio_volume_min)
    expand = np.flatnonzero(rasio > rasio_volume_maks)
    if len(collapsed):
        issues.append("volume_mesh_kolaps")
    if len(shrink):
        issues.append("volume_menyusut_ekstrem")
    if len(expand):
        issues.append("volume_mengembang_ekstrem")
    sign_change = np.flatnonzero(np.sign(vols) != np.sign(vols[0]))
    if len(sign_change):
        issues.append("orientasi_volume_berubah")
    return {
        "status": "review_required" if issues else "valid",
        "issues": issues,
        "frame_count": int(len(v)),
        "signed_volumes": vols.tolist(),
        "volume_ratios": rasio.tolist(),
        "min_volume_ratio": float(rasio.min()),
        "max_volume_ratio": float(rasio.max()),
        "collapsed_frames": [int(i) for i in collapsed],
        "shrink_frames": [int(i) for i in shrink],
        "expand_frames": [int(i) for i in expand],
        "orientation_change_frames": [int(i) for i in sign_change],
        "note": "Berlaku hanya untuk mesh tertutup dengan winding konsisten; bukan validasi anatomi."
    }


def audit_kedekatan_bagian_animasi(frames_bagian, ambang_kedekatan=0.01,
                                   jumlah_sampel_maks=5000):
    """Audit jarak permukaan antarbagian pada setiap frame.

    frames_bagian: mapping nama bagian -> array (frame, vertex, 3).
    Menggunakan nearest-neighbour dua arah antar titik permukaan yang tersedia.
    Ini mendeteksi kedekatan/kemungkinan kontak, bukan membuktikan penetrasi
    segitiga atau tabrakan volumetrik.
    """
    from scipy.spatial import cKDTree
    if not isinstance(frames_bagian, dict) or len(frames_bagian) < 2:
        return {"status": "review_required", "issues": ["minimal_dua_bagian_diperlukan"]}
    if not np.isfinite(ambang_kedekatan) or ambang_kedekatan <= 0:
        return {"status": "review_required", "issues": ["ambang_kedekatan_tidak_valid"]}
    if not isinstance(jumlah_sampel_maks, int) or jumlah_sampel_maks < 1:
        return {"status": "review_required", "issues": ["jumlah_sampel_tidak_valid"]}

    nama = sorted(frames_bagian)
    data = {}
    frame_count = None
    for n in nama:
        a = np.asarray(frames_bagian[n], dtype=float)
        if a.ndim != 3 or a.shape[2:] != (3,) or a.shape[0] < 1 or a.shape[1] < 1:
            return {"status": "review_required", "issues": ["bentuk_bagian_tidak_valid"], "part": n}
        if not np.isfinite(a).all():
            return {"status": "review_required", "issues": ["koordinat_bagian_tidak_finite"], "part": n}
        if frame_count is None:
            frame_count = a.shape[0]
        elif a.shape[0] != frame_count:
            return {"status": "review_required", "issues": ["jumlah_frame_antarbagian_tidak_cocok"]}
        data[n] = a

    hasil = []
    for i, a_name in enumerate(nama):
        for b_name in nama[i + 1:]:
            for frame in range(frame_count):
                a, b = data[a_name][frame], data[b_name][frame]
                # Deterministic subsampling bounds cost on dense production meshes.
                if len(a) > jumlah_sampel_maks:
                    a = a[np.linspace(0, len(a)-1, jumlah_sampel_maks, dtype=int)]
                if len(b) > jumlah_sampel_maks:
                    b = b[np.linspace(0, len(b)-1, jumlah_sampel_maks, dtype=int)]
                ta, tb = cKDTree(a), cKDTree(b)
                dab = tb.query(a, k=1)[0]
                dba = ta.query(b, k=1)[0]
                jarak_min = float(min(dab.min(), dba.min()))
                dekat_a = int((dab <= ambang_kedekatan).sum())
                dekat_b = int((dba <= ambang_kedekatan).sum())
                hasil.append({
                    "part_a": a_name, "part_b": b_name, "frame": int(frame),
                    "min_distance": jarak_min,
                    "near_vertices_a": dekat_a, "near_vertices_b": dekat_b,
                    "status": "near_contact" if jarak_min <= ambang_kedekatan else "clearance"
                })
    near = [x for x in hasil if x["status"] == "near_contact"]
    return {
        "status": "review_required" if near else "valid",
        "issues": ["kemungkinan_kontak_antarbagian"] if near else [],
        "frame_count": int(frame_count),
        "part_count": len(nama),
        "pair_frame_count": len(hasil),
        "near_contact_count": len(near),
        "pairs": hasil,
        "note": "Jarak titik permukaan adalah indikator kedekatan; tidak membuktikan penetrasi atau tabrakan volumetrik."
    }




def audit_integritas_mesh_animasi(frames_bagian, mesh_tertutup=False,
                                  toleransi_irisan=1e-9, batas_pasangan=100000):
    """Orkestrasi audit deformasi, kontinuitas, volume, dan irisan antarbagian.

    Setiap bagian memuat vertices (frame, vertex, 3) dan faces (muka, 3|4).
    Fungsi diagnostik; tidak mengubah mesh atau memperbaiki animasi.
    """
    if not isinstance(frames_bagian, dict) or not frames_bagian:
        return {"status":"review_required","issues":["data_bagian_kosong"]}
    # Parameter orkestrasi divalidasi sebelum pekerjaan geometri yang mahal,
    # termasuk pada kasus satu bagian ketika audit irisan tidak dipanggil.
    if not isinstance(mesh_tertutup, (bool, np.bool_)):
        return {"status":"review_required","issues":["flag_mesh_tertutup_tidak_valid"]}
    def skalar_real(nilai):
        if isinstance(nilai, (bool, np.bool_)):
            return None
        try:
            arr=np.asarray(nilai)
            if arr.ndim!=0 or not (np.issubdtype(arr.dtype,np.integer) or
                                   np.issubdtype(arr.dtype,np.floating)):
                return None
            hasil=float(arr)
        except (TypeError,ValueError,OverflowError):
            return None
        return hasil if np.isfinite(hasil) else None
    toleransi_irisan=skalar_real(toleransi_irisan)
    if toleransi_irisan is None or toleransi_irisan<0:
        return {"status":"review_required","issues":["toleransi_irisan_tidak_valid"]}
    if (isinstance(batas_pasangan,(bool,np.bool_)) or
            not isinstance(batas_pasangan,(int,np.integer)) or batas_pasangan<1):
        return {"status":"review_required","issues":["batas_pasangan_tidak_valid"]}
    batas_pasangan=int(batas_pasangan)
    laporan_bagian={}
    frames_kanonis={}
    # Validasi seluruh jumlah frame sebelum audit mahal dijalankan. Tanpa
    # pemeriksaan awal ini, laporan tiap bagian dapat selesai pada panjang
    # animasi berbeda sementara ringkasan hanya melaporkan frame bagian pertama.
    jumlah_frame_acuan=None
    for nama,item in frames_bagian.items():
        if not isinstance(item,dict) or "vertices" not in item or "faces" not in item:
            return {"status":"review_required","issues":["format_mesh_bagian_tidak_valid"],"part":nama}
        raw_v=np.asarray(item["vertices"])
        raw_f=np.asarray(item["faces"])
        # Jangan memakai dtype=float pada batas masuk: cast langsung dapat
        # menerima bool/object atau membuang bagian imajiner dari complex.
        vertex_real=(np.issubdtype(raw_v.dtype,np.integer) or
                     np.issubdtype(raw_v.dtype,np.floating))
        if (raw_v.ndim!=3 or raw_v.shape[2:]!=(3,) or raw_v.shape[0]<1 or
                raw_v.shape[1]<3 or not vertex_real or not np.isfinite(raw_v).all()):
            return {"status":"review_required","issues":["vertex_mesh_bagian_tidak_valid"],"part":nama}
        with np.errstate(over="ignore",invalid="ignore"):
            v=raw_v.astype(np.float64,copy=False)
        batas_geometri=np.sqrt(np.finfo(np.float64).max)/16.0
        if (not np.isfinite(v).all() or np.any(np.abs(v)>batas_geometri)):
            return {"status":"review_required","issues":["vertex_mesh_bagian_di_luar_rentang_numerik"],"part":nama}
        # Selaraskan validasi dengan audit_mesh: hanya indeks real numerik
        # yang tepat bulat diterima; bool/complex/object ditolak sebelum floor.
        face_real=(np.issubdtype(raw_f.dtype,np.integer) or
                   np.issubdtype(raw_f.dtype,np.floating))
        face_valid=(raw_f.ndim==2 and raw_f.shape[1] in (3,4) and len(raw_f)>0
                    and face_real)
        if face_valid:
            face_valid=(np.isfinite(raw_f).all()
                        and np.equal(raw_f,np.floor(raw_f)).all())
        if face_valid:
            face_valid=(raw_f.min()>=0 and raw_f.max()<v.shape[1])
        if not face_valid:
            return {"status":"review_required","issues":["face_mesh_bagian_tidak_valid"],"part":nama}
        f=raw_f.astype(np.int64,copy=False)
        # Simpan representasi kanonis terpisah; jangan mutasi input pemanggil.
        frames_kanonis[nama]={"vertices":v,"faces":f}
        if jumlah_frame_acuan is None:
            jumlah_frame_acuan=int(v.shape[0])
        elif v.shape[0]!=jumlah_frame_acuan:
            return {"status":"review_required",
                    "issues":["jumlah_frame_antarbagian_tidak_cocok"],
                    "part":nama,"expected_frame_count":jumlah_frame_acuan,
                    "actual_frame_count":int(v.shape[0])}
    for nama,item in frames_kanonis.items():
        v=item["vertices"]
        f=item["faces"]
        # Audit endpoint saja dapat melewatkan deformasi sementara di frame
        # tengah (misalnya face kolaps lalu kembali normal pada frame terakhir).
        # Pertahankan ringkasan endpoint untuk kompatibilitas, tetapi audit juga
        # setiap frame terhadap geometri dasar frame pertama.
        deform=audit_deformasi_mesh(v[0],v[-1],f)
        deformasi_per_frame=[]
        for nomor_frame, frame_vertices in enumerate(v):
            hasil_frame=audit_deformasi_mesh(v[0],frame_vertices,f)
            deformasi_per_frame.append({"frame":int(nomor_frame),
                                        "status":hasil_frame["status"],
                                        "issues":hasil_frame.get("issues",[]),
                                        "max_displacement":hasil_frame.get("max_displacement"),
                                        "max_displacement_ratio":hasil_frame.get("max_displacement_ratio"),
                                        "collapsed_faces":hasil_frame.get("collapsed_faces",0),
                                        "extreme_shrink_faces":hasil_frame.get("extreme_shrink_faces",0),
                                        "extreme_expand_faces":hasil_frame.get("extreme_expand_faces",0),
                                        "min_area_ratio":hasil_frame.get("min_area_ratio"),
                                        "max_area_ratio":hasil_frame.get("max_area_ratio")})
        kontinu=audit_kontinuitas_animasi(v,f)
        volume=audit_volume_animasi(v,f,mesh_tertutup=mesh_tertutup)
        import audit_geometri
        topologi=[]
        for nomor_frame, frame_vertices in enumerate(v):
            topo=audit_geometri.audit_mesh(
                frame_vertices, f, min_faces=1, require_views=False
            )
            topologi.append({"frame":int(nomor_frame),"status":topo["status"],
                             "errors":topo["errors"],"warnings":topo["warnings"],
                             "topology":topo["topology"],
                             "closed_by_edge_count":topo["closed_by_edge_count"]})
        laporan_bagian[nama]={"deformasi":deform,
                              "deformasi_per_frame":deformasi_per_frame,
                              "kontinuitas":kontinu,"volume":volume,
                              "topologi_per_frame":topologi}
    irisan=(audit_irisan_mesh_antarbagian(
        frames_kanonis,toleransi=toleransi_irisan,batas_pasangan=batas_pasangan
    ) if len(frames_kanonis)>=2 else {
        "status":"not_evaluated","issues":["minimal_dua_bagian_diperlukan"]})
    masalah=[]
    for nama,lap in laporan_bagian.items():
        for jenis,hasil in lap.items():
            if isinstance(hasil,dict) and hasil.get("status") in ("review_required","gagal","invalid"):
                masalah.append({"part":nama,"audit":jenis,"status":hasil.get("status"),
                                "issues":hasil.get("issues",[])})
            if jenis=="deformasi_per_frame":
                for frame_audit in hasil:
                    if (frame_audit["status"] not in ("valid", "ok", "audit_passed") or
                            frame_audit["issues"] or frame_audit["collapsed_faces"] or
                            frame_audit["extreme_shrink_faces"] or
                            frame_audit["extreme_expand_faces"]):
                        masalah.append({"part":nama,"audit":"deformasi_per_frame",
                                        "frame":frame_audit["frame"],
                                        "status":frame_audit["status"],
                                        "issues":frame_audit["issues"],
                                        "collapsed_faces":frame_audit["collapsed_faces"],
                                        "extreme_shrink_faces":frame_audit["extreme_shrink_faces"],
                                        "extreme_expand_faces":frame_audit["extreme_expand_faces"]})
            if jenis=="topologi_per_frame":
                for topo in hasil:
                    if topo["status"]=="invalid" or topo["warnings"]:
                        masalah.append({"part":nama,"audit":"topologi",
                                        "frame":topo["frame"],"status":topo["status"],
                                        "issues":topo["errors"]+topo["warnings"]})
    if irisan.get("status")=="review_required":
        masalah.append({"audit":"irisan_antarbagian","status":"review_required",
                        "issues":irisan.get("issues",[])})
    if any(x.get("status")=="budget_exceeded" for x in irisan.get("pair_frame_reports",[])):
        masalah.append({"audit":"irisan_antarbagian","status":"budget_exceeded"})
    return {"status":"review_required" if masalah else "audit_passed",
            "part_count":len(laporan_bagian),
            "frame_count":int(jumlah_frame_acuan),
            "parts":laporan_bagian,"inter_part_intersection":irisan,
            "issue_count":len(masalah),"issues":masalah,
            "note":"Audit gabungan bersifat diagnostik; audit volume memerlukan mesh tertutup dengan winding konsisten. Lulus bukan jaminan bebas cacat geometri."}

def _segmen_memotong_segitiga(p0, p1, tri, eps=1e-9):
    """Uji segmen-terhadap-segitiga (Moller-Trumbore), termasuk ujung segmen."""
    arah = p1 - p0
    e1 = tri[1] - tri[0]
    e2 = tri[2] - tri[0]
    h = np.cross(arah, e2)
    det = float(e1 @ h)
    if abs(det) <= eps:
        return False
    inv = 1.0 / det
    d = p0 - tri[0]
    u = inv * float(d @ h)
    if u < -eps or u > 1.0 + eps:
        return False
    q = np.cross(d, e1)
    v = inv * float(arah @ q)
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = inv * float(e2 @ q)
    return -eps <= t <= 1.0 + eps


def _orientasi_2d(a, b, c):
    return float((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))


def _titik_di_segmen_2d(p, a, b, eps):
    return (min(a[0],b[0])-eps <= p[0] <= max(a[0],b[0])+eps and
            min(a[1],b[1])-eps <= p[1] <= max(a[1],b[1])+eps)


def _segmen_memotong_2d(a, b, c, d, eps):
    o1,o2=_orientasi_2d(a,b,c),_orientasi_2d(a,b,d)
    o3,o4=_orientasi_2d(c,d,a),_orientasi_2d(c,d,b)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and ((o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)):
        return True
    return ((abs(o1)<=eps and _titik_di_segmen_2d(c,a,b,eps)) or
            (abs(o2)<=eps and _titik_di_segmen_2d(d,a,b,eps)) or
            (abs(o3)<=eps and _titik_di_segmen_2d(a,c,d,eps)) or
            (abs(o4)<=eps and _titik_di_segmen_2d(b,c,d,eps)))


def _titik_di_dalam_segitiga_2d(p, tri, eps):
    o=[_orientasi_2d(tri[i],tri[(i+1)%3],p) for i in range(3)]
    return all(x>=-eps for x in o) or all(x<=eps for x in o)


def _segitiga_koplanar_memotong(a,b,eps):
    n=np.cross(a[1]-a[0],a[2]-a[0])
    if np.linalg.norm(n)<=eps: return False
    axis=int(np.argmax(np.abs(n)))
    aa=np.delete(a,axis,axis=1); bb=np.delete(b,axis,axis=1)
    for i in range(3):
        for j in range(3):
            if _segmen_memotong_2d(aa[i],aa[(i+1)%3],bb[j],bb[(j+1)%3],eps):
                return True
    return _titik_di_dalam_segitiga_2d(aa[0],bb,eps) or _titik_di_dalam_segitiga_2d(bb[0],aa,eps)


def _segitiga_saling_memotong(a, b, eps=1e-9):
    """Deteksi irisan segitiga non-koplanar dan tumpang tindih koplanar."""
    na=np.cross(a[1]-a[0],a[2]-a[0])
    nb=np.cross(b[1]-b[0],b[2]-b[0])
    la,lb=np.linalg.norm(na),np.linalg.norm(nb)
    if la<=eps or lb<=eps: return False
    paralel=np.linalg.norm(np.cross(na/la,nb/lb))<=eps*10
    sebidang=paralel and abs(float((b[0]-a[0])@(na/la)))<=eps*10
    if sebidang:
        return _segitiga_koplanar_memotong(a,b,eps*10)
    for i in range(3):
        if _segmen_memotong_segitiga(a[i],a[(i+1)%3],b,eps):
            return True
        if _segmen_memotong_segitiga(b[i],b[(i+1)%3],a,eps):
            return True
    return False


def audit_irisan_mesh_antarbagian(frames_bagian, toleransi=1e-9,
                                   batas_pasangan=100000):
    """Deteksi kandidat irisan segitiga antarbagian untuk setiap frame.

    Menggunakan broad-phase AABB dan narrow-phase edge/triangle. Kasus
    koplanar dan kontak tangensial dapat terlewat; hasil bukan sertifikasi
    bebas penetrasi. Batas pasangan mencegah ledakan waktu komputasi.
    """
    if not isinstance(frames_bagian, dict) or len(frames_bagian) < 2:
        return {"status":"review_required","issues":["minimal_dua_bagian_diperlukan"]}
    def skalar_real(nilai):
        if isinstance(nilai, (bool, np.bool_)):
            return None
        try:
            arr = np.asarray(nilai)
            if arr.ndim != 0 or not (np.issubdtype(arr.dtype, np.integer) or
                                     np.issubdtype(arr.dtype, np.floating)):
                return None
            hasil = float(arr)
        except (TypeError, ValueError, OverflowError):
            return None
        return hasil if np.isfinite(hasil) else None
    toleransi = skalar_real(toleransi)
    if toleransi is None or toleransi < 0:
        return {"status":"review_required","issues":["toleransi_tidak_valid"]}
    if (isinstance(batas_pasangan, (bool, np.bool_)) or
            not isinstance(batas_pasangan, (int, np.integer)) or batas_pasangan < 1):
        return {"status":"review_required","issues":["batas_pasangan_tidak_valid"]}
    batas_pasangan = int(batas_pasangan)
    data, nframe = {}, None
    for nama, item in frames_bagian.items():
        if not isinstance(item, dict) or "vertices" not in item or "faces" not in item:
            return {"status":"review_required","issues":["format_mesh_bagian_tidak_valid"],"part":nama}
        v=np.asarray(item["vertices"],dtype=float); f=np.asarray(item["faces"])
        if v.ndim!=3 or v.shape[2:]!=(3,) or v.shape[0]<1 or v.shape[1]<3 or not np.isfinite(v).all():
            return {"status":"review_required","issues":["vertex_mesh_bagian_tidak_valid"],"part":nama}
        if f.ndim!=2 or f.shape[1] not in (3,4) or len(f)==0 or not np.issubdtype(f.dtype,np.integer):
            return {"status":"review_required","issues":["face_mesh_bagian_tidak_valid"],"part":nama}
        if f.min()<0 or f.max()>=v.shape[1]:
            return {"status":"review_required","issues":["indeks_face_di_luar_vertex"],"part":nama}
        if nframe is None: nframe=v.shape[0]
        elif nframe!=v.shape[0]:
            return {"status":"review_required","issues":["jumlah_frame_antarbagian_tidak_cocok"]}
        tri=[]
        for face in f:
            tri.append(face[:3].tolist())
            if len(face)==4: tri.append([int(face[0]),int(face[2]),int(face[3])])
        data[nama]=(v,np.asarray(tri,dtype=np.int64))
    nama=sorted(data); laporan=[]; total=0; limit=False
    for i, na in enumerate(nama):
        for nb in nama[i+1:]:
            va,fa=data[na]; vb,fb=data[nb]
            for fr in range(nframe):
                ta=va[fr][fa]; tb=vb[fr][fb]
                amin=ta.min(axis=1); amax=ta.max(axis=1)
                bmin=tb.min(axis=1); bmax=tb.max(axis=1)
                kandidat=np.argwhere(np.all(amax[:,None,:]>=bmin[None,:,:]-toleransi,axis=2) &
                                     np.all(bmax[None,:,:]>=amin[:,None,:]-toleransi,axis=2))
                if total+len(kandidat)>batas_pasangan:
                    limit=True
                    laporan.append({"part_a":na,"part_b":nb,"frame":int(fr),
                                    "status":"budget_exceeded","candidate_pairs":int(len(kandidat))})
                    break
                total+=len(kandidat); potong=[]
                for ia,ib in kandidat:
                    if _segitiga_saling_memotong(ta[ia],tb[ib],max(toleransi,1e-10)):
                        potong.append([int(ia),int(ib)])
                laporan.append({"part_a":na,"part_b":nb,"frame":int(fr),
                                "candidate_pairs":int(len(kandidat)),
                                "intersection_count":len(potong),
                                "intersections":potong[:100],
                                "status":"intersection_candidate" if potong else "no_intersection_detected"})
            if limit: break
        if limit: break
    hits=[x for x in laporan if x["status"]=="intersection_candidate"]
    issues=[]
    if hits: issues.append("irisan_seg itiga_antarbagian".replace(" ",""))
    if limit: issues.append("batas_pasangan_terlampaui")
    return {"status":"review_required" if issues else "no_intersection_detected",
            "issues":issues,"frame_count":int(nframe),"part_count":len(nama),
            "candidate_pair_tests":int(total),"pair_frame_reports":laporan,
            "note":"Deteksi edge-segitiga untuk irisan non-koplanar; kontak koplanar/tangensial dapat terlewat dan hasil negatif bukan bukti bebas penetrasi."}

def audit_kedekatan_permukaan_mesh_animasi(frames_bagian, ambang_kedekatan=0.01,
                                            jumlah_sampel_maks=2000):
    """Audit jarak vertex ke permukaan segitiga bagian lain sepanjang animasi.

    Input per bagian: {"vertices": (F,V,3), "faces": (T,3|4)}.
    Mengukur jarak titik-ke-segitiga secara geometris (bukan hanya vertex-ke-
    vertex). Ini tetap audit kedekatan, bukan uji irisan segitiga lengkap.
    """
    import trimesh
    if not isinstance(frames_bagian, dict) or len(frames_bagian) < 2:
        return {"status": "review_required", "issues": ["minimal_dua_bagian_diperlukan"]}
    if not np.isfinite(ambang_kedekatan) or ambang_kedekatan <= 0:
        return {"status": "review_required", "issues": ["ambang_kedekatan_tidak_valid"]}
    if not isinstance(jumlah_sampel_maks, int) or jumlah_sampel_maks < 1:
        return {"status": "review_required", "issues": ["jumlah_sampel_tidak_valid"]}
    bagian, nframe = {}, None
    for nama, item in frames_bagian.items():
        if not isinstance(item, dict) or "vertices" not in item or "faces" not in item:
            return {"status": "review_required", "issues": ["format_mesh_bagian_tidak_valid"], "part": nama}
        v = np.asarray(item["vertices"], dtype=float)
        f = np.asarray(item["faces"])
        if v.ndim != 3 or v.shape[2:] != (3,) or v.shape[0] < 1 or v.shape[1] < 3 or not np.isfinite(v).all():
            return {"status": "review_required", "issues": ["vertex_mesh_bagian_tidak_valid"], "part": nama}
        if f.ndim != 2 or f.shape[1] not in (3,4) or len(f) == 0 or not np.issubdtype(f.dtype, np.integer):
            return {"status": "review_required", "issues": ["face_mesh_bagian_tidak_valid"], "part": nama}
        if f.min() < 0 or f.max() >= v.shape[1]:
            return {"status": "review_required", "issues": ["indeks_face_di_luar_vertex"], "part": nama}
        if nframe is None: nframe = v.shape[0]
        elif nframe != v.shape[0]:
            return {"status": "review_required", "issues": ["jumlah_frame_antarbagian_tidak_cocok"]}
        tri = []
        for face in f:
            tri.append(face[:3].tolist())
            if len(face) == 4: tri.append([int(face[0]), int(face[2]), int(face[3])])
        bagian[nama] = (v, np.asarray(tri, dtype=np.int64))
    hasil=[]
    names=sorted(bagian)
    for i, na in enumerate(names):
        for nb in names[i+1:]:
            va, fa = bagian[na]; vb, fb = bagian[nb]
            for fr in range(nframe):
                a=va[fr]; b=vb[fr]
                if len(a)>jumlah_sampel_maks: a=a[np.linspace(0,len(a)-1,jumlah_sampel_maks,dtype=int)]
                if len(b)>jumlah_sampel_maks: b=b[np.linspace(0,len(b)-1,jumlah_sampel_maks,dtype=int)]
                ma=trimesh.Trimesh(vertices=va[fr], faces=fa, process=False)
                mb=trimesh.Trimesh(vertices=vb[fr], faces=fb, process=False)
                da=trimesh.proximity.closest_point_naive(mb, a)[1]
                db=trimesh.proximity.closest_point_naive(ma, b)[1]
                dmin=float(min(np.min(da),np.min(db)))
                hasil.append({"part_a":na,"part_b":nb,"frame":int(fr),
                              "min_vertex_surface_distance":dmin,
                              "near_vertices_a":int(np.sum(da<=ambang_kedekatan)),
                              "near_vertices_b":int(np.sum(db<=ambang_kedekatan)),
                              "status":"near_contact" if dmin<=ambang_kedekatan else "clearance"})
    near=[x for x in hasil if x["status"]=="near_contact"]
    return {"status":"review_required" if near else "valid",
            "issues":["kemungkinan_kontak_antarbagian"] if near else [],
            "frame_count":int(nframe),"part_count":len(names),
            "pair_frame_count":len(hasil),"near_contact_count":len(near),
            "pairs":hasil,
            "note":"Jarak vertex-ke-permukaan segitiga lebih representatif daripada vertex-ke-vertex, tetapi bukan uji irisan segitiga lengkap atau penetrasi volumetrik."}


class Rangka:
    def __init__(self, P, v, sendi_idx, sendi_bobot):
        # Validasi posisi sendi di batas konstruksi: kesalahan struktur/nilai
        # harus gagal sebelum dipakai dalam pengukuran panjang tulang atau LBS.
        if not isinstance(P, Mapping):
            raise ValueError("Posisi sendi harus berupa mapping nama-ke-koordinat")
        posisi_kerja = {}
        for nama in SENDI:
            if nama not in P:
                raise ValueError(f"Posisi sendi tidak lengkap: {nama}")
            nilai = np.asarray(P[nama])
            numerik_real = (np.issubdtype(nilai.dtype, np.integer) or
                            np.issubdtype(nilai.dtype, np.floating))
            if nilai.shape != (3,) or not numerik_real:
                raise ValueError(f"Koordinat sendi {nama} harus vektor numerik real 3D")
            with np.errstate(over="ignore", invalid="ignore"):
                koordinat = nilai.astype(np.float64, copy=False)
            if not np.isfinite(koordinat).all():
                raise ValueError(f"Koordinat sendi {nama} tidak finite atau di luar rentang float64")
            # Batas konservatif mencegah overflow saat selisih koordinat,
            # norma Euclidean, dan panjang tulang dihitung di bawah.
            batas_geometri = np.sqrt(np.finfo(np.float64).max) / 16.0
            if np.any(np.abs(koordinat) > batas_geometri):
                raise ValueError(f"Koordinat sendi {nama} terlalu besar untuk operasi geometri yang aman")
            posisi_kerja[nama] = koordinat.copy()
        # titik bukan sendi (ubun-ubun, ujung jari/kaki, mata, dll) tetap dipakai oleh klip gerakan
        for nama, nilai in P.items():
            posisi_kerja.setdefault(nama, nilai)

        audit = audit_bobot_skinning(v, sendi_idx, sendi_bobot)
        if audit["status"] != "valid":
            raise ValueError("Data skinning tidak valid: " + ", ".join(audit["issues"]))
        self.audit_skinning = audit
        self.P = posisi_kerja                         # posisi istirahat tiap titik
        # Audit menerima indeks float yang nilainya bulat demi kompatibilitas,
        # tetapi NumPy tidak menerima float sebagai indeks array. Kanonisasi
        # dilakukan sekali di batas konstruktor agar seluruh jalur rig konsisten.
        with np.errstate(over="ignore", invalid="ignore"):
            v_kerja = np.asarray(v, dtype=np.float64)
            ji_kerja = np.asarray(sendi_idx, dtype=np.int64)
            jw_kerja = np.asarray(sendi_bobot, dtype=np.float64)
        if not np.isfinite(v_kerja).all() or not np.isfinite(jw_kerja).all():
            raise ValueError("Data skinning tidak dapat direpresentasikan dengan aman dalam float64")
        # H, ptp, dan jarak memakai pengurangan serta norma Euclidean.
        # Nilai finite yang mendekati batas float64 tetap dapat overflow
        # ketika operasi turunan tersebut dilakukan.
        batas_geometri = np.sqrt(np.finfo(np.float64).max) / 16.0
        if np.any(np.abs(v_kerja) > batas_geometri):
            raise ValueError("Vertex terlalu besar untuk operasi geometri yang aman")
        lompat = max(1, len(v_kerja) // 3000)
        self.v = v_kerja[::lompat]
        self.ji = ji_kerja[::lompat]
        self.jw = jw_kerja[::lompat]
        self.H = float(v_kerja[:, 1].max() - v_kerja[:, 1].min())
        self.v_penuh, self.ji_penuh, self.jw_penuh = v_kerja, ji_kerja, jw_kerja
        L = lambda a, b: float(np.linalg.norm(self.P[b] - self.P[a]))
        self.L1 = (L("pahaA", "lututA") + L("pahaB", "lututB")) / 2
        self.L2 = (L("lututA", "kakiA") + L("lututB", "kakiB")) / 2
        self.U = (L("bahuA", "sikuA") + L("bahuB", "sikuB")) / 2
        self.F = (L("sikuA", "tanganA") + L("sikuB", "tanganB")) / 2
        # tinggi mata kaki di atas telapak, dihitung per kaki (foto bisa miring)
        kuat = ji_kerja[np.arange(len(v_kerja)), jw_kerja.argmax(1)]
        self.ah_kaki = {}
        for s in "AB":
            telapak = v_kerja[kuat == SENDI.index("kaki" + s), 1]
            dasar = telapak.min() if len(telapak) else v_kerja[:, 1].min()
            self.ah_kaki[s] = float(max(P["kaki" + s][1] - dasar, 0.01 * self.H))
        self.ah = (self.ah_kaki["A"] + self.ah_kaki["B"]) / 2
        # tinggi pinggul saat berdiri tegak
        self.berdiri = self.ah + float(P["pinggul"][1] - P["pahaA"][1]) + 0.94 * (self.L1 + self.L2)

    # ------------------------------------------------------------ penyelesaian
    def selesaikan(self, spek):
        """spek -> (rotasi global, posisi sendi) dalam ruang dunia."""
        P = self.P
        arah = spek.get("arah", {})
        ik = spek.get("ik", {})
        diam = spek.get("diam", ())
        R, pos = {}, {}
        pos["pinggul"] = np.asarray(spek.get("pinggul", P["pinggul"]), float)

        def istirahat(j):
            return P[UJUNG[j]] - P[j]

        def atur(j):
            dasar = R[INDUK[j]] if j in INDUK else np.eye(3)
            if j in diam:
                R[j] = np.eye(3)
            elif j in arah:
                R[j] = _busur(dasar @ istirahat(j), arah[j]) @ dasar
            else:
                R[j] = dasar
            if j in INDUK:
                p = INDUK[j]
                pos[j] = pos[p] + R[p] @ (P[j] - P[p])

        for j in ("pinggul", "perut", "dada", "leher", "kepala"):
            atur(j)

        for s in "AB":
            for nama, a, b, c, induk in (("lengan", "bahu", "siku", "tangan", "dada"),
                                         ("tungkai", "paha", "lutut", "kaki", "pinggul")):
                a, b, c = a + s, b + s, c + s
                pos[a] = pos[induk] + R[induk] @ (P[a] - P[induk])
                if nama + s in ik:
                    target, kutub = ik[nama + s]
                    l1 = np.linalg.norm(P[b] - P[a])
                    l2 = np.linalg.norm(P[c] - P[b])
                    d = np.asarray(target, float) - pos[a]
                    jauh = np.clip(np.linalg.norm(d), abs(l1 - l2) * 1.05 + 1e-4, (l1 + l2) * 0.998)
                    u = _n(d)
                    k = _n(np.asarray(kutub, float) - u * (np.asarray(kutub, float) @ u))
                    cos = np.clip((l1 ** 2 + jauh ** 2 - l2 ** 2) / (2 * l1 * jauh), -1, 1)
                    tengah = pos[a] + l1 * (cos * u + np.sqrt(1 - cos ** 2) * k)
                    arah = dict(arah, **{a: tengah - pos[a], b: pos[a] + jauh * u - tengah})
                atur(a)
                atur(b)
                atur(c)

        # putar seluruh badan (tidur, terbang, salto, berdiri dengan tangan)
        akar = spek.get("putar", np.eye(3))
        pusat = pos["pinggul"].copy()
        G = {j: akar @ R[j] for j in R}
        pos = {j: akar @ (p - pusat) + pusat for j, p in pos.items()}
        return G, pos

    def kulit(self, G, pos, penuh=False):
        """Posisi verteks setelah pose (linear blend skinning).

        Akumulasi selalu dilakukan dalam float64. Vertex integer tetap dapat
        diterima oleh audit skinning, tetapi tidak boleh membuat hasil LBS
        dibulatkan/truncate ketika transformasi menghasilkan koordinat pecahan.
        """
        v_raw, ji_raw, jw_raw = ((self.v_penuh, self.ji_penuh, self.jw_penuh) if penuh
                                 else (self.v, self.ji, self.jw))
        # Konversi eksplisit setelah data melewati audit pada konstruksi Rangka.
        v = np.asarray(v_raw, dtype=np.float64)
        ji = np.asarray(ji_raw, dtype=np.int64)
        jw = np.asarray(jw_raw, dtype=np.float64)
        hasil = np.zeros(v.shape, dtype=np.float64)
        for k, j in enumerate(SENDI):
            w = (jw * (ji == k)).sum(1, dtype=np.float64)
            pakai = w > 0
            if pakai.any():
                hasil[pakai] += w[pakai, None] * ((v[pakai] - self.P[j]) @ G[j].T + pos[j])
        return hasil


# ---------------------------------------------------------------- daftar pose
def _daftar(r):
    P, H, L = r.P, r.H, r.L1 + r.L2
    U, F, ah = r.U, r.F, r.ah
    px, pz = P["pinggul"][0], P["pinggul"][2]
    pl = lambda y, dx=0.0, dz=0.0: np.array([px + dx, y, pz + dz])
    bahu = lambda s: P["bahu" + s]
    sisi = (("A", -1), ("B", 1))

    def kaki(spek, z=(0, 0), y=(0, 0), lebar=1.0, kutub_x=0.15):
        ik = spek.setdefault("ik", {})
        for (s, t), dz, dy in zip(sisi, z, y):
            x = px + (P["kaki" + s][0] - px) * lebar
            ik["tungkai" + s] = ((x, r.ah_kaki[s] + dy, pz + dz), (t * kutub_x, 0.1, 1))
        spek.setdefault("diam", ("kakiA", "kakiB"))
        return spek

    def santai(spek, kecuali=""):
        a = spek.setdefault("arah", {})
        for s, t in sisi:
            if s not in kecuali:
                a["bahu" + s] = (t * 0.32, -1, 0.02)
                a["siku" + s] = (t * 0.18, -1, 0.18)
        return spek

    def napas(t, spek):
        a = spek.setdefault("arah", {})
        a.setdefault("perut", (0, 1, 0.015 * np.sin(2 * PI * t)))
        return spek

    def rentang(t):
        a = {}
        for s, k in sisi:
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k, 0, 0)
        return napas(t, kaki({"pinggul": pl(r.berdiri), "arah": a}))

    tinggi_duduk = ah + r.L2 * 0.93

    def duduk(t):
        y = tinggi_duduk + 0.055 * H
        spek = {"pinggul": pl(y), "arah": {"dada": (0, 1, 0.03), "leher": (0, 1, 0.12)},
                "ik": {}, "diam": ("kakiA", "kakiB")}
        for s, k in sisi:
            x = px + (P["paha" + s][0] - px) * 1.6
            spek["ik"]["tungkai" + s] = ((x, r.ah_kaki[s], pz + r.L1 * 0.95), (k * 0.2, 0.6, 1))
            spek["ik"]["lengan" + s] = ((x + k * 0.02 * H, y + 0.04 * H, pz + r.L1 * 0.6),
                                        (k, -0.2, -0.7))
        return napas(t, spek)

    def jongkok(t):
        y = ah + r.L2 * 0.5 + 0.04 * H
        spek = {"pinggul": pl(y, dz=-r.L1 * 0.35),
                "arah": {"perut": (0, 0.72, 0.7), "dada": (0, 0.78, 0.62),
                         "leher": (0, 0.95, 0.3), "kepala": (0, 1, 0.05)}}
        kaki(spek, lebar=1.1, kutub_x=0.5)
        for s, k in sisi:
            spek["ik"]["lengan" + s] = ((px + k * 0.1 * H, y * 0.75, pz + 0.22 * H), (k, 0, -0.5))
        return napas(t, spek)

    def jalan(t, lari=False):
        f = 2 * PI * t
        maju = (0.55 if lari else 0.3) * L
        angkat = (0.3 if lari else 0.1) * L
        z = (maju * np.sin(f), maju * np.sin(f + PI))
        y = (angkat * max(0, np.cos(f)), angkat * max(0, np.cos(f + PI)))
        naik = (0.05 * H * abs(np.cos(f)) - 0.05 * H) if lari else (0.012 * H * np.cos(2 * f) - 0.03 * H)
        condong = 0.42 if lari else 0.08
        spek = {"pinggul": pl(r.berdiri + naik),
                "arah": {"perut": (0, 1, condong), "dada": (0, 1, condong * 1.1),
                         "leher": (0, 1, condong * 0.3), "kepala": (0, 1, 0)}}
        kaki(spek, z, y, lebar=0.75)
        del spek["diam"]
        for (s, k), geser in zip(sisi, (PI, 0)):     # lengan berlawanan dengan kaki
            ayun = np.sin(f + geser)
            a = spek["arah"]
            if lari:
                a["bahu" + s] = (k * 0.25, -0.6, 0.85 * ayun)
                a["siku" + s] = (k * 0.02, 0.15 + 0.5 * max(ayun, 0), 0.9)
            else:
                a["bahu" + s] = (k * 0.2, -1, 0.45 * ayun)
                a["siku" + s] = (k * 0.1, -1, 0.45 * ayun + 0.35)
        return spek

    def tidur(t):
        spek = {"pinggul": pl(r.berdiri), "putar": rx(-PI / 2),
                "arah": {"perut": (0, 1, 0), "dada": (0, 1, 0.012 * np.sin(2 * PI * t)),
                         "leher": (0, 1, 0.1), "kepala": (0.12, 1, 0.15)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s], a["siku" + s] = (k * 0.25, -1, 0), (k * 0.08, -1, 0.05)
            a["paha" + s], a["lutut" + s] = (k * 0.09, -1, 0), (k * 0.05, -1, 0)
            a["kaki" + s] = (k * 0.2, -0.4, 1)
        return spek

    def tembak_kaki(spek):
        return kaki(spek, z=(-0.16 * L, 0.16 * L), lebar=1.05)

    def pistol(t):
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.04 * H),
                            "arah": {"perut": (0, 1, 0.08), "dada": (0, 1, 0.1)}})
        sasaran = np.array([px - 0.02 * H, bahu("A")[1] - 0.05 * H,
                            pz + (U + F) * 0.9 + 0.003 * H * np.sin(2 * PI * t)])
        spek["ik"]["lenganA"] = (sasaran, (-1, -0.8, 0))
        spek["ik"]["lenganB"] = (sasaran + [0.035 * H, -0.02 * H, -0.015 * H], (1, -0.8, 0))
        return spek

    def bidik(t):
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.05 * H),
                            "arah": {"perut": (0, 1, 0.1), "dada": (0, 1, 0.12),
                                     "leher": (-0.2, 1, 0.3), "kepala": (-0.3, 1, 0.22)}})
        a = bahu("A") + [0.05 * H, -0.1 * H, 0.13 * H + 0.002 * H * np.sin(2 * PI * t)]
        spek["ik"]["lenganA"] = (a, (-1, -0.7, -0.4))
        spek["ik"]["lenganB"] = (a + [0.015 * H, 0.0, 0.2 * H], (0.4, -1, 0))
        return spek

    def godam(t):
        # 0..0.45 angkat, 0.45..0.65 hantam, sisanya tahan lalu kembali
        k = _halus(t / 0.45) if t < 0.45 else 1 - _halus((t - 0.45) / 0.18) if t < 0.8 \
            else 0.0
        if t >= 0.8:
            k = _halus((t - 0.8) / 0.2) * 0.15
        campur = lambda a, b: _n(a) * (1 - k) + _n(b) * k
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.06 * H * (1 - k)),
                            "arah": {"perut": campur((0, 0.9, 0.45), (0, 1, -0.12)),
                                     "dada": campur((0, 0.85, 0.5), (0, 1, -0.15)),
                                     "leher": (0, 1, 0.1)}})
        a = spek["arah"]
        a["bahuA"] = campur((-0.3, -0.35, 1), (-0.55, 0.85, -0.2))
        a["sikuA"] = campur((-0.05, -0.6, 0.8), (-0.05, 0.55, -0.85))
        a["tanganA"] = a["sikuA"]
        a["bahuB"], a["sikuB"] = (0.6, -0.8, 0.15), (0.2, -0.5, 0.8)
        return spek

    def terbang(t):
        spek = {"pinggul": pl(0.75 * H + 0.035 * H * np.sin(2 * PI * t)), "putar": rx(PI * 0.43),
                "arah": {"perut": (0, 1, -0.05), "dada": (0, 1, -0.12),
                         "leher": (0, 0.7, -0.7), "kepala": (0, 0.5, -0.87)}}
        kibas = 0.08 * np.sin(2 * PI * t)
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k * 0.14, 1, 0.05)
            a["paha" + s] = (k * 0.07, -1, k * kibas)
            a["lutut" + s] = (k * 0.04, -1, k * kibas - 0.08)
            a["kaki" + s] = (0, -1, -0.1)
        return spek

    def joget(t):
        f = 2 * PI * t
        g = np.sin(f)
        spek = {"pinggul": pl(r.berdiri - 0.05 * H + 0.025 * H * np.cos(2 * f), dx=0.06 * H * g),
                "arah": {"perut": (-0.18 * g, 1, 0.05), "dada": (0.2 * g, 1, 0.03),
                         "leher": (0.05 * g, 1, 0.1), "kepala": (-0.3 * g, 1, 0)}}
        kaki(spek, lebar=1.15, kutub_x=0.45)
        for s, k in sisi:
            a, h = spek["arah"], np.sin(f + (0 if k < 0 else PI))
            a["bahu" + s] = (k, 0.1 + 0.55 * h, 0.25)
            a["siku" + s] = (k * 0.15 - k * 0.5 * max(-h, 0), 0.8 + 0.3 * h, 0.35 * np.cos(f) + 0.3)
        return spek

    def salto(t):
        udara = np.clip((t - 0.2) / 0.6, 0, 1)
        jongkok_k = np.sin(PI * np.clip(t / 0.2, 0, 1)) if t < 0.2 else \
            np.sin(PI * np.clip((t - 0.8) / 0.2, 0, 1)) if t > 0.8 else 0.0
        lipat = np.sin(PI * udara) ** 0.6 if 0 < udara < 1 else 0.0
        y = r.berdiri - 0.17 * H * jongkok_k + 0.75 * H * 4 * udara * (1 - udara)
        spek = {"pinggul": pl(y), "putar": rx(2 * PI * _halus(udara)),
                "arah": {"perut": (0, 1, 0.7 * lipat + 0.3 * jongkok_k),
                         "dada": (0, 1, 0.9 * lipat + 0.35 * jongkok_k)}}
        if lipat < 0.05:
            kaki(spek, lebar=0.9)
            santai(spek)
        else:
            for s, k in sisi:
                a = spek["arah"]
                a["paha" + s] = (k * 0.15, -1 + 1.35 * lipat, lipat)
                a["lutut" + s] = (k * 0.05, -1, -0.45 * lipat)
                a["bahu" + s] = (k * 0.3, -1 + 0.8 * lipat, lipat)
                a["siku" + s] = (-k * 0.2 * lipat, -1 + 0.4 * lipat, 0.5 * lipat + 0.2)
        return spek

    def loncat(t):
        # ancang-ancang -> melompat lurus ke atas -> mendarat -> berdiri lagi
        u = np.clip((t - 0.25) / 0.5, 0, 1)
        di_udara = 0 < u < 1
        tekuk = np.sin(PI / 2 * np.clip(t / 0.25, 0, 1)) if t < 0.25 else \
            np.sin(PI * np.clip((t - 0.75) / 0.25, 0, 1)) * 0.8 if t > 0.75 else 0.0
        y = r.berdiri - 0.22 * H * tekuk + 0.55 * H * 4 * u * (1 - u)
        spek = {"pinggul": pl(y, dz=-0.08 * H * tekuk),
                "arah": {"perut": (0, 1, 0.55 * tekuk), "dada": (0, 1, 0.65 * tekuk),
                         "leher": (0, 1, 0.1), "kepala": (0, 1, -0.1 * tekuk)}}
        a = spek["arah"]
        if di_udara:
            naik = np.sin(PI * u)
            for s, k in sisi:
                a["paha" + s] = (k * 0.14, -1, 0.55 * naik)
                a["lutut" + s] = (k * 0.06, -1, -0.7 * naik)
                a["bahu" + s] = (k * (0.3 + 0.25 * u), -0.2 + 1.2 * naik, 0.2)
                a["siku" + s] = (k * 0.2, -0.3 + 1.3 * naik, 0.25)
        else:
            kaki(spek, lebar=0.95, kutub_x=0.3)
            for s, k in sisi:           # lengan diayun ke belakang saat ancang-ancang
                a["bahu" + s] = (k * 0.3, -1, -1.1 * tekuk)
                a["siku" + s] = (k * 0.18, -1, 0.15 - 0.9 * tekuk)
        return spek

    def tangan(t):
        g = 0.06 * np.sin(2 * PI * t)
        spek = {"pinggul": pl(H * 0.6), "putar": Rotation.from_euler("z", PI).as_matrix(),
                "arah": {"leher": (0, 1, -0.3), "kepala": (0, 0.8, -0.6)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = (k * 0.13, 1, 0)
            a["tangan" + s] = (k * 0.2, 1, 0.25)
            a["paha" + s] = (k * 0.14, -1, g * k)
            a["lutut" + s] = (k * 0.06, -1, g * k - 0.1)
        return spek

    def lambai(t):
        g = np.sin(4 * PI * t)
        spek = santai(kaki({"pinggul": pl(r.berdiri)}), kecuali="B")
        spek["arah"].update(bahuB=(1, 0.15, 0.15), sikuB=(0.1 + 0.45 * g, 1, 0.2),
                            tanganB=(0.1 + 0.6 * g, 1, 0.2), kepala=(0.12, 1, 0))
        return spek

    def tendang(t):
        k = np.sin(PI * np.clip(t / 0.7, 0, 1)) ** 2
        spek = {"pinggul": pl(r.berdiri - 0.03 * H, dx=-0.04 * H * k),
                "arah": {"perut": (-0.12 * k, 1, -0.3 * k), "dada": (-0.15 * k, 1, -0.3 * k)}}
        kaki(spek, z=(-0.05 * L, 0.05 * L))
        for s, m in sisi:
            a = spek["arah"]
            a["bahu" + s], a["siku" + s] = (m * 0.55, -0.7, 0.3), (-m * 0.3, 0.6, 0.7)
        del spek["ik"]["tungkaiB"]
        spek["diam"] = ("kakiA",)
        spek["arah"]["pahaB"] = (0.12, -1 + 1.2 * k, 0.05 + 1.0 * k)
        spek["arah"]["lututB"] = (0.05, -1 + 1.15 * k, -0.6 * np.sin(PI * k) + 1.0 * k)
        return spek

    def diam(t):
        return napas(t, santai(kaki({"pinggul": pl(r.berdiri + 0.004 * H * np.sin(2 * PI * t))})))

    def interaksi(t):
        k = np.sin(PI * t) ** 2
        spek = santai(kaki({"pinggul": pl(r.berdiri - 0.02 * H * k),
                            "arah": {"dada": (0, 1, 0.16 * k), "kepala": (0.1 * k, 1, 0.1 * k)}}), kecuali="A")
        spek["arah"].update(bahuA=(-0.25, -1 + 0.6 * k, 0.9 * k), sikuA=(-0.05, -1 + 1.15 * k, 0.2 + k),
                            tanganA=(0, -1 + 1.1 * k, 0.2 + k))
        return spek

    def gestur(t):
        g = np.sin(4 * PI * t)
        spek = santai(kaki({"pinggul": pl(r.berdiri)}), kecuali="AB")
        for s, k in sisi:
            spek["arah"]["bahu" + s] = (k * 0.45, -0.8, 0.35)
            spek["arah"]["siku" + s] = (k * (0.45 + 0.3 * g), 0.15 + 0.25 * g * k, 1)
        spek["arah"]["kepala"] = (0.18 * np.sin(2 * PI * t), 1, 0)
        return spek

    def serang(t):
        k = _halus(t / 0.35) - _halus((t - 0.45) / 0.15)        # ancang
        h = np.sin(PI * np.clip((t - 0.45) / 0.4, 0, 1))        # hantam
        spek = tembak_kaki({"pinggul": pl(r.berdiri - 0.07 * H, dz=0.1 * H * h),
                            "arah": {"perut": (0, 1, 0.15 + 0.3 * h), "dada": (0.12 * k, 1, 0.15 + 0.35 * h)}})
        a = spek["arah"]
        a["bahuA"] = _n((-0.6, -0.4, -0.7)) * k + _n((-0.15, 0.05, 1)) * h + _n((-0.4, -0.8, 0.3)) * (1 - k - h)
        a["sikuA"] = _n((-0.3, 0.7, 0.3)) * k + _n((0.05, 0, 1)) * h + _n((-0.1, -0.3, 1)) * (1 - k - h)
        a["tanganA"] = a["sikuA"]
        a["bahuB"], a["sikuB"] = (0.5, -0.7, 0.5), (-0.1, 0.55, 0.8)
        return spek

    def sihir(t):
        k = _halus(t / 0.4) - _halus((t - 0.8) / 0.2)
        g = np.sin(10 * PI * t) * 0.04
        spek = santai(kaki({"pinggul": pl(r.berdiri - 0.03 * H * k), "arah": {"dada": (0, 1, -0.08 * k),
                                                                             "kepala": (0, 1, -0.2 * k)}},
                           lebar=1.15), kecuali="AB")
        for s, m in sisi:
            a = spek["arah"]
            a["bahu" + s] = (m * (0.32 + 0.5 * k), -1 + 1.45 * k, 0.55 * k + g)
            a["siku" + s] = (m * (0.18 + 0.05 * k), -1 + 1.85 * k, 0.18 + 0.45 * k)
        return spek

    def hentak(t):
        k = np.sin(PI * np.clip(t / 0.6, 0, 1))
        h = np.sin(PI * np.clip((t - 0.55) / 0.2, 0, 1))
        spek = {"pinggul": pl(r.berdiri - 0.04 * H - 0.05 * H * h, dx=0.05 * H * k),
                "arah": {"perut": (0.1 * k, 1, 0.1 * h), "dada": (0.1 * k, 1, 0.2 * h)}}
        kaki(spek, lebar=1.25, y=(0.28 * L * k, 0), z=(0.1 * L * k, 0), kutub_x=0.5)
        for s, m in sisi:
            spek["arah"]["bahu" + s] = (m * (0.6 + 0.3 * k), -0.7 + 0.5 * k, 0.15)
            spek["arah"]["siku" + s] = (m * 0.2, -0.4 + 0.8 * k, 0.5)
        return spek

    def berputar(t):
        spek = jalan(3 * t % 1.0)
        spek["putar"] = Rotation.from_euler("y", 2 * PI * _halus(t)).as_matrix()
        return spek

    def panjat(t):
        f = 2 * PI * t
        spek = {"pinggul": pl(r.berdiri + 0.18 * H + 0.03 * H * np.sin(2 * f)),
                "arah": {"perut": (0, 1, 0.12), "kepala": (0, 1, -0.3)}}
        for s, k in sisi:
            h = np.sin(f + (0 if k < 0 else PI))
            a = spek["arah"]
            a["bahu" + s] = (k * 0.4, 0.45 + 0.55 * h, 0.45)
            a["siku" + s] = (-k * 0.1, 0.85 + 0.15 * h, 0.35)
            a["paha" + s] = (k * 0.55, -0.5 + 0.5 * -h, 0.6)
            a["lutut" + s] = (k * 0.05, -1, -0.15)
        return spek

    def ayun(t):
        s_ = np.sin(2 * PI * t)
        putar = Rotation.from_euler("z", 0.5 * s_).as_matrix()
        spek = {"pinggul": pl(0.72 * H, dx=0.22 * H * s_), "putar": putar,
                "arah": {"kepala": (0, 1, 0.1)}}
        for s, k in sisi:
            a = spek["arah"]
            a["bahu" + s] = a["siku" + s] = a["tangan" + s] = (k * 0.16, 1, 0)
            a["paha" + s] = (k * 0.2, -1, 0.45 + 0.3 * s_)
            a["lutut" + s] = (k * 0.05, -1, -0.45)
        return spek

    def gantung(t):
        spek = ayun(0)
        spek["putar"] = Rotation.from_euler("z", 0.08 * np.sin(2 * PI * t)).as_matrix()
        spek["pinggul"] = pl(0.72 * H)
        a = spek["arah"]
        a["bahuB"], a["sikuB"] = (0.3, -1, 0.1), (0.15, -1, 0.3)
        del a["tanganB"]
        return spek

    def raih(t):
        k = np.sin(PI * t) ** 2
        spek = santai(kaki({"pinggul": pl(r.berdiri), "arah": {"dada": (0.14 * k, 1, 0.05 * k),
                                                               "kepala": (-0.1 * k, 1, -0.3 * k)}}), kecuali="A")
        spek["arah"]["bahuA"] = (-0.45, -1 + 2.1 * k, 0.25)
        spek["arah"]["sikuA"] = (-0.15 * (1 - k), -1 + 2.2 * k, 0.15)
        spek["arah"]["tanganA"] = spek["arah"]["sikuA"]
        return spek

    # (nama, detik, jumlah frame, fungsi, cara menapak, properti)
    return tinggi_duduk, [
        ("Idle", 3.0, 24, diam, "tanah", ()),
        ("Interact", 2.4, 30, interaksi, "tanah", ()),
        ("Gesture", 2.4, 36, gestur, "tanah", ()),
        ("Turn", 3.0, 48, berputar, "tanah", ()),
        ("Attack", 1.4, 36, serang, "tanah", ()),
        ("Cast", 2.6, 40, sihir, "tanah", ()),
        ("Stomp", 1.6, 36, hentak, "tanah", ()),
        ("Climb", 1.6, 32, panjat, "bebas", ()),
        ("Swing", 2.0, 32, ayun, "bebas", ()),
        ("Hang", 3.0, 16, gantung, "bebas", ()),
        ("Reach", 2.4, 30, raih, "tanah", ()),
        ("Stand", 3.0, 12, rentang, "tanah", ()),
        ("Sit", 3.0, 12, duduk, "bebas", ("kursi",)),
        ("Walk", 1.3, 32, jalan, "tanah", ()),
        ("Run", 0.75, 24, lambda t: jalan(t, True), "bebas", ()),
        ("Jump", 1.6, 48, loncat, "lompat", ()),
        ("Fly", 2.5, 24, terbang, "bebas", ()),
        ("Sleep", 4.0, 16, tidur, "kasur", ("kasur",)),
        ("Crouch", 3.0, 12, jongkok, "tanah", ()),
        ("Pistol", 2.5, 10, pistol, "tanah", ("pistol",)),
        ("Sniper", 2.5, 10, bidik, "tanah", ("sniper",)),
        ("Hammer", 2.0, 40, godam, "tanah", ("palu",)),
        ("Dance", 1.6, 32, joget, "tanah", ()),
        ("Flip", 1.8, 48, salto, "lompat", ()),
        ("Handstand", 3.0, 16, tangan, "tanah", ()),
        ("Wave", 2.0, 32, lambai, "tanah", ()),
        ("Kick", 1.4, 28, tendang, "tanah", ()),
    ]


# ---------------------------------------------------------------- pembuatan klip
def _quat(m, sebelum=None):
    q = Rotation.from_matrix(m).as_quat()
    if sebelum is not None and q @ sebelum < 0:
        q = -q
    return q


def _rekam(frames):
    """frames: [(G, pos)] -> rotasi lokal tiap sendi dan posisi akar."""
    rot = np.zeros((len(frames), len(SENDI), 4))
    akar = np.zeros((len(frames), 3))
    for i, (G, pos) in enumerate(frames):
        akar[i] = pos["pinggul"]
        for k, j in enumerate(SENDI):
            lokal = G[INDUK[j]].T @ G[j] if j in INDUK else G[j]
            rot[i, k] = _quat(lokal, rot[i - 1, k] if i else None)
    return rot, akar


def _genggam(G, pos, P, s, sumbu):
    """Letakkan properti di telapak tangan, lalu nyatakan relatif terhadap tangan."""
    j = "tangan" + s
    telapak = pos[j] + G[j] @ (P["ujung_" + j] - P[j]) * 0.45
    z = _n(sumbu)
    atas = np.array([0, 1.0, 0]) if abs(z[1]) < 0.95 else np.array([0, 0, -1.0])
    x = _n(np.cross(atas, z))
    M = np.stack([x, np.cross(z, x), z], 1)
    return dict(induk=SENDI.index(j), t=G[j].T @ (telapak - pos[j]), q=_quat(G[j].T @ M))


def buat_klip(r, pilihan=None, kecuali=()):
    """Hasil: (daftar klip, daftar properti) siap ditulis ke GLB.

    pilihan: nama gerakan yang dibuat, urut sesuai daftar itu (None = semua).
    """
    H = r.H
    tinggi_duduk, daftar = _daftar(r)
    if pilihan is not None:
        menurut = {d[0]: d for d in daftar}
        daftar = [menurut[n] for n in pilihan if n in menurut]
    daftar = [d for d in daftar if d[0] not in kecuali]
    tebal_kasur = 0.09 * H
    diam = {j: np.eye(3) for j in SENDI}
    pos_awal = {j: r.P[j] for j in SENDI}
    rot, akar = _rekam([(diam, pos_awal)] * 2)
    klip = [dict(nama="Original", waktu=np.array([0.0, 1.0]), rot=rot, akar=akar, properti=())]
    properti_jadi = {}

    for nama, detik, n, fungsi, tapak, benda in daftar:
        frames, batas = [], []
        for i in range(n + 1):
            G, pos = r.selesaikan(fungsi(i / n))
            if tapak != "bebas":
                y = r.kulit(G, pos)[:, 1]
                geser = -y.min()
                if tapak == "lompat":             # hanya jangan sampai menembus lantai
                    geser = max(geser, 0.0) if 0.2 < i / n < 0.8 else geser
                elif tapak == "kasur":
                    geser += tebal_kasur - 0.01 * H
                pos = {j: p + [0, geser, 0] for j, p in pos.items()}
            frames.append((G, pos))
        rot, akar = _rekam(frames)
        klip.append(dict(nama=nama, waktu=np.linspace(0, detik, n + 1), rot=rot, akar=akar,
                         properti=benda))

        G, pos = frames[0]
        if "kursi" in benda:
            badan = r.kulit(G, pos, penuh=True)
            dekat = (np.abs(badan[:, 0] - pos["pinggul"][0]) < 0.1 * H) & \
                    (badan[:, 1] > tinggi_duduk + 0.1 * H) & (badan[:, 1] < tinggi_duduk + 0.42 * H)
            belakang = float(np.percentile(badan[dekat, 2], 1)) if dekat.any() else -0.12 * H
            lebar = min(max(abs(r.P["pahaB"][0] - r.P["pahaA"][0]) * 1.6 + 0.16 * H, 0.3 * H), 0.55 * H)
            properti_jadi["kursi"] = dict(bagian=properti.kursi(
                H, tinggi_duduk, pos["pinggul"][2], lebar, belakang - 0.03 * H))
        if "kasur" in benda:
            badan = r.kulit(G, pos, penuh=True)
            properti_jadi["kasur"] = dict(bagian=properti.kasur(H, badan.min(0), badan.max(0), tebal_kasur))
        if "pistol" in benda:
            properti_jadi["pistol"] = dict(bagian=properti.pistol(H),
                                           **_genggam(G, pos, r.P, "A", (0, 0, 1)))
        if "sniper" in benda:
            properti_jadi["sniper"] = dict(bagian=properti.sniper(H),
                                           **_genggam(G, pos, r.P, "A", (0.0, 0.0, 1)))
        if "palu" in benda:                        # arah gagang dihitung saat menghantam
            G2, pos2 = frames[int(round(0.66 * n))]
            lengan = G2["sikuA"] @ _n(r.P["tanganA"] - r.P["sikuA"])
            properti_jadi["palu"] = dict(bagian=properti.palu(H),
                                         **_genggam(G2, pos2, r.P, "A", rx(0.35) @ lengan))
    return klip, properti_jadi
