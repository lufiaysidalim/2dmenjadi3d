"""Mesin geometri struktur tipis berbasis kurva penyangga.

Membangun selaput bershell tipis dari grid kurva 3D yang sudah disiapkan/
ditandai pengguna atau modul lain. Bukan segmentasi gambar dan bukan inferensi
anatomi otomatis. Hasil adalah kandidat geometri yang wajib ditinjau.
"""
from __future__ import annotations
import numpy as np


def _validasi_kurva(rangka):
    if not isinstance(rangka, (list, tuple)) or len(rangka) < 2:
        raise ValueError("rangka harus berisi minimal dua kurva penyangga.")
    curves = []
    sample_count = None
    for i, curve in enumerate(rangka):
        arr = np.asarray(curve, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 2:
            raise ValueError(f"Kurva {i} harus berupa array Nx3 minimal dua titik.")
        if not np.isfinite(arr).all():
            raise ValueError(f"Kurva {i} mengandung koordinat non-finite.")
        if sample_count is None:
            sample_count = len(arr)
        elif len(arr) != sample_count:
            raise ValueError("Semua kurva harus memiliki jumlah sampel yang sama.")
        curves.append(arr)
    return np.stack(curves, axis=0)


def _normal_grid(grid):
    # Turunan sepanjang indeks kurva dan indeks sampel.
    d_r = np.gradient(grid, axis=0)
    d_s = np.gradient(grid, axis=1)
    normals = np.cross(d_r, d_s)
    lengths = np.linalg.norm(normals, axis=2)
    if np.any(lengths <= 1e-12):
        raise ValueError("Grid memiliki area degenerat; kurva penyangga perlu diperbaiki.")
    return normals / lengths[..., None]


def _audit_topologi(faces, vertex_count):
    edge_count = {}
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edge_count[key] = edge_count.get(key, 0) + 1
    boundary = sum(n == 1 for n in edge_count.values())
    nonmanifold = sum(n > 2 for n in edge_count.values())
    return {
        "vertex_count": int(vertex_count),
        "face_count": int(len(faces)),
        "edge_count": int(len(edge_count)),
        "boundary_edges": int(boundary),
        "nonmanifold_edges": int(nonmanifold),
        "closed_two_manifold_candidate": bool(len(faces) and boundary == 0 and nonmanifold == 0),
    }



def haluskan_field_ketebalan(field, iterasi=1, kekuatan=0.5):
    """Smoothing 2D empat-tetangga; batas grid dipertahankan."""
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) < 2 or not np.isfinite(arr).all() or np.any(arr <= 0):
        raise ValueError("field harus array 2D minimal 2x2 dengan nilai positif dan finite.")
    if isinstance(iterasi, bool) or not isinstance(iterasi, (int, np.integer)) or iterasi < 0 or iterasi > 100:
        raise ValueError("iterasi harus integer antara 0 dan 100.")
    if isinstance(kekuatan, bool) or not np.isscalar(kekuatan) or not np.isfinite(kekuatan) or not 0 <= float(kekuatan) <= 1:
        raise ValueError("kekuatan harus bernilai 0 sampai 1.")
    out = arr.copy()
    alpha = float(kekuatan)
    for _ in range(int(iterasi)):
        pad = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        avg = (pad[:-2, 1:-1] + pad[2:, 1:-1] +
               pad[1:-1, :-2] + pad[1:-1, 2:]) * 0.25
        out = (1.0 - alpha) * out + alpha * avg
    return out


def bangun_membran_dari_rangka(rangka, ketebalan=0.01,
                               skala_ketebalan_rel_bentang=0.01,
                               ketebalan_lokal=None,
                               smoothing_iterasi=0,
                               smoothing_kekuatan=0.5):
    """Bangun shell membran tertutup dari minimal dua kurva 3D berkorespondensi.

    `rangka` adalah list kurva (masing-masing Nx3) yang berurutan melintasi
    lebar membran. Setiap indeks titik pada kurva harus memiliki korespondensi
    sepanjang arah kurva. Ketebalan berupa satuan koordinat model.
    """
    grid = _validasi_kurva(rangka)
    for name, value in (("ketebalan", ketebalan),
                        ("skala_ketebalan_rel_bentang", skala_ketebalan_rel_bentang)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(f"{name} harus skalar numerik.")
        if not np.isfinite(value) or float(value) < 0:
            raise ValueError(f"{name} harus finite dan tidak negatif.")
    bounds = np.ptp(grid.reshape(-1, 3), axis=0)
    span = float(np.linalg.norm(bounds))
    if span <= 1e-12:
        raise ValueError("Bentang rangka terlalu kecil.")
    thick = float(ketebalan)
    if thick == 0:
        thick = span * float(skala_ketebalan_rel_bentang)
    if thick <= 0 or thick >= span * 0.5:
        raise ValueError("Ketebalan harus lebih besar dari nol dan kurang dari setengah bentang.")
    if ketebalan_lokal is None:
        thickness_grid = np.full(grid.shape[:2], thick, dtype=np.float64)
        thickness_mode = "uniform"
    else:
        thickness_grid = np.asarray(ketebalan_lokal, dtype=np.float64)
        if thickness_grid.shape != grid.shape[:2]:
            raise ValueError("ketebalan_lokal harus memiliki bentuk (jumlah_kurva, jumlah_sampel).")
        if not np.isfinite(thickness_grid).all() or np.any(thickness_grid <= 0):
            raise ValueError("ketebalan_lokal harus finite dan seluruh nilainya lebih besar dari nol.")
        if np.any(thickness_grid >= span * 0.5):
            raise ValueError("Setiap ketebalan lokal harus kurang dari setengah bentang.")
        thickness_mode = "spatially_varying"
        thickness_grid = haluskan_field_ketebalan(
            thickness_grid, iterasi=smoothing_iterasi, kekuatan=smoothing_kekuatan
        )
        if smoothing_iterasi > 0:
            thickness_mode = "spatially_varying_smoothed"
    normals = _normal_grid(grid)
    half = thickness_grid[..., None] * 0.5
    front = grid + normals * half
    back = grid - normals * half
    nr, ns, _ = grid.shape
    front_ids = np.arange(nr * ns).reshape(nr, ns)
    back_ids = front_ids + nr * ns
    vertices = np.vstack([front.reshape(-1, 3), back.reshape(-1, 3)])
    faces = []

    # Permukaan depan dan belakang.
    for i in range(nr - 1):
        for j in range(ns - 1):
            a, b = int(front_ids[i, j]), int(front_ids[i + 1, j])
            c, d = int(front_ids[i + 1, j + 1]), int(front_ids[i, j + 1])
            faces.extend(((a, b, c), (a, c, d)))
            aa, bb = int(back_ids[i, j]), int(back_ids[i + 1, j])
            cc, dd = int(back_ids[i + 1, j + 1]), int(back_ids[i, j + 1])
            faces.extend(((aa, cc, bb), (aa, dd, cc)))

    # Tutup empat sisi perimeter grid; tiap quad dibagi dua segitiga.
    def wall(a, b):
        # a,b adalah pasangan indeks pada perimeter di permukaan depan.
        aa, bb = a + nr * ns, b + nr * ns
        faces.extend(((a, b, bb), (a, bb, aa)))

    # Dua tepi sepanjang arah sampel.
    for j in range(ns - 1):
        wall(int(front_ids[0, j]), int(front_ids[0, j + 1]))
        wall(int(front_ids[nr - 1, j + 1]), int(front_ids[nr - 1, j]))
    # Dua tepi sepanjang arah kurva.
    for i in range(nr - 1):
        wall(int(front_ids[i + 1, 0]), int(front_ids[i, 0]))
        wall(int(front_ids[i, ns - 1]), int(front_ids[i + 1, ns - 1]))

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    topology = _audit_topologi(faces, len(vertices))
    tri = vertices[faces]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                    tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    degenerate = int(np.count_nonzero(areas <= 1e-12))
    return {
        "vertices": vertices.tolist(),
        "faces": faces.tolist(),
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "thickness": thick if ketebalan_lokal is None else None,
        "thickness_mode": thickness_mode,
        "thickness_range": [float(thickness_grid.min()), float(thickness_grid.max())],
        "grid_shape": [int(nr), int(ns)],
        "topology": topology,
        "degenerate_faces": degenerate,
        "status": "candidate_ready_for_review" if topology["closed_two_manifold_candidate"] and degenerate == 0 else "review_required",
        "automatic_image_inference": False,
        "self_intersection_checked": False,
        "limitations": [
            "Kurva penyangga dan korespondensi titik harus disediakan dari luar.",
            "Ketebalan adalah parameter model, bukan hasil pengukuran dari foto.",
            "Smoothing ketebalan lokal memakai rata-rata tetangga 4-arah; bukan simulasi fisik atau inferensi dari gambar.",
            "Self-intersection belum diperiksa." ,
            "Tidak melakukan segmentasi, rekonstruksi tulang, atau inferensi anatomi.",
            "Belum memeriksa self-intersection atau deformasi saat animasi.",
            "Kandidat harus diperiksa secara visual sebelum dipakai."
        ],
    }
