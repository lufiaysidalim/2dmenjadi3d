"""Fondasi generik distribusi detail berbasis guide pada permukaan mesh.

Modul ini menghasilkan data guide/instance (titik pangkal, arah, basis lokal,
panjang, dan face asal), bukan mesh akhir rambut/bulu/serat. Ia sengaja tidak
mengunci jenis detail tertentu sehingga dapat dipakai modul spesialis berikutnya.
"""
from __future__ import annotations

import numpy as np
import math


def distribusikan_guide_permukaan(vertices, faces, jumlah, panjang,
                                  seed=0, variasi_panjang=0.0,
                                  bias_tangen=0.0, offset_normal=0.0):
    """Sebar guide deterministik pada mesh segitiga berdasarkan luas permukaan.

    Args:
        vertices: koordinat Nx3.
        faces: indeks segitiga Mx3.
        jumlah: jumlah guide (integer >= 0).
        panjang: panjang dasar positif.
        seed: seed integer untuk reproduksibilitas.
        variasi_panjang: fraksi variasi simetris [0, 1].
        bias_tangen: campuran arah normal menuju tangen [0, 1].
        offset_normal: offset pangkal sepanjang normal (boleh negatif).

    Returns:
        Dictionary array/list berisi origins, directions, tangents, bitangents,
        lengths, face_indices, barycentric, dan metadata metode.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f_raw = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus array finite Nx3 dengan minimal 3 titik.")
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or len(f_raw) < 1:
        raise ValueError("faces harus array Mx3 berisi minimal satu segitiga.")
    if not np.issubdtype(f_raw.dtype, np.integer):
        if not np.isfinite(f_raw).all() or not np.equal(f_raw, np.floor(f_raw)).all():
            raise ValueError("Indeks faces harus integer.")
    f = f_raw.astype(np.int64)
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("Indeks faces berada di luar rentang vertices.")
    if isinstance(jumlah, (bool, np.bool_)) or not isinstance(jumlah, (int, np.integer)) or jumlah < 0 or jumlah > 2_000_000:
        raise ValueError("jumlah harus integer antara 0 dan 2.000.000.")
    for name, value in (("panjang", panjang), ("variasi_panjang", variasi_panjang),
                        ("bias_tangen", bias_tangen), ("offset_normal", offset_normal)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} harus skalar finite.")
    if panjang <= 0 or not 0 <= variasi_panjang <= 1 or not 0 <= bias_tangen <= 1:
        raise ValueError("panjang harus >0; variasi_panjang dan bias_tangen harus 0..1.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed harus integer.")

    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = double_area > 1e-12
    if not np.any(valid):
        raise ValueError("Mesh tidak memiliki segitiga dengan luas yang valid.")
    valid_faces = f[valid]
    valid_tri = tri[valid]
    areas = double_area[valid] * 0.5
    normals = cross[valid] / double_area[valid, None]
    rng = np.random.default_rng(int(seed))
    n = int(jumlah)
    if n == 0:
        empty3 = np.empty((0, 3), dtype=np.float64)
        return {"origins": empty3.tolist(), "directions": empty3.tolist(),
                "tangents": empty3.tolist(), "bitangents": empty3.tolist(),
                "lengths": [], "face_indices": [], "barycentric": [],
                "count": 0, "seed": int(seed), "sampling": "area_weighted",
                "degenerate_faces_skipped": int(np.count_nonzero(~valid)),
                "final_geometry_generated": False}

    chosen = rng.choice(len(valid_faces), size=n, p=areas / areas.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    bary = np.column_stack((1-r1, r1*(1-r2), r1*r2))
    chosen_tri = valid_tri[chosen]
    origins = np.einsum("ni,nij->nj", bary, chosen_tri)
    normal = normals[chosen]

    # Pilih edge terpanjang sebagai referensi tangent, lalu proyeksikan ke bidang.
    edges = np.stack((chosen_tri[:, 1]-chosen_tri[:, 0],
                      chosen_tri[:, 2]-chosen_tri[:, 1],
                      chosen_tri[:, 0]-chosen_tri[:, 2]), axis=1)
    edge_lengths = np.linalg.norm(edges, axis=2)
    edge = edges[np.arange(n), np.argmax(edge_lengths, axis=1)]
    tangent = edge - np.sum(edge * normal, axis=1)[:, None] * normal
    tnorm = np.linalg.norm(tangent, axis=1)
    tangent = tangent / np.maximum(tnorm[:, None], 1e-15)
    bitangent = np.cross(normal, tangent)
    bitangent /= np.maximum(np.linalg.norm(bitangent, axis=1)[:, None], 1e-15)

    # Arah guide tetap berada di hemisfer normal; bias tangen mengubah orientasi,
    # bukan membalik arah ke dalam permukaan.
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    direction = normal * (1.0 - bias_tangen) + tangent * (bias_tangen * signs[:, None])
    direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-15)
    lengths = panjang * (1.0 + rng.uniform(-variasi_panjang, variasi_panjang, size=n))
    origins = origins + normal * float(offset_normal)

    return {
        "origins": origins.tolist(), "directions": direction.tolist(),
        "tangents": tangent.tolist(), "bitangents": bitangent.tolist(),
        "lengths": lengths.tolist(),
        "face_indices": np.flatnonzero(valid)[chosen].astype(int).tolist(),
        "barycentric": bary.tolist(), "count": n, "seed": int(seed),
        "sampling": "area_weighted", "degenerate_faces_skipped": int(np.count_nonzero(~valid)),
        "final_geometry_generated": False,
        "limitations": [
            "Menghasilkan guide/instance data, bukan geometri akhir atau simulasi helai.",
            "Kualitas arah bergantung pada normal dan winding mesh input.",
            "Belum ada collision, grooming, material, level-of-detail, atau animasi.",
            "Kepadatan dan panjang adalah parameter pengguna, bukan hasil inferensi foto."
        ]
    }



def bangun_geometri_dari_guide(origins, directions, lengths, radius,
                               sides=6, taper=0.65, seed=0):
    """Bangun kandidat geometri tabung meruncing dari data guide.

    Setiap guide menjadi tabung pendek dengan cincin sepanjang arah guide.
    Output berupa satu mesh gabungan tanpa welding antartabung. Fungsi ini
    tidak melakukan collision resolution atau material assignment.
    """
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    if o.size == 0 and d.size == 0 and l.size == 0:
        o = np.empty((0, 3), dtype=np.float64)
        d = np.empty((0, 3), dtype=np.float64)
        l = np.empty((0,), dtype=np.float64)
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or l.shape != (len(o),):
        raise ValueError("origins/directions harus Nx3 dan lengths harus N.")
    if not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(l).all():
        raise ValueError("Semua data guide harus finite.")
    if np.any(l <= 0) or np.any(np.linalg.norm(d, axis=1) <= 1e-12):
        raise ValueError("Panjang dan arah guide harus valid dan tidak nol.")
    if isinstance(radius, (bool, np.bool_)) or not np.isscalar(radius) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius harus skalar finite dan positif.")
    if isinstance(sides, (bool, np.bool_)) or not isinstance(sides, (int, np.integer)) or not 3 <= sides <= 64:
        raise ValueError("sides harus integer 3 sampai 64.")
    if isinstance(taper, (bool, np.bool_)) or not np.isscalar(taper) or not np.isfinite(taper) or not 0 <= taper < 1:
        raise ValueError("taper harus berada pada rentang 0 sampai kurang dari 1.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed harus integer.")

    n = len(o)
    if n == 0:
        return {"vertices": [], "faces": [], "vertex_count": 0, "face_count": 0,
                "guide_count": 0, "status": "empty", "collision_checked": False}
    d = d / np.linalg.norm(d, axis=1)[:, None]
    rng = np.random.default_rng(int(seed))
    vertices, faces = [], []
    for i in range(n):
        # Basis stabil: pilih sumbu yang tidak hampir sejajar dengan arah.
        axis = np.array([1.0, 0.0, 0.0]) if abs(d[i, 0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d[i], axis)
        u /= np.linalg.norm(u)
        v = np.cross(d[i], u)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base = len(vertices)
        for ring, (t, rscale) in enumerate(((0.0, 1.0), (0.5, 1.0 - 0.45*taper), (1.0, 1.0-taper))):
            center = o[i] + d[i] * l[i] * t
            r = float(radius) * rscale
            for j in range(int(sides)):
                angle = phase + 2.0 * np.pi * j / int(sides)
                point = center + r * (np.cos(angle)*u + np.sin(angle)*v)
                vertices.append(point.tolist())
        # Sisi antar cincin.
        for ring in range(2):
            a0 = base + ring * int(sides)
            b0 = base + (ring+1) * int(sides)
            for j in range(int(sides)):
                jn = (j+1) % int(sides)
                faces.append([a0+j, a0+jn, b0+jn])
                faces.append([a0+j, b0+jn, b0+j])
        # Caps.
        faces.append(list(reversed([base+j for j in range(int(sides))])))
        tip = base + 2*int(sides)
        faces.append([tip+j for j in range(int(sides))])
    return {
        "vertices": vertices, "faces": faces,
        "vertex_count": len(vertices), "face_count": len(faces),
        "guide_count": n, "sides_per_guide": int(sides),
        "status": "candidate_geometry",
        "collision_checked": False,
        "limitations": [
            "Tabung meruncing generik; bukan bentuk khusus anatomi atau helai realistis.",
            "Tabung antar-guide tidak di-weld dan belum diperiksa tabrakan.",
            "Belum ada adaptasi radius, material, UV, LOD, atau deformasi."
        ]
    }


def audit_kepadatan_guide(origins, min_distance):
    """Audit jarak pangkal guide memakai spatial hash 3D.

    Pemeriksaan eksak untuk pasangan dalam ambang. Kompleksitas rata-rata
    mendekati O(N) pada distribusi wajar; kasus sangat padat tetap dapat
    mendekati O(N²). `minimum_pair_distance` adalah minimum dari pasangan
    kandidat yang diperiksa dalam sel tetangga, bukan jaminan nearest-neighbour
    global jika ambang nol.
    """
    pts = np.asarray(origins, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        raise ValueError("origins harus array finite Nx3.")
    if isinstance(min_distance, (bool, np.bool_)) or not np.isscalar(min_distance) or not np.isfinite(min_distance) or min_distance < 0:
        raise ValueError("min_distance harus skalar finite dan tidak negatif.")
    threshold = float(min_distance)
    n = len(pts)
    if n == 0 or threshold == 0:
        return {
            "valid": True, "guide_count": int(n),
            "minimum_pair_distance": None, "threshold": threshold,
            "close_pairs": [], "pair_count": 0,
            "method": "spatial_hash_3d",
            "limitations": ["Ambang nol tidak memerlukan pencarian pasangan; jarak tetangga global tidak dihitung.",
                            "Hanya memeriksa pangkal guide, bukan tabrakan sepanjang guide atau geometri akhir."]
        }

    cell_size = threshold
    cells = np.floor(pts / cell_size).astype(np.int64)
    buckets = {}
    pairs = []
    min_seen = None
    offsets = [(x, y, z) for x in (-1, 0, 1)
               for y in (-1, 0, 1) for z in (-1, 0, 1)]
    threshold_sq = threshold * threshold

    for i, (point, cell_arr) in enumerate(zip(pts, cells)):
        cell = tuple(int(x) for x in cell_arr)
        for dx, dy, dz in offsets:
            neighbor = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
            for j in buckets.get(neighbor, ()):
                delta = point - pts[j]
                dist_sq = float(np.dot(delta, delta))
                dist = math.sqrt(dist_sq)
                min_seen = dist if min_seen is None else min(min_seen, dist)
                if dist_sq < threshold_sq:
                    pairs.append([int(j), int(i), dist])
        buckets.setdefault(cell, []).append(i)

    return {
        "valid": len(pairs) == 0,
        "guide_count": int(n),
        "minimum_pair_distance": min_seen,
        "threshold": threshold,
        "close_pairs": pairs,
        "pair_count": len(pairs),
        "method": "spatial_hash_3d",
        "cell_size": cell_size,
        "limitations": [
            "Hanya memeriksa jarak pangkal guide, bukan tabrakan sepanjang guide atau geometri akhir.",
            "Kinerja dapat menurun pada distribusi sangat padat karena jumlah kandidat per sel meningkat."
        ]
    }


def _jarak_dua_segmen(p1, q1, p2, q2):
    """Jarak minimum eksak antara dua segmen garis 3D (termasuk kasus degenerat)."""
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    eps = 1e-15
    if a <= eps and c <= eps:
        return float(np.linalg.norm(p1 - p2))
    if a <= eps:
        s, t = 0.0, np.clip(e / c, 0.0, 1.0)
    elif c <= eps:
        t, s = 0.0, np.clip(-d / a, 0.0, 1.0)
    else:
        denom = a * c - b * b
        s = np.clip((b * e - c * d) / denom, 0.0, 1.0) if denom > eps else 0.0
        t = (b * s + e) / c
        if t < 0.0:
            t = 0.0
            s = np.clip(-d / a, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = np.clip((b - d) / a, 0.0, 1.0)
    delta = (p1 + s * u) - (p2 + t * v)
    return float(np.linalg.norm(delta))


def audit_kedekatan_segmen(segmen, min_distance, max_cells_per_segment=100000):
    """Audit jarak antarpasangan segmen 3D dengan broad-phase spatial hash.

    `segmen` berbentuk Nx2x3. AABB tiap segmen diperluas setengah ambang,
    dimasukkan ke sel grid, lalu pasangan kandidat diuji dengan jarak segmen-
    segmen eksak. Ini mendeteksi kedekatan sepanjang guide, bukan hanya pangkal.
    Segmen yang sangat panjang dan melintasi terlalu banyak sel ditangani
    melalui daftar overflow yang dibandingkan terhadap semua segmen lain.
    """
    s = np.asarray(segmen, dtype=np.float64)
    if s.size == 0:
        s = np.empty((0, 2, 3), dtype=np.float64)
    if s.ndim != 3 or s.shape[1:] != (2, 3) or not np.isfinite(s).all():
        raise ValueError("segmen harus array finite Nx2x3.")
    if isinstance(min_distance, (bool, np.bool_)) or not np.isscalar(min_distance) or not np.isfinite(min_distance) or min_distance < 0:
        raise ValueError("min_distance harus skalar finite dan tidak negatif.")
    if isinstance(max_cells_per_segment, (bool, np.bool_)) or not isinstance(max_cells_per_segment, (int, np.integer)) or max_cells_per_segment < 1:
        raise ValueError("max_cells_per_segment harus integer positif.")
    threshold = float(min_distance)
    n = len(s)
    if n < 2 or threshold == 0:
        return {"valid": True, "segment_count": int(n), "pair_count": 0,
                "close_pairs": [], "threshold": threshold,
                "method": "aabb_spatial_hash_plus_exact_segment_distance",
                "limitations": ["Ambang nol melewati audit pasangan.",
                                "Tidak menguji tabrakan terhadap parent surface atau mesh tabung akhir."]}

    cell_size = threshold
    half = threshold * 0.5
    lower = np.minimum(s[:, 0], s[:, 1]) - half
    upper = np.maximum(s[:, 0], s[:, 1]) + half
    buckets, overflow = {}, []
    candidate_pairs = set()
    for i in range(n):
        lo = np.floor(lower[i] / cell_size).astype(np.int64)
        hi = np.floor(upper[i] / cell_size).astype(np.int64)
        dims = hi - lo + 1
        cell_count = int(dims[0]) * int(dims[1]) * int(dims[2])
        if cell_count > int(max_cells_per_segment):
            overflow.append(i)
            continue
        for x in range(int(lo[0]), int(hi[0]) + 1):
            for y in range(int(lo[1]), int(hi[1]) + 1):
                for z in range(int(lo[2]), int(hi[2]) + 1):
                    key = (x, y, z)
                    for j in buckets.get(key, ()):
                        candidate_pairs.add((j, i))
                    buckets.setdefault(key, []).append(i)
    if overflow:
        overflow_set = set(overflow)
        for i in overflow:
            for j in range(n):
                if j != i:
                    candidate_pairs.add((min(i, j), max(i, j)))
        # Segmen biasa yang AABB-nya overlap dengan overflow juga harus diuji.
        for i in range(n):
            if i in overflow_set:
                continue
            for j in overflow:
                candidate_pairs.add((min(i, j), max(i, j)))

    pairs = []
    for i, j in sorted(candidate_pairs):
        distance = _jarak_dua_segmen(s[i, 0], s[i, 1], s[j, 0], s[j, 1])
        if distance < threshold:
            pairs.append([int(i), int(j), distance])
    return {"valid": not pairs, "segment_count": int(n),
            "pair_count": len(pairs), "close_pairs": pairs,
            "threshold": threshold, "method": "aabb_spatial_hash_plus_exact_segment_distance",
            "candidate_pair_count": len(candidate_pairs),
            "overflow_segment_count": len(overflow),
            "limitations": [
                "Audit jarak antara sumbu segmen garis; radius/ketebalan geometri belum dimasukkan.",
                "Broad-phase AABB spatial hash; segmen overflow memerlukan perbandingan lebih luas.",
                "Belum menguji tabrakan terhadap parent surface, mesh akhir, atau deformasi animasi."
            ]}


def audit_kedekatan_guide(origins, directions, lengths, min_distance,
                          max_cells_per_segment=100000):
    """Ubah guide lurus menjadi segmen lalu audit jarak sepanjang guide."""
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    if o.size == 0 and d.size == 0 and l.size == 0:
        o, d, l = np.empty((0, 3)), np.empty((0, 3)), np.empty((0,))
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or l.shape != (len(o),):
        raise ValueError("origins/directions harus Nx3 dan lengths harus N.")
    if not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(l).all():
        raise ValueError("Data guide harus finite.")
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms <= 1e-12) or np.any(l <= 0):
        raise ValueError("Arah guide tidak boleh nol dan panjang harus positif.")
    unit = d / np.maximum(norms[:, None], 1e-15)
    segments = np.stack((o, o + unit * l[:, None]), axis=1)
    result = audit_kedekatan_segmen(segments, min_distance, max_cells_per_segment)
    result["guide_count"] = int(len(o))
    result["method"] = "guide_segment_" + result["method"]
    return result


def _jarak_titik_mesh_segitatiga(point, triangles, chunk_size=4096):
    """Jarak minimum titik-ke-segitiga; proyeksi bidang dan tiga sisi segitiga."""
    best_sq = float("inf")
    best_index = -1
    p = np.asarray(point, dtype=np.float64)
    for start in range(0, len(triangles), chunk_size):
        tri = triangles[start:start + chunk_size]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b-a, c-a
        ap = p-a
        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d11 = np.einsum("ij,ij->i", ac, ac)
        d20 = np.einsum("ij,ij->i", ap, ab)
        d21 = np.einsum("ij,ij->i", ap, ac)
        denom = d00*d11 - d01*d01
        safe = np.abs(denom) > 1e-20
        vv = np.zeros(len(tri)); ww = np.zeros(len(tri))
        vv[safe] = (d11[safe]*d20[safe] - d01[safe]*d21[safe]) / denom[safe]
        ww[safe] = (d00[safe]*d21[safe] - d01[safe]*d20[safe]) / denom[safe]
        inside = safe & (vv >= 0) & (ww >= 0) & (vv+ww <= 1)
        proj = a + vv[:, None]*ab + ww[:, None]*ac
        dist_sq = np.einsum("ij,ij->i", p-proj, p-proj)
        dist_sq[~inside] = np.inf
        for x, y in ((a, b), (b, c), (c, a)):
            edge = y-x
            den = np.einsum("ij,ij->i", edge, edge)
            t = np.zeros(len(tri))
            nz = den > 1e-20
            t[nz] = np.clip(np.einsum("ij,ij->i", p-x[nz], edge[nz]) / den[nz], 0, 1)
            q = x + t[:, None]*edge
            ds = np.einsum("ij,ij->i", p-q, p-q)
            dist_sq = np.minimum(dist_sq, ds)
        local = int(np.argmin(dist_sq))
        if float(dist_sq[local]) < best_sq:
            best_sq = float(dist_sq[local])
            best_index = start + local
    return math.sqrt(best_sq), best_index


def _bangun_bvh_segitiga(triangles, leaf_size=8):
    """Bangun AABB tree median-split deterministik untuk segitiga 3D."""
    tri_min = triangles.min(axis=1)
    tri_max = triangles.max(axis=1)
    centroids = (tri_min + tri_max) * 0.5

    def build(indices):
        node_min = tri_min[indices].min(axis=0)
        node_max = tri_max[indices].max(axis=0)
        if len(indices) <= leaf_size:
            return (node_min, node_max, indices.copy(), None, None)
        spread = np.ptp(centroids[indices], axis=0)
        axis = int(np.argmax(spread))
        order = indices[np.argsort(centroids[indices, axis], kind="mergesort")]
        middle = len(order) // 2
        if middle == 0 or middle == len(order):
            return (node_min, node_max, indices.copy(), None, None)
        left = build(order[:middle])
        right = build(order[middle:])
        return (node_min, node_max, None, left, right)

    return build(np.arange(len(triangles), dtype=np.int64))


def _jarak_titik_aabb_sq(point, lower, upper):
    delta = np.maximum(np.maximum(lower - point, point - upper), 0.0)
    return float(np.dot(delta, delta))


def _jarak_titik_bvh(point, triangles, tree, leaf_size=8):
    """Nearest point-triangle distance dengan pruning AABB; indeks lokal triangle."""
    best_sq = float("inf")
    best_index = -1
    stack = [tree]
    while stack:
        node = stack.pop()
        lower, upper, indices, left, right = node
        if _jarak_titik_aabb_sq(point, lower, upper) >= best_sq:
            continue
        if indices is not None:
            dist, local = _jarak_titik_mesh_segitatiga(point, triangles[indices], chunk_size=max(leaf_size, len(indices)))
            dist_sq = dist * dist
            if dist_sq < best_sq:
                best_sq = dist_sq
                best_index = int(indices[local])
            continue
        dl = _jarak_titik_aabb_sq(point, left[0], left[1])
        dr = _jarak_titik_aabb_sq(point, right[0], right[1])
        # LIFO: node yang lebih dekat diproses lebih dahulu.
        if dl <= dr:
            if dr < best_sq: stack.append(right)
            if dl < best_sq: stack.append(left)
        else:
            if dl < best_sq: stack.append(left)
            if dr < best_sq: stack.append(right)
    return math.sqrt(best_sq), best_index


def audit_guide_terhadap_permukaan(vertices, faces, origins, directions, lengths,
                                   clearance, samples_per_guide=12,
                                   max_samples=250000):
    """Audit jarak sampel sepanjang guide terhadap mesh induk.

    Ini adalah audit clearance berbasis sampling, bukan uji penetrasi bertanda.
    Jarak titik-ke-segitiga dihitung terhadap seluruh triangle mesh secara
    eksak untuk sampel yang diuji. Interval di antara sampel tidak dijamin.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f_raw = np.asarray(faces)
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus array finite Nx3.")
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or len(f_raw) < 1:
        raise ValueError("faces harus array Mx3.")
    if not np.issubdtype(f_raw.dtype, np.integer):
        if not np.isfinite(f_raw).all() or not np.equal(f_raw, np.floor(f_raw)).all():
            raise ValueError("Indeks faces harus integer.")
    f = f_raw.astype(np.int64)
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("Indeks faces di luar rentang vertices.")
    if o.size == 0 and d.size == 0 and l.size == 0:
        o, d, l = np.empty((0, 3)), np.empty((0, 3)), np.empty((0,))
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or l.shape != (len(o),):
        raise ValueError("origins/directions harus Nx3 dan lengths harus N.")
    if not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(l).all():
        raise ValueError("Data guide harus finite.")
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms <= 1e-12) or np.any(l <= 0):
        raise ValueError("Arah guide tidak boleh nol dan panjang harus positif.")
    if isinstance(clearance, (bool, np.bool_)) or not np.isscalar(clearance) or not np.isfinite(clearance) or clearance < 0:
        raise ValueError("clearance harus skalar finite non-negatif.")
    if isinstance(samples_per_guide, (bool, np.bool_)) or not isinstance(samples_per_guide, (int, np.integer)) or samples_per_guide < 2:
        raise ValueError("samples_per_guide harus integer minimal 2.")
    if isinstance(max_samples, (bool, np.bool_)) or not isinstance(max_samples, (int, np.integer)) or max_samples < 1:
        raise ValueError("max_samples harus integer positif.")
    total = len(o) * int(samples_per_guide)
    if total > int(max_samples):
        raise ValueError(f"Jumlah sampel {total} melampaui max_samples={max_samples}.")
    triangles_all = v[f]
    areas2 = np.linalg.norm(np.cross(triangles_all[:, 1]-triangles_all[:, 0], triangles_all[:, 2]-triangles_all[:, 0]), axis=1)
    valid_face_indices = np.flatnonzero(areas2 > 1e-12)
    triangles = triangles_all[valid_face_indices]
    if len(triangles) == 0:
        raise ValueError("Mesh tidak memiliki segitiga non-degenerat.")
    bvh = _bangun_bvh_segitiga(triangles)
    unit = d / np.maximum(norms[:, None], 1e-15)
    records = []
    for i in range(len(o)):
        best = (float("inf"), -1, None)
        for t in np.linspace(0.0, 1.0, int(samples_per_guide)):
            point = o[i] + unit[i] * l[i] * t
            dist, local_face_idx = _jarak_titik_bvh(point, triangles, bvh)
            if dist < best[0]:
                best = (dist, int(valid_face_indices[local_face_idx]), float(t))
        records.append({"guide_index": int(i), "minimum_sampled_distance": best[0],
                        "closest_valid_triangle_index": int(best[1]),
                        "closest_parameter": best[2],
                        "below_clearance": bool(best[0] < float(clearance))})
    violations = [r for r in records if r["below_clearance"]]
    return {"valid": not violations, "guide_count": int(len(o)),
            "sample_count": int(total), "samples_per_guide": int(samples_per_guide),
            "clearance": float(clearance), "violation_count": len(violations),
            "violations": violations, "guide_reports": records,
            "method": "sampled_guide_to_triangle_mesh_distance_bvh_aabb",
            "acceleration": "binary_aabb_tree_median_split",
            "bvh_leaf_size": 8,
            "valid_triangle_count": int(len(triangles)),
            "inside_outside_classified": False,
            "limitations": [
                "Mengukur jarak sampel ke permukaan segitiga; bukan klasifikasi inside/outside atau signed distance.",
                "Bagian di antara sampel dapat luput; tingkat keyakinan bergantung pada samples_per_guide.",
                "BVH mempercepat nearest-triangle query melalui pruning AABB; performa tetap bergantung pada kualitas distribusi segitiga dan struktur mesh.",
                "Belum memperhitungkan radius/ketebalan guide atau tabung hasil ekstrusi."
            ]}


def audit_collision_guide_radius(origins, directions, lengths, radii,
                                 clearance=0.0, max_cells_per_segment=100000):
    """Audit tabrakan antar-guide dengan radius kapsul sepanjang sumbu guide.

    Setiap guide diperlakukan sebagai kapsul: segmen garis pusat dengan radius
    konstan. Broad-phase memakai AABB spatial hash yang diperluas dengan ambang
    konservatif global; narrow-phase memakai jarak segmen 3D. Ini adalah
    pendekatan konservatif untuk kapsul, bukan collision mesh/tabung poligonal.
    `radii` dapat berupa skalar atau array sepanjang jumlah guide.
    """
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    if o.size == 0 and d.size == 0 and l.size == 0:
        o, d, l = np.empty((0, 3)), np.empty((0, 3)), np.empty((0,))
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or l.shape != (len(o),):
        raise ValueError("origins/directions harus Nx3 dan lengths harus N.")
    if not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(l).all():
        raise ValueError("Data guide harus finite.")
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms <= 1e-12) or np.any(l <= 0):
        raise ValueError("Arah guide tidak boleh nol dan panjang harus positif.")
    if isinstance(clearance, (bool, np.bool_)) or not np.isscalar(clearance) or not np.isfinite(clearance) or clearance < 0:
        raise ValueError("clearance harus skalar finite non-negatif.")
    if isinstance(max_cells_per_segment, (bool, np.bool_)) or not isinstance(max_cells_per_segment, (int, np.integer)) or max_cells_per_segment < 1:
        raise ValueError("max_cells_per_segment harus integer positif.")
    r = np.asarray(radii, dtype=np.float64)
    if r.ndim == 0:
        r = np.full(len(o), float(r), dtype=np.float64)
    if r.shape != (len(o),) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("radii harus skalar atau array N finite dan non-negatif.")

    n = len(o)
    if n < 2:
        return {"valid": True, "guide_count": int(n), "pair_count": 0,
                "collisions": [], "clearance": float(clearance),
                "method": "capsule_radius_aabb_spatial_hash_exact_segment_distance",
                "model": "constant_radius_capsules", "collision_checked": True}

    unit = d / norms[:, None]
    segments = np.stack((o, o + unit * l[:, None]), axis=1)
    # Global conservative broad-phase threshold ensures every possible pair
    # with ri+rj+clearance is admitted as a candidate.
    broad_threshold = float(2.0 * np.max(r) + float(clearance))
    if broad_threshold <= 0:
        broad_threshold = np.finfo(np.float64).eps
    broad = audit_kedekatan_segmen(
        segments, broad_threshold, max_cells_per_segment=max_cells_per_segment)
    collisions = []
    for i, j, _ in broad["close_pairs"]:
        distance = _jarak_dua_segmen(segments[i, 0], segments[i, 1],
                                     segments[j, 0], segments[j, 1])
        required = float(r[i] + r[j] + float(clearance))
        if distance < required:
            collisions.append({"guide_a": int(i), "guide_b": int(j),
                               "axis_distance": float(distance),
                               "required_distance": required,
                               "overlap_depth": float(required - distance)})
    return {"valid": not collisions, "guide_count": int(n),
            "pair_count": len(collisions), "collisions": collisions,
            "clearance": float(clearance), "broad_phase_threshold": broad_threshold,
            "candidate_pair_count": int(broad.get("candidate_pair_count", 0)),
            "overflow_segment_count": int(broad.get("overflow_segment_count", 0)),
            "method": "capsule_radius_aabb_spatial_hash_exact_segment_distance",
            "model": "constant_radius_capsules",
            "collision_checked": True,
            "limitations": [
                "Guide dimodelkan sebagai kapsul berjari-jari konstan, bukan mesh tabung poligonal.",
                "Belum menguji tabrakan terhadap parent surface atau geometri detail non-kapsul.",
                "Audit mendeteksi tabrakan tetapi belum menggeser atau memperbaiki guide secara otomatis.",
                "Broad-phase menggunakan radius maksimum global sehingga distribusi radius sangat bervariasi dapat menambah kandidat."
            ]}



def _titik_terdekat_dua_segmen(p1, q1, p2, q2):
    """Mengembalikan titik terdekat pada dua segmen 3D (termasuk kasus degenerat)."""
    p1, q1, p2, q2 = (np.asarray(x, dtype=np.float64) for x in (p1, q1, p2, q2))
    d1, d2, r = q1-p1, q2-p2, p1-p2
    a, e, f = float(np.dot(d1,d1)), float(np.dot(d2,d2)), float(np.dot(d2,r))
    eps = 1e-15
    if a <= eps and e <= eps:
        return p1.copy(), p2.copy()
    if a <= eps:
        s, t = 0.0, float(np.clip(f/e, 0.0, 1.0))
    else:
        c = float(np.dot(d1,r))
        if e <= eps:
            t, s = 0.0, float(np.clip(-c/a, 0.0, 1.0))
        else:
            b = float(np.dot(d1,d2))
            denom = a*e-b*b
            s = float(np.clip((b*f-c*e)/denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b*s+f)/e
            if t < 0.0:
                t = 0.0; s = float(np.clip(-c/a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0; s = float(np.clip((b-c)/a, 0.0, 1.0))
    return p1+s*d1, p2+t*d2


def _normal_pemisah_segmen(seg_a, seg_b):
    """Normal deterministik untuk dua sumbu yang berimpit/nyaris berimpit."""
    da, db = seg_a[1]-seg_a[0], seg_b[1]-seg_b[0]
    axis = da if np.linalg.norm(da) >= np.linalg.norm(db) else db
    axis_norm = float(np.linalg.norm(axis))
    axis = axis/axis_norm if axis_norm > 1e-15 else np.array([1.,0.,0.])
    basis = np.eye(3)[int(np.argmin(np.abs(axis)))]
    normal = np.cross(axis, basis)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-15:
        normal = np.array([0.,1.,0.]); norm = 1.0
    return normal/norm


def resolusi_collision_guide_radius(origins, directions, lengths, radii,
                                    clearance=0.0, max_iterations=20,
                                    relaxation=0.8, max_displacement=0.25,
                                    fixed=None, tolerance=1e-8):
    """Mengurangi tabrakan kapsul dengan translasi guide terbatas dan iteratif.

    Arah, panjang, dan radius tidak diubah. Guide tetap (fixed=True) tidak
    digeser. Perpindahan kumulatif tiap pangkal dibatasi max_displacement.
    Fungsi mengembalikan kandidat baru; input tidak dimutasi dan parent surface
    tidak disentuh. Hasil wajib diaudit ulang oleh pemanggil.
    """
    o = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    l = np.asarray(lengths, dtype=np.float64)
    if o.size == 0 and d.size == 0 and l.size == 0:
        o, d, l = np.empty((0,3)), np.empty((0,3)), np.empty((0,))
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or l.shape != (len(o),):
        raise ValueError("origins/directions harus Nx3 dan lengths harus N.")
    if not np.isfinite(o).all() or not np.isfinite(d).all() or not np.isfinite(l).all():
        raise ValueError("Data guide harus finite.")
    if np.any(np.linalg.norm(d, axis=1) <= 1e-12) or np.any(l <= 0):
        if len(o): raise ValueError("Arah guide tidak boleh nol dan panjang harus positif.")
    if isinstance(max_iterations, (bool,np.bool_)) or not isinstance(max_iterations,(int,np.integer)) or max_iterations < 0:
        raise ValueError("max_iterations harus integer non-negatif.")
    if not np.isfinite(relaxation) or not 0 < relaxation <= 1:
        raise ValueError("relaxation harus berada pada (0, 1].")
    if not np.isfinite(max_displacement) or max_displacement < 0:
        raise ValueError("max_displacement harus finite non-negatif.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance harus finite non-negatif.")
    n = len(o)
    r = np.asarray(radii, dtype=np.float64)
    if r.ndim == 0: r = np.full(n, float(r))
    if r.shape != (n,) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("radii harus skalar atau array N finite dan non-negatif.")
    locked = np.zeros(n,dtype=bool) if fixed is None else np.asarray(fixed,dtype=bool)
    if locked.shape != (n,): raise ValueError("fixed harus boolean sepanjang jumlah guide.")
    moved = o.copy(); total = np.zeros_like(o)
    initial = audit_collision_guide_radius(moved,d,l,r,clearance)
    history = [initial["pair_count"]]
    for iteration in range(int(max_iterations)):
        audit = audit_collision_guide_radius(moved,d,l,r,clearance)
        if not audit["collisions"]: break
        unit = d/np.linalg.norm(d,axis=1)[:,None]
        seg = np.stack((moved,moved+unit*l[:,None]),axis=1)
        delta = np.zeros_like(moved)
        for hit in audit["collisions"]:
            i,j = hit["guide_a"],hit["guide_b"]
            if locked[i] and locked[j]: continue
            pa,pb = _titik_terdekat_dua_segmen(*seg[i],*seg[j])
            vector = pa-pb; dist = float(np.linalg.norm(vector))
            normal = vector/dist if dist > 1e-12 else _normal_pemisah_segmen(seg[i],seg[j])
            target_distance = hit["required_distance"] + max(float(tolerance) * 10.0, 1e-9)
            amount = max(0.0, target_distance-dist) * float(relaxation)
            wi,wj = (0.0 if locked[i] else 1.0),(0.0 if locked[j] else 1.0)
            denom = wi+wj
            if denom <= 0: continue
            delta[i] += normal*(amount*wi/denom)
            delta[j] -= normal*(amount*wj/denom)
        proposed = moved+delta
        cumulative = proposed-o
        norms = np.linalg.norm(cumulative,axis=1)
        over = norms > max_displacement
        if np.any(over):
            cumulative[over] *= (max_displacement/norms[over])[:,None]
        moved = o+cumulative
        total = cumulative
        after = audit_collision_guide_radius(moved,d,l,r,clearance)
        history.append(after["pair_count"])
        if np.all(np.linalg.norm(delta,axis=1) <= tolerance): break
    final = audit_collision_guide_radius(moved,d,l,r,clearance)
    return {"valid": final["valid"], "origins": moved.tolist(),
            "displacements": total.tolist(), "initial_collision_count": initial["pair_count"],
            "remaining_collision_count": final["pair_count"],
            "remaining_collisions": final["collisions"],
            "iterations_used": max(0,len(history)-1), "collision_history": history,
            "fixed_guide_count": int(np.count_nonzero(locked)),
            "max_displacement": float(max_displacement),
            "method": "bounded_iterative_capsule_separation",
            "limitations": [
                "Hanya mentranslasikan guide; arah, panjang, radius, dan parent surface tidak diperbaiki.",
                "Bukan solver global; hasil dapat bergantung pada urutan pasangan dan parameter relaksasi.",
                "Benturan tersisa dilaporkan, tidak disembunyikan; pemanggil wajib menjalankan audit ulang.",
                "Belum mempertahankan ikatan pangkal ke permukaan induk atau batas anatomi."]}

def _audit_topologi_tertutup_berorientasi(faces):
    """Audit edge incidence dan konsistensi winding untuk mesh segitiga."""
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    undirected = np.sort(directed, axis=1)
    unique, counts = np.unique(undirected, axis=0, return_counts=True)
    closed = bool(len(counts) > 0 and np.all(counts == 2))
    # Edge manifold yang konsisten harus muncul sekali pada tiap arah.
    orientation_ok = True
    if closed:
        forward = {}
        for a, b in directed:
            key = (int(min(a, b)), int(max(a, b)))
            forward.setdefault(key, []).append(1 if a < b else -1)
        orientation_ok = all(len(v) == 2 and sum(v) == 0 for v in forward.values())
    boundary_edges = int(np.count_nonzero(counts == 1))
    nonmanifold_edges = int(np.count_nonzero(counts > 2))
    return {"closed_two_manifold": closed,
            "consistently_oriented": bool(orientation_ok),
            "boundary_edge_count": boundary_edges,
            "nonmanifold_edge_count": nonmanifold_edges,
            "unique_edge_count": int(len(unique))}


def _solid_angle_winding_number(point, triangles, chunk_size=4096):
    """Generalized winding number melalui jumlah sudut solid (signed)."""
    p = np.asarray(point, dtype=np.float64)
    total = 0.0
    for start in range(0, len(triangles), int(chunk_size)):
        tri = triangles[start:start + int(chunk_size)]
        a, b, c = tri[:, 0] - p, tri[:, 1] - p, tri[:, 2] - p
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)
        numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
        denominator = (la*lb*lc + np.einsum('ij,ij->i', a, b)*lc
                       + np.einsum('ij,ij->i', b, c)*la
                       + np.einsum('ij,ij->i', c, a)*lb)
        total += float(np.sum(2.0 * np.arctan2(numerator, denominator)))
    return total / (4.0 * math.pi)


def audit_titik_inside_outside_mesh(vertices, faces, points,
                                    surface_tolerance=1e-8,
                                    max_points=100000):
    """Klasifikasikan titik terhadap mesh tertutup berorientasi konsisten.

    Signed distance negatif=inside, positif=outside, nol=permukaan. Untuk mesh
    terbuka/non-manifold atau winding tidak konsisten, status inside/outside
    dikembalikan sebagai unknown dan hanya jarak unsigned yang dilaporkan.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f_raw = np.asarray(faces)
    q = np.asarray(points, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus array finite Nx3 dengan minimal 3 titik.")
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or len(f_raw) < 1:
        raise ValueError("faces harus array Mx3.")
    if not np.issubdtype(f_raw.dtype, np.integer):
        if not np.isfinite(f_raw).all() or not np.equal(f_raw, np.floor(f_raw)).all():
            raise ValueError("Indeks faces harus integer.")
    f = f_raw.astype(np.int64)
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("Indeks faces di luar rentang vertices.")
    if q.size == 0:
        q = np.empty((0, 3), dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("points harus array finite Nx3.")
    if isinstance(surface_tolerance, (bool, np.bool_)) or not np.isscalar(surface_tolerance) or not np.isfinite(surface_tolerance) or surface_tolerance < 0:
        raise ValueError("surface_tolerance harus skalar finite non-negatif.")
    if isinstance(max_points, (bool, np.bool_)) or not isinstance(max_points, (int, np.integer)) or max_points < 1:
        raise ValueError("max_points harus integer positif.")
    if len(q) > int(max_points):
        raise ValueError(f"Jumlah titik {len(q)} melampaui max_points={max_points}.")

    tri_all = v[f]
    area2 = np.linalg.norm(np.cross(tri_all[:, 1]-tri_all[:, 0],
                                    tri_all[:, 2]-tri_all[:, 0]), axis=1)
    valid_mask = area2 > 1e-12
    valid_face_indices = np.flatnonzero(valid_mask)
    triangles = tri_all[valid_mask]
    if len(triangles) == 0:
        raise ValueError("Mesh tidak memiliki segitiga non-degenerat.")
    topology = _audit_topologi_tertutup_berorientasi(f[valid_mask])
    sign_supported = topology["closed_two_manifold"] and topology["consistently_oriented"]
    bvh = _bangun_bvh_segitiga(triangles)
    reports = []
    tol = float(surface_tolerance)
    for idx, point in enumerate(q):
        dist, local_face = _jarak_titik_bvh(point, triangles, bvh)
        if dist <= tol:
            classification, signed = "surface", 0.0
            winding = None
        elif sign_supported:
            winding = _solid_angle_winding_number(point, triangles)
            inside = abs(winding) > 0.5
            classification = "inside" if inside else "outside"
            signed = -dist if inside else dist
        else:
            winding = None
            classification, signed = "unknown", None
        reports.append({"point_index": int(idx), "classification": classification,
                        "unsigned_distance": float(dist), "signed_distance": signed,
                        "closest_valid_triangle_index": int(valid_face_indices[local_face]),
                        "winding_number": winding})
    return {"point_count": int(len(q)), "reports": reports,
            "inside_count": sum(r["classification"] == "inside" for r in reports),
            "outside_count": sum(r["classification"] == "outside" for r in reports),
            "surface_count": sum(r["classification"] == "surface" for r in reports),
            "unknown_count": sum(r["classification"] == "unknown" for r in reports),
            "signed_distance_available": bool(sign_supported),
            "sign_convention": "negative_inside_positive_outside_zero_surface",
            "topology_audit": topology,
            "method": "bvh_unsigned_distance_plus_generalized_winding_number",
            "degenerate_faces_skipped": int(np.count_nonzero(~valid_mask)),
            "limitations": [
                "Tanda signed distance hanya diaktifkan untuk mesh tertutup 2-manifold dengan winding konsisten.",
                "Mesh self-intersecting atau shell yang saling tumpang tindih dapat membuat interpretasi winding ambigu.",
                "Ini klasifikasi titik; belum menguji seluruh volume/radius guide atau menyelesaikan penetrasi.",
                "Ambang surface_tolerance mengikuti satuan koordinat mesh."]}
