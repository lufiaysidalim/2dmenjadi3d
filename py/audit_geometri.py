"""Audit kualitas struktural/topologi mesh; bukan validasi anatomi."""
import numpy as np

VIEWS = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")


def _pastikan_array_numerik_real(data, nama):
    """Tolak dtype boolean, kompleks, dan object sebelum operasi numerik.

    NumPy dapat mengonversi kompleks ke float dengan membuang bagian imajiner;
    validasi eksplisit mencegah geometri berubah diam-diam saat dibaca.
    """
    arr = np.asarray(data)
    dtype = arr.dtype
    if not (np.issubdtype(dtype, np.integer) or
            np.issubdtype(dtype, np.floating)):
        raise ValueError(f"{nama} harus berupa data numerik real (integer atau float).")
    return arr


def _topologi_dasar(v, f):
    """Hitung cacat muka, verteks tak terpakai, dan komponen terhubung."""
    used = np.unique(f)
    unreferenced = int(len(v) - len(used))
    repeated = np.array([len(set(row.tolist())) != len(row) for row in f])
    canonical = np.sort(f, axis=1)
    _, counts = np.unique(canonical, axis=0, return_counts=True)
    duplicate_faces = int(np.maximum(counts - 1, 0).sum())

    # Union-find untuk komponen berdasarkan keterhubungan melalui muka.
    parent = np.arange(len(v), dtype=np.int64)
    rank = np.zeros(len(v), dtype=np.uint8)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(a, b):
        ra, rb = find(int(a)), find(int(b))
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    for face in f:
        anchor = int(face[0])
        for idx in face[1:]:
            union(anchor, int(idx))
    components = len({find(int(i)) for i in used}) if len(used) else 0
    return repeated, unreferenced, duplicate_faces, components


def _audit_sisi_muka(f):
    """Audit insidensi sisi dari urutan indeks muka (tri/quad)."""
    insidensi = {}
    arah = {}
    for face in f:
        row = [int(x) for x in face]
        for a, b in zip(row, row[1:] + row[:1]):
            key = (a, b) if a < b else (b, a)
            insidensi[key] = insidensi.get(key, 0) + 1
            arah[key] = arah.get(key, 0) + (1 if (a, b) == key else -1)
    counts = np.fromiter(insidensi.values(), dtype=np.int64, count=len(insidensi))
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    # Dua muka yang berbagi sisi seharusnya menggunakannya dengan arah berlawanan.
    winding = int(sum(1 for edge, count in insidensi.items()
                      if count == 2 and arah[edge] != 0))
    return counts, boundary, nonmanifold, winding


def _orientasi_2d(a, b, c):
    return float((b[0] - a[0]) * (c[1] - a[1]) -
                 (b[1] - a[1]) * (c[0] - a[0]))


def _segmen_berpotongan_2d(a, b, c, d, toleransi, toleransi_linear=None):
    """Uji potong dua segmen; toleransi orientasi (L²) dan jarak (L) dipisah."""
    if toleransi_linear is None:
        toleransi_linear = toleransi
    o1 = _orientasi_2d(a, b, c)
    o2 = _orientasi_2d(a, b, d)
    o3 = _orientasi_2d(c, d, a)
    o4 = _orientasi_2d(c, d, b)

    def pada_segmen(p, q, r):
        return (min(p[0], r[0]) - toleransi_linear <= q[0] <= max(p[0], r[0]) + toleransi_linear and
                min(p[1], r[1]) - toleransi_linear <= q[1] <= max(p[1], r[1]) + toleransi_linear)

    if (((o1 > toleransi and o2 < -toleransi) or
         (o1 < -toleransi and o2 > toleransi)) and
        ((o3 > toleransi and o4 < -toleransi) or
         (o3 < -toleransi and o4 > toleransi))):
        return True
    return ((abs(o1) <= toleransi and pada_segmen(a, c, b)) or
            (abs(o2) <= toleransi and pada_segmen(a, d, b)) or
            (abs(o3) <= toleransi and pada_segmen(c, a, d)) or
            (abs(o4) <= toleransi and pada_segmen(c, b, d)))


def _audit_geometri_quad(vertices, faces, toleransi_planar=1e-4):
    """Audit quad silang dan tidak planar dengan satu dekomposisi SVD per muka.

    Deviasi bidang dinormalisasi terhadap diagonal lokal. Quad tidak planar
    hanya diberi peringatan karena dapat disengaja pada permukaan lengkung.
    """
    if faces.shape[1] != 4:
        return 0, 0, 0.0, 0
    silang = 0
    tidak_planar = 0
    deviasi_maksimum = 0.0
    triangulasi_diagonal_tidak_valid = 0
    for face in faces:
        points = vertices[face]
        centered = points - points.mean(axis=0)
        try:
            _, singular, basis = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            silang += 1
            tidak_planar += 1
            triangulasi_diagonal_tidak_valid += 1
            deviasi_maksimum = float("inf")
            continue
        if len(singular) < 3:
            continue
        projected = centered @ basis[:2].T
        scale = float(np.max(np.linalg.norm(
            points[:, None, :] - points[None, :, :], axis=2)))
        if scale <= np.finfo(float).tiny or singular[1] == 0:
            continue  # degenerasi luas ditangani oleh audit luas muka.
        tol_2d = max(scale * scale * 1e-12, np.finfo(float).tiny)
        tol_linear = max(scale * 1e-12, np.finfo(float).tiny)
        if (_segmen_berpotongan_2d(projected[0], projected[1], projected[2], projected[3], tol_2d, tol_linear) or
            _segmen_berpotongan_2d(projected[1], projected[2], projected[3], projected[0], tol_2d, tol_linear)):
            silang += 1
        # Konsumen mesh menggunakan diagonal 0-2 untuk membagi quad menjadi
        # (0,1,2) dan (0,2,3). Pada quad cekung, diagonal ini dapat berada di
        # luar poligon sehingga salah satu segitiga terbalik terhadap bidang.
        # Deteksi dengan luas bertanda pada proyeksi bidang; bukan sekadar
        # membandingkan luas absolut yang dapat menyembunyikan overlap.
        area_a = _orientasi_2d(projected[0], projected[1], projected[2])
        area_b = _orientasi_2d(projected[0], projected[2], projected[3])
        # Diagonal 0-2 hanya menghasilkan triangulasi yang dapat dipakai
        # bila kedua segitiga memiliki luas bertanda yang tidak degenerat
        # dan orientasi yang sama. Orientasi berlawanan berarti terlipat;
        # luas mendekati nol berarti salah satu segitiga runtuh menjadi garis.
        # Kasus kedua penting: jumlah luas absolut quad masih dapat besar
        # karena segitiga satunya sehat, sehingga audit luas muka keseluruhan
        # tidak cukup untuk menangkapnya.
        if (abs(area_a) <= tol_2d or abs(area_b) <= tol_2d or
                ((area_a > 0.0) != (area_b > 0.0))):
            triangulasi_diagonal_tidak_valid += 1
        residual = float(np.max(np.abs(centered @ basis[2]))) / scale
        deviasi_maksimum = max(deviasi_maksimum, residual)
        if residual > toleransi_planar:
            tidak_planar += 1
    return silang, tidak_planar, deviasi_maksimum, triangulasi_diagonal_tidak_valid


def audit_mesh(vertices, faces, edge_use_counts=None, views=None, min_faces=20, require_views=True):
    raw_vertices = _pastikan_array_numerik_real(vertices, "vertices")
    v = np.asarray(raw_vertices, dtype=float)
    raw_faces = _pastikan_array_numerik_real(faces, "faces")
    views = list(views or [])
    errors, warnings = [], []
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError("vertices harus berupa array Nx3 yang tidak kosong.")
    if raw_faces.ndim != 2 or raw_faces.shape[1] not in (3, 4) or len(raw_faces) == 0:
        raise ValueError("faces harus berupa array Mx3 atau Mx4 yang tidak kosong.")
    if np.issubdtype(raw_faces.dtype, np.floating):
        if (not np.isfinite(raw_faces).all() or
                not np.equal(raw_faces, np.floor(raw_faces)).all()):
            raise ValueError("faces harus berisi indeks integer; konversi pecahan tidak diizinkan.")
    # Periksa rentang pada dtype asal sebelum cast ke int64. Cast lebih awal
    # dapat overflow pada integer unsigned yang sangat besar dan mengubah nilai
    # indeks menjadi angka negatif/angka kecil yang tidak merepresentasikan
    # input sumber. Pada jalur invalid, pertahankan array asal hanya untuk
    # menghitung jumlah face; jangan gunakan indeksnya untuk mengakses vertex.
    index_out_of_range = bool(np.any(raw_faces < 0) or np.any(raw_faces >= len(v)))
    f = raw_faces if index_out_of_range else raw_faces.astype(np.int64, copy=False)
    finite = bool(np.isfinite(v).all())
    if not finite:
        errors.append("verteks_non_finite")
    # Operasi geometri di bawah (cross product, luas, SVD, dan kuadrat skala)
    # menggunakan float64. Norma cross-product dapat mengkuadratkan besaran
    # berorde skala^2 (sehingga intermediate berorde skala^4). Koordinat yang
    # finite belum tentu aman; batasi skala sebelum operasi geometri agar
    # perhitungan luas/SVD tidak overflow secara diam-diam.
    batas_skala_aman = float(np.sqrt(np.sqrt(np.finfo(np.float64).max)) / 16.0)
    skala_koordinat = float(np.max(np.abs(v))) if finite else 0.0
    rentang_geometri_aman = finite and skala_koordinat <= batas_skala_aman
    if finite and not rentang_geometri_aman:
        errors.append("skala_koordinat_di_luar_rentang_numerik")
    if index_out_of_range:
        errors.append("indeks_face_di_luar_rentang")
        repeated, unreferenced, duplicate_faces, components = np.array([]), None, None, None
        degenerate_faces = None
        zero_length_edges = None
        quad_self_intersections = None
        quad_nonplanar_faces, quad_max_planarity_deviation = None, None
        quad_bad_diagonal = None
        sisi_otomatis, sisi_batas, sisi_nonmanifold, winding_salah = None, None, None, None
    else:
        repeated, unreferenced, duplicate_faces, components = _topologi_dasar(v, f)
        sisi_otomatis, sisi_batas, sisi_nonmanifold, winding_salah = _audit_sisi_muka(f)
        if rentang_geometri_aman:
            (quad_self_intersections, quad_nonplanar_faces,
             quad_max_planarity_deviation, quad_bad_diagonal) = _audit_geometri_quad(v, f)
        else:
            quad_self_intersections = quad_nonplanar_faces = None
            quad_max_planarity_deviation = quad_bad_diagonal = None
        if quad_self_intersections:
            warnings.append("quad_self_intersecting")
        if quad_nonplanar_faces:
            warnings.append("quad_non_planar")
        if quad_bad_diagonal:
            warnings.append("quad_triangulasi_diagonal_tidak_valid")
        zero_length_edges = None
        if rentang_geometri_aman:
            # Sisi dengan indeks berbeda tetapi koordinat berimpit dapat lolos
            # dari pemeriksaan indeks/topologi. Gunakan toleransi relatif skala
            # bounding box agar hasil stabil untuk model kecil maupun besar.
            unique_edges = set()
            for face in f:
                row = [int(x) for x in face]
                for a, b in zip(row, row[1:] + row[:1]):
                    unique_edges.add((min(a, b), max(a, b)))
            diagonal = float(np.linalg.norm(np.ptp(v, axis=0)))
            tolerance = max(diagonal * 1e-12, np.finfo(float).tiny)
            zero_length_edges = int(sum(
                1 for a, b in unique_edges
                if float(np.linalg.norm(v[a] - v[b])) <= tolerance
            ))
            if zero_length_edges:
                warnings.append("sisi_geometris_panjang_nol")
        if repeated.any():
            warnings.append("face_memiliki_verteks_berulang")
        if duplicate_faces:
            warnings.append("face_duplikat")
        if unreferenced:
            warnings.append("verteks_tidak_dipakai")
        if components > 1:
            warnings.append("mesh_memiliki_komponen_terpisah")
        if sisi_batas:
            warnings.append("mesh_memiliki_sisi_batas")
        if sisi_nonmanifold:
            warnings.append("mesh_memiliki_sisi_nonmanifold")
        if winding_salah:
            warnings.append("orientasi_muka_tidak_konsisten")
        if rentang_geometri_aman:
            tri = f[:, :3]
            a = v[tri[:, 1]] - v[tri[:, 0]]
            b = v[tri[:, 2]] - v[tri[:, 0]]
            area2 = np.linalg.norm(np.cross(a, b), axis=1)
            if f.shape[1] == 4:
                tri2 = f[:, [0, 2, 3]]
                c = v[tri2[:, 1]] - v[tri2[:, 0]]
                d = v[tri2[:, 2]] - v[tri2[:, 0]]
                area2 += np.linalg.norm(np.cross(c, d), axis=1)
            # Area silang berdimensi panjang^2: gunakan ambang relatif terhadap
            # diagonal bounding box, bukan konstanta absolut yang bergantung
            # pada satuan (meter, milimeter, atau skala hasil rekonstruksi).
            diagonal_area = float(np.linalg.norm(np.ptp(v, axis=0)))
            area_tolerance = max(diagonal_area * diagonal_area * 1e-12,
                                 np.finfo(float).tiny)
            degenerate_faces = int(np.count_nonzero(area2 <= area_tolerance))
            if degenerate_faces:
                warnings.append("face_area_degenerat")
        else:
            degenerate_faces = None
        if len(f) < min_faces:
            warnings.append("jumlah_face_sangat_rendah")
    bounds = np.ptp(v, axis=0) if rentang_geometri_aman else None
    if rentang_geometri_aman:
        diagonal = float(np.linalg.norm(bounds))
        dimension_tolerance = max(diagonal * 1e-12, np.finfo(float).tiny)
    else:
        dimension_tolerance = 0.0
    if bounds is not None and np.any(bounds <= dimension_tolerance):
        warnings.append("dimensi_mesh_degenerat")
    missing = [x for x in VIEWS if x not in views] if require_views else []
    if missing:
        warnings.append("tampilan_referensi_tidak_lengkap")
    closed = None
    if sisi_otomatis is not None:
        closed = bool(len(sisi_otomatis) and sisi_batas == 0 and sisi_nonmanifold == 0)
    external_edge_counts_match = None
    if edge_use_counts is not None:
        raw_counts = _pastikan_array_numerik_real(edge_use_counts, "edge_use_counts")
        if raw_counts.ndim != 1:
            raise ValueError("edge_use_counts harus berupa deret hitungan integer.")
        if np.issubdtype(raw_counts.dtype, np.floating) and (
                not np.isfinite(raw_counts).all() or
                not np.equal(raw_counts, np.floor(raw_counts)).all()):
            raise ValueError("edge_use_counts harus berupa deret hitungan integer.")
        # Validasi batas int64 pada dtype asal sebelum cast. Tanpa guard ini,
        # uint64 yang sangat besar dapat wrap menjadi nilai negatif/kecil.
        if np.any(raw_counts < 0):
            raise ValueError("edge_use_counts tidak boleh negatif.")
        batas_int64 = np.iinfo(np.int64).max
        if np.issubdtype(raw_counts.dtype, np.floating):
            # float64 membulatkan INT64_MAX menjadi 2**63; gunakan batas atas
            # eksklusif yang dapat direpresentasikan secara tepat.
            di_luar_rentang = np.any(raw_counts >= float(2**63))
        else:
            di_luar_rentang = np.any(raw_counts > batas_int64)
        if di_luar_rentang:
            raise ValueError("edge_use_counts melebihi rentang int64 yang didukung.")
        counts = raw_counts.astype(np.int64, copy=False)
        # Data eksternal hanya menjadi pemeriksaan silang. Status tertutup harus
        # berasal dari insidensi sisi yang dihitung langsung dari faces, bukan
        # dari deret angka yang tidak terikat pada identitas sisi mesh.
        if sisi_otomatis is not None:
            external_edge_counts_match = bool(
                len(counts) == len(sisi_otomatis) and
                np.array_equal(np.sort(counts), np.sort(sisi_otomatis))
            )
            if not external_edge_counts_match:
                warnings.append("edge_use_counts_tidak_cocok_dengan_faces")
    if closed is False:
        warnings.append("mesh_tidak_tertutup_manifold_sederhana")
    status = "invalid" if errors else ("review" if warnings else "structurally_valid")
    return {
        "status": status, "errors": errors, "warnings": warnings,
        "finite_vertices": finite, "geometric_range_safe": bool(rentang_geometri_aman),
        "vertex_count": int(len(v)),
        "face_count": int(len(f)),
        "bounds": [float(x) for x in bounds] if bounds is not None else None,
        "closed_by_edge_count": closed, "views_present": views,
        "views_missing": missing,
        "topology": {
            "repeated_index_faces": int(repeated.sum()) if len(repeated) else None,
            "degenerate_area_faces": degenerate_faces,
            "duplicate_faces": duplicate_faces,
            "unreferenced_vertices": unreferenced,
            "connected_components": components,
            "boundary_edges": sisi_batas,
            "nonmanifold_edges": sisi_nonmanifold,
            "inconsistent_winding_edges": winding_salah,
            "edge_count": int(len(sisi_otomatis)) if sisi_otomatis is not None else None,
            "zero_length_edges": zero_length_edges,
            "external_edge_counts_match": external_edge_counts_match,
            "self_intersecting_quad_faces": quad_self_intersections,
            "non_planar_quad_faces": quad_nonplanar_faces,
            "max_quad_planarity_deviation": quad_max_planarity_deviation,
            "invalid_quad_02_diagonal_faces": quad_bad_diagonal,
        },
        "scope": "audit struktur dan topologi dasar mesh; bukan validasi anatomi atau similarity"
    }


def orientasikan_muka(vertices, faces):
    """Koreksi arah muka secara konservatif; geometri/indeks verteks tidak berubah.

    Menolak input non-manifold atau constraint konflik. Komponen tertutup
    diorientasikan ke luar dengan volume bertanda; komponen terbuka hanya
    dibuat konsisten secara lokal karena arah luarnya tidak dapat dipastikan.
    """
    raw_vertices = _pastikan_array_numerik_real(vertices, "vertices")
    v = np.asarray(raw_vertices, dtype=float)
    raw = _pastikan_array_numerik_real(faces, "faces")
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 finite dan tidak kosong.")
    if raw.ndim != 2 or raw.shape[1] not in (3, 4) or len(raw) == 0:
        raise ValueError("faces harus berupa array Mx3 atau Mx4 yang tidak kosong.")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
            raise ValueError("indeks faces harus bilangan bulat.")
    # Periksa rentang sebelum cast agar uint64 besar tidak overflow menjadi
    # indeks kecil/negatif yang tampak valid setelah konversi ke int64.
    if np.any(raw < 0) or np.any(raw >= len(v)):
        raise ValueError("indeks face di luar rentang verteks.")
    if np.any(raw > np.iinfo(np.int64).max):
        raise ValueError("indeks face melebihi rentang int64 yang didukung.")
    f = raw.astype(np.int64, copy=True)
    if any(len(set(row.tolist())) != len(row) for row in f):
        raise ValueError("muka dengan verteks berulang tidak dapat diperbaiki secara aman.")

    # Setiap sisi menyimpan (nomor muka, arah relatif terhadap key terurut).
    uses = {}
    for fi, face in enumerate(f):
        row = [int(x) for x in face]
        for a, b in zip(row, row[1:] + row[:1]):
            key = (min(a, b), max(a, b))
            direction = 1 if (a, b) == key else -1
            uses.setdefault(key, []).append((fi, direction))
    if any(len(items) > 2 for items in uses.values()):
        raise ValueError("mesh memiliki sisi non-manifold; orientasi otomatis dibatalkan.")

    adjacency = [[] for _ in range(len(f))]
    for items in uses.values():
        if len(items) == 2:
            (a, da), (b, db) = items
            # Sesudah flip, arah harus berlawanan.
            parity = 1 if da == db else 0
            adjacency[a].append((b, parity))
            adjacency[b].append((a, parity))

    flips = [None] * len(f)
    components = []
    for seed in range(len(f)):
        if flips[seed] is not None:
            continue
        flips[seed] = 0
        stack, comp = [seed], []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt, parity in adjacency[cur]:
                wanted = flips[cur] ^ parity
                if flips[nxt] is None:
                    flips[nxt] = wanted
                    stack.append(nxt)
                elif flips[nxt] != wanted:
                    raise ValueError("constraint orientasi konflik; mesh tidak dapat diorientasikan secara konsisten.")
        components.append(comp)

    result = f.copy()
    for i, flip in enumerate(flips):
        if flip:
            result[i] = result[i, ::-1]

    closed_components = 0
    outward_components = 0
    for comp in components:
        comp_set = set(comp)
        component_edges = [items for items in uses.values()
                           if any(fi in comp_set for fi, _ in items)]
        closed = bool(component_edges) and all(len(items) == 2 for items in component_edges)
        if closed:
            closed_components += 1
            vol6 = 0.0
            for fi in comp:
                face = result[fi]
                # Fan triangulation berlaku untuk segitiga dan quad planar/nonplanar.
                p0 = v[face[0]]
                for j in range(1, len(face) - 1):
                    vol6 += float(np.dot(p0, np.cross(v[face[j]], v[face[j + 1]])))
            if vol6 < 0:
                result[comp] = result[comp, ::-1]
            outward_components += 1

    # Verifikasi ulang sisi bersama sesudah koreksi.
    _, boundary, nonmanifold, winding = _audit_sisi_muka(result)
    return {
        "faces": result.tolist(),
        "changed_faces": int(np.count_nonzero(np.any(result != f, axis=1))),
        "components": len(components),
        "closed_components": closed_components,
        "open_components": len(components) - closed_components,
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "inconsistent_winding_edges": winding,
        "safe_to_apply": bool(nonmanifold == 0 and winding == 0),
        "outward_orientation_guaranteed": bool(closed_components == len(components)),
        "note": "Komponen terbuka hanya konsisten lokal; arah luar tidak dapat dipastikan dari topologi saja."
    }


def bersihkan_muka_konservatif(vertices, faces, toleransi_luas=1e-12):
    """Buat salinan mesh dengan membuang muka duplikat/degenerat secara konservatif.

    Tidak menggabungkan verteks, tidak mengubah koordinat, dan tidak mengisi lubang.
    Muka pertama dari setiap duplikasi dipertahankan. Muka dengan indeks berulang
    atau luas terlalu kecil dibuang dan dicatat agar keputusan dapat diaudit.
    """
    v = np.asarray(vertices, dtype=float)
    raw = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 finite dan tidak kosong.")
    if raw.ndim != 2 or raw.shape[1] not in (3, 4) or len(raw) == 0:
        raise ValueError("faces harus berupa array Mx3 atau Mx4 yang tidak kosong.")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
            raise ValueError("indeks faces harus bilangan bulat.")
    # Periksa rentang sebelum cast agar uint64 besar tidak overflow menjadi
    # indeks kecil/negatif yang tampak valid setelah konversi ke int64.
    if np.any(raw < 0) or np.any(raw >= len(v)):
        raise ValueError("indeks face di luar rentang verteks.")
    if np.any(raw > np.iinfo(np.int64).max):
        raise ValueError("indeks face melebihi rentang int64 yang didukung.")
    f = raw.astype(np.int64, copy=True)
    if not np.isfinite(toleransi_luas) or toleransi_luas < 0:
        raise ValueError("toleransi_luas harus finite dan tidak negatif.")

    keep, removed_repeated, removed_area, removed_duplicate = [], [], [], []
    seen = set()
    for i, face in enumerate(f):
        row = face.tolist()
        if len(set(row)) != len(row):
            removed_repeated.append(i)
            continue
        key = tuple(sorted(row))
        if key in seen:
            removed_duplicate.append(i)
            continue
        seen.add(key)
        # Triangulasi kipas untuk mengukur luas segitiga/quad.
        p0 = v[row[0]]
        area = 0.0
        for j in range(1, len(row) - 1):
            area += 0.5 * float(np.linalg.norm(np.cross(v[row[j]] - p0, v[row[j + 1]] - p0)))
        if not np.isfinite(area) or area <= toleransi_luas:
            removed_area.append(i)
            continue
        keep.append(i)

    cleaned = f[keep].copy()
    return {
        "faces": cleaned.tolist(),
        "kept_face_indices": keep,
        "removed_repeated_index_faces": removed_repeated,
        "removed_degenerate_area_faces": removed_area,
        "removed_duplicate_faces": removed_duplicate,
        "original_face_count": int(len(f)),
        "remaining_face_count": int(len(cleaned)),
        "removed_face_count": int(len(f) - len(cleaned)),
        "vertices_unchanged": True,
        "safe_to_apply": bool(len(cleaned) > 0),
        "note": "Tidak melakukan vertex welding, hole filling, atau koreksi anatomi; periksa ulang boundary dan manifold setelah diterapkan."
    }


def usulkan_perbaikan_topologi(vertices, faces, toleransi_luas=1e-12, views=None):
    """Jalankan audit -> pembersihan konservatif -> orientasi -> audit ulang.

    Menghasilkan kandidat non-destruktif. Tidak mengubah input atau scene aktif.
    Kandidat hanya ditandai aman bila orientasi berhasil dan audit tidak invalid.
    Peringatan seperti boundary edge tetap ditampilkan; tidak ada hole filling.
    """
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    sebelum = audit_mesh(v, f, views=views)
    bersih = bersihkan_muka_konservatif(v, f, toleransi_luas=toleransi_luas)
    if bersih["remaining_face_count"] == 0:
        return {
            "status": "tidak_ada_muka_tersisa", "safe_to_apply": False,
            "faces": [], "audit_before": sebelum, "audit_after": None,
            "cleanup": bersih, "orientation": None,
            "note": "Semua muka tersaring; kandidat tidak boleh diterapkan.",
        }

    kandidat = np.asarray(bersih["faces"], dtype=np.int64)
    try:
        orientasi = orientasikan_muka(v, kandidat)
        kandidat = np.asarray(orientasi["faces"], dtype=np.int64)
        orientasi_ok = bool(orientasi["safe_to_apply"])
        orientasi_error = None
    except ValueError as exc:
        orientasi = None
        orientasi_ok = False
        orientasi_error = str(exc)

    sesudah = audit_mesh(v, kandidat, views=views)
    aman = bool(orientasi_ok and sesudah["status"] != "invalid")
    return {
        "status": "kandidat_perlu_ditinjau" if not aman else (
            "kandidat_dengan_peringatan" if sesudah["warnings"] else "kandidat_bersih"
        ),
        "safe_to_apply": aman,
        "faces": kandidat.tolist(),
        "audit_before": sebelum,
        "audit_after": sesudah,
        "cleanup": bersih,
        "orientation": orientasi,
        "orientation_error": orientasi_error,
        "vertices_unchanged": True,
        "original_faces_unchanged": True,
        "note": "Ini kandidat perbaikan, bukan penerapan otomatis. Tinjau boundary, komponen, dan anatomi sebelum mengganti mesh aktif.",
    }
