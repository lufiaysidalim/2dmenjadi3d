"""Rekonstruksi visual-hull voxel sederhana dari enam siluet ortografis.

Input wajib berupa enam mask biner yang sudah dipotong, diskalakan, dan
 disejajarkan ke bingkai objek yang sama. Modul ini tidak melakukan kalibrasi
 kamera, segmentasi semantik, ataupun inferensi anatomi.
"""
import numpy as np
import registrasi_tampilan

VIEWS = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")


def _mask01(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or min(a.shape) < 2:
        raise ValueError(f"Mask {name} harus berupa array 2D minimal 2x2.")
    if not np.isfinite(a).all():
        raise ValueError(f"Mask {name} mengandung nilai non-finite.")
    m = a > 0
    if not m.any():
        raise ValueError(f"Mask {name} kosong.")
    return m


def _ambil(mask, u, v):
    h, w = mask.shape
    x = np.clip(np.rint(u * (w - 1)).astype(np.int64), 0, w - 1)
    y = np.clip(np.rint((1.0 - v) * (h - 1)).astype(np.int64), 0, h - 1)
    return mask[y, x]


def haluskan_mesh(vertices, faces, iterasi=5, lam=0.33, mu=-0.34, kunci_batas=True):
    """Taubin smoothing; mengembalikan salinan dan dapat mengunci tepi terbuka."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 yang finite.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("faces harus berupa array segitiga Mx3.")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces memiliki indeks di luar rentang vertices.")
    n_iter = int(iterasi)
    if n_iter < 0 or n_iter > 50:
        raise ValueError("iterasi harus antara 0 dan 50.")
    if not (0.0 < float(lam) < 1.0 and -1.0 < float(mu) < 0.0):
        raise ValueError("Parameter Taubin tidak valid.")
    if n_iter == 0 or len(v) == 0 or len(f) == 0:
        return v.copy().tolist()

    tetangga = [set() for _ in range(len(v))]
    for a, b, c in f:
        tetangga[a].update((int(b), int(c)))
        tetangga[b].update((int(a), int(c)))
        tetangga[c].update((int(a), int(b)))
    # Vertex pada boundary mesh dikunci agar smoothing tidak menarik tepi terbuka.
    hitung_sisi = {}
    for a, b, c in f:
        for u, w in ((a, b), (b, c), (c, a)):
            key = (int(min(u, w)), int(max(u, w)))
            hitung_sisi[key] = hitung_sisi.get(key, 0) + 1
    batas = set()
    if kunci_batas:
        for (u, w), jumlah in hitung_sisi.items():
            if jumlah == 1:
                batas.update((u, w))
    terkunci = np.zeros(len(v), dtype=bool)
    if batas:
        terkunci[list(batas)] = True

    def langkah(pos, faktor):
        baru = pos.copy()
        for i, ns in enumerate(tetangga):
            if ns and not terkunci[i]:
                idx = np.fromiter(ns, dtype=np.int64)
                baru[i] = pos[i] + faktor * (pos[idx].mean(axis=0) - pos[i])
        return baru

    hasil = v.copy()
    for _ in range(n_iter):
        hasil = langkah(hasil, float(lam))
        hasil = langkah(hasil, float(mu))
    if not np.isfinite(hasil).all():
        raise ValueError("Penghalusan menghasilkan koordinat tidak finite.")
    return hasil.tolist()



def ringkasan_kualitas_mesh(vertices, faces, toleransi_luas=1e-12):
    """Ringkasan kualitas topologi dasar untuk memeriksa kandidat smoothing."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 yang finite.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("faces harus berupa array segitiga Mx3.")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces memiliki indeks di luar rentang vertices.")
    if len(f):
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        luas2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        degenerat = int(np.count_nonzero(luas2 <= 2.0 * float(toleransi_luas)))
    else:
        degenerat = 0
    sisi = {}
    for a, b, c in f:
        for u, w in ((a, b), (b, c), (c, a)):
            key = (int(min(u, w)), int(max(u, w)))
            sisi[key] = sisi.get(key, 0) + 1
    return {
        "vertex_count": int(len(v)),
        "face_count": int(len(f)),
        "degenerate_faces": degenerat,
        "boundary_edges": int(sum(n == 1 for n in sisi.values())),
        "nonmanifold_edges": int(sum(n > 2 for n in sisi.values())),
    }




def audit_topologi_mesh(vertices, faces):
    """Audit topologi permukaan segitiga tanpa mengubah geometri.

    Memeriksa edge incidence, konsistensi winding lokal, komponen terhubung,
    karakteristik Euler, dan volume bertanda. Bukan perbaikan otomatis.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 finite.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("faces harus berupa array segitiga Mx3.")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces memiliki indeks di luar rentang vertices.")
    edge_uses = {}
    adjacency = [set() for _ in range(len(v))]
    for tri in f:
        a, b, c = map(int, tri)
        if len({a, b, c}) != 3:
            continue
        for u, w in ((a, b), (b, c), (c, a)):
            key = (min(u, w), max(u, w))
            direction = 1 if (u, w) == key else -1
            edge_uses.setdefault(key, []).append(direction)
            adjacency[u].add(w)
            adjacency[w].add(u)
    boundary = sum(len(uses) == 1 for uses in edge_uses.values())
    nonmanifold = sum(len(uses) > 2 for uses in edge_uses.values())
    winding_conflicts = sum(
        len(uses) == 2 and uses[0] == uses[1]
        for uses in edge_uses.values()
    )
    seen, components = set(), []
    for start in range(len(v)):
        if start in seen or not adjacency[start]:
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adjacency[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(component)
    used_vertices = len(seen)
    euler = used_vertices - len(edge_uses) + len(f)
    signed_volume = 0.0
    if len(f):
        tri = v[f]
        signed_volume = float(np.einsum(
            "ij,ij->i", tri[:, 0],
            np.cross(tri[:, 1], tri[:, 2])
        ).sum() / 6.0)
    quality = ringkasan_kualitas_mesh(v, f)
    closed_manifold = bool(
        len(f) > 0 and boundary == 0 and nonmanifold == 0
        and quality["degenerate_faces"] == 0
    )
    issues = []
    if boundary:
        issues.append("permukaan memiliki boundary edges")
    if nonmanifold:
        issues.append("terdapat non-manifold edges")
    if winding_conflicts:
        issues.append("orientasi muka tidak konsisten pada edge bersama")
    if len(components) > 1:
        issues.append("mesh terdiri dari beberapa komponen terhubung")
    if quality["degenerate_faces"]:
        issues.append("terdapat muka degenerat")
    return {
        "vertex_count": int(len(v)), "used_vertex_count": int(used_vertices),
        "face_count": int(len(f)), "edge_count": int(len(edge_uses)),
        "boundary_edges": int(boundary),
        "nonmanifold_edges": int(nonmanifold),
        "winding_conflicts": int(winding_conflicts),
        "connected_component_count": int(len(components)),
        "connected_component_vertex_counts": sorted(
            [len(c) for c in components], reverse=True
        ),
        "euler_characteristic": int(euler),
        "signed_volume": signed_volume,
        "closed_manifold_candidate": closed_manifold,
        "issues": issues,
        "automatic_repair": False,
        "note": "Audit topologi; bukan bukti geometri/anatomi benar.",
    }

def haluskan_mesh_tervalidasi(vertices, faces, iterasi=5, lam=0.33, mu=-0.34,
                               kunci_batas=True, batas_pergeseran=0.25):
    """Smoothing kandidat; menolak hasil bila degenerasi/topologi memburuk."""
    asli = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    sebelum = ringkasan_kualitas_mesh(asli, f)
    kandidat = np.asarray(haluskan_mesh(
        asli, f, iterasi=iterasi, lam=lam, mu=mu, kunci_batas=kunci_batas
    ), dtype=np.float64)
    sesudah = ringkasan_kualitas_mesh(kandidat, f)
    skala = float(np.linalg.norm(np.ptp(asli, axis=0))) if len(asli) else 0.0
    perpindahan = (np.linalg.norm(kandidat - asli, axis=1)
                   if len(asli) else np.zeros(0))
    max_perpindahan = float(perpindahan.max()) if len(perpindahan) else 0.0
    batas_abs = max(1e-12, skala * float(batas_pergeseran))
    alasan = []
    if sesudah["degenerate_faces"] > sebelum["degenerate_faces"]:
        alasan.append("jumlah muka degenerat meningkat")
    if sesudah["nonmanifold_edges"] > sebelum["nonmanifold_edges"]:
        alasan.append("jumlah sisi non-manifold meningkat")
    if max_perpindahan > batas_abs:
        alasan.append("perpindahan verteks melewati batas konservatif")
    diterima = not alasan
    hasil = kandidat if diterima else asli.copy()
    return {
        "vertices": hasil.tolist(),
        "accepted": bool(diterima),
        "status": "accepted" if diterima else "rejected_original_preserved",
        "reasons": alasan,
        "before": sebelum,
        "after": ringkasan_kualitas_mesh(hasil, f),
        "max_displacement": max_perpindahan,
        "displacement_limit": batas_abs,
        "boundary_vertices_locked": bool(kunci_batas),
    }


def hitung_normal_vertex(vertices, faces, toleransi=1e-15):
    """Hitung normal vertex berbobot luas dari orientasi muka segitiga.

    Vertex tanpa kontribusi muka diberi normal [0, 0, 0] dan ditandai
    melalui daftar indeks; fungsi tidak mengubah vertices/faces sumber.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 yang finite.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("faces harus berupa array segitiga Mx3.")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces memiliki indeks di luar rentang vertices.")
    normal = np.zeros((len(v), 3), dtype=np.float64)
    if len(f):
        silang = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for kolom in range(3):
            np.add.at(normal, f[:, kolom], silang)
    panjang = np.linalg.norm(normal, axis=1)
    valid = panjang > float(toleransi)
    normal[valid] /= panjang[valid, None]
    normal[~valid] = 0.0
    return {
        "normals": normal.tolist(),
        "zero_normal_vertices": np.flatnonzero(~valid).astype(int).tolist(),
        "vertex_count": int(len(v)),
        "valid_normal_count": int(np.count_nonzero(valid)),
        "method": "area_weighted_vertex_normals",
    }

def hitung_normal_muka(vertices, faces, toleransi=1e-15):
    """Hitung normal unit dan luas tiap muka segitiga; muka degenerat ditandai."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices harus berupa array Nx3 yang finite.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("faces harus berupa array segitiga Mx3.")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("faces memiliki indeks di luar rentang vertices.")
    silang = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
              if len(f) else np.zeros((0, 3), dtype=np.float64))
    panjang = np.linalg.norm(silang, axis=1)
    valid = panjang > float(toleransi)
    normal = np.zeros_like(silang)
    normal[valid] = silang[valid] / panjang[valid, None]
    return {
        "face_normals": normal.tolist(),
        "face_areas": (panjang * 0.5).tolist(),
        "degenerate_faces": np.flatnonzero(~valid).astype(int).tolist(),
        "face_count": int(len(f)),
        "valid_face_normal_count": int(np.count_nonzero(valid)),
        "method": "unit_face_normals_cross_product",
    }



def evaluasi_proyeksi_siluet(occupied, masks):
    """Bandingkan proyeksi volume hasil irisan dengan enam mask sumber.

    Metrik mengukur kesesuaian siluet pada resolusi grid, bukan anatomi.
    """
    occ = np.asarray(occupied, dtype=bool)
    if occ.ndim != 3 or len(set(occ.shape)) != 1 or occ.shape[0] < 2:
        raise ValueError("occupied harus berupa grid kubik 3D.")
    if not isinstance(masks, dict) or any(k not in masks for k in VIEWS):
        raise ValueError("Enam mask sumber wajib tersedia.")
    mm = {k: _mask01(masks[k], k) for k in VIEWS}
    n = occ.shape[0]
    q = (np.arange(n, dtype=float) + 0.5) / n
    a, b = np.meshgrid(q, q, indexing="ij")
    front = occ.any(axis=1)
    side = occ.any(axis=0)
    top = occ.any(axis=2)
    projected = {
        "depan": front, "belakang": front[::-1, :],
        "kiri": side, "kanan": side[::-1, :],
        "atas": top[:, ::-1], "bawah": top,
    }
    sampled = {
        "depan": _ambil(mm["depan"], a, b),
        "belakang": _ambil(mm["belakang"], 1.0-a, b),
        "kiri": _ambil(mm["kiri"], a, b),
        "kanan": _ambil(mm["kanan"], 1.0-a, b),
        "atas": _ambil(mm["atas"], a, 1.0-b),
        "bawah": _ambil(mm["bawah"], a, b),
    }
    per_view = {}
    for view in VIEWS:
        pred, ref = projected[view], sampled[view]
        inter = int(np.count_nonzero(pred & ref))
        pn, rn = int(pred.sum()), int(ref.sum())
        union = pn + rn - inter
        fp = pn - inter
        fn = rn - inter
        dice_den = pn + rn
        precision = inter / pn if pn else (1.0 if rn == 0 else 0.0)
        recall = inter / rn if rn else (1.0 if pn == 0 else 0.0)
        # Peta lokasi mismatch 2D membantu pengguna menemukan area yang perlu
        # diperiksa. Ini tetap peta proyeksi, bukan koordinat anatomi/voxel unik.
        def region(mask):
            yy, xx = np.where(mask)
            if not len(xx):
                return None
            return {
                "x_min": round(float(xx.min() / max(1, mask.shape[1] - 1)), 6),
                "x_max": round(float(xx.max() / max(1, mask.shape[1] - 1)), 6),
                "y_min": round(float(yy.min() / max(1, mask.shape[0] - 1)), 6),
                "y_max": round(float(yy.max() / max(1, mask.shape[0] - 1)), 6),
                "pixel_bounds": [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())],
            }
        def grid_counts(mask, bins=4):
            # Divide the projected image into a stable 4x4 diagnostic grid.
            h, w = mask.shape
            rows = np.array_split(np.arange(h), bins)
            cols = np.array_split(np.arange(w), bins)
            return [[int(mask[np.ix_(r, c)].sum()) for c in cols] for r in rows]
        fp_mask = pred & ~ref
        fn_mask = ref & ~pred
        per_view[view] = {
            "error_regions": {
                "false_positive": region(fp_mask),
                "false_negative": region(fn_mask),
                "grid_bins": 4,
                "false_positive_grid": grid_counts(fp_mask),
                "false_negative_grid": grid_counts(fn_mask),
                "coordinate_note": "Koordinat ternormalisasi pada bidang proyeksi; bukan lokasi voxel unik atau petunjuk deformasi mesh.",
            },
            "iou": round(inter / union if union else 1.0, 6),
            "dice": round((2 * inter) / dice_den if dice_den else 1.0, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "false_positive_pixels": int(fp),
            "false_negative_pixels": int(fn),
            "intersection_pixels": inter, "projected_pixels": pn,
            "reference_pixels": rn,
            "mismatch_pixels": int(fp + fn),
        }
    scores = [per_view[k]["iou"] for k in VIEWS]
    dice_scores = [per_view[k]["dice"] for k in VIEWS]
    precision_scores = [per_view[k]["precision"] for k in VIEWS]
    recall_scores = [per_view[k]["recall"] for k in VIEWS]
    worst = min(VIEWS, key=lambda k: per_view[k]["iou"])
    return {
        "method": "six_view_orthographic_silhouette_reprojection",
        "per_view": per_view, "mean_iou": round(float(np.mean(scores)), 6),
        "minimum_iou": round(float(min(scores)), 6),
        "mean_dice": round(float(np.mean(dice_scores)), 6),
        "mean_precision": round(float(np.mean(precision_scores)), 6),
        "mean_recall": round(float(np.mean(recall_scores)), 6),
        "total_false_positive_pixels": int(sum(per_view[k]["false_positive_pixels"] for k in VIEWS)),
        "total_false_negative_pixels": int(sum(per_view[k]["false_negative_pixels"] for k in VIEWS)),
        "worst_view": worst,
        "views_evaluated": list(VIEWS),
        "interpretation": "Metrik siluet pada resolusi grid; bukan bukti ketepatan anatomi atau detail permukaan.",
    }


def audit_konsistensi_mask_enam_tampilan(masks, toleransi=0.15):
    """Audit indikasi beda skala/bingkai enam mask tanpa mengubah sumber."""
    if not isinstance(masks, dict) or set(masks) != set(VIEWS):
        raise ValueError("Audit membutuhkan tepat enam mask tampilan.")
    tol=float(toleransi)
    if not np.isfinite(tol) or tol < 0 or tol > 1:
        raise ValueError("toleransi harus antara 0 dan 1.")
    mm={k:_mask01(masks[k],k) for k in VIEWS}
    def box(mask):
        ys,xs=np.where(mask); h,w=mask.shape
        x0,x1=int(xs.min()),int(xs.max()); y0,y1=int(ys.min()),int(ys.max())
        return {"width":(x1-x0+1)/w,"height":(y1-y0+1)/h,
                "center_x":((x0+x1)/2)/(w-1),"center_y":((y0+y1)/2)/(h-1),
                "x_min":x0/(w-1),"x_max":x1/(w-1),
                "y_min":y0/(h-1),"y_max":y1/(h-1)}
    boxes={k:{a:round(float(b),6) for a,b in box(mm[k]).items()} for k in VIEWS}
    axes={
      "lebar_objek":{"depan":boxes['depan']['width'],"belakang":boxes['belakang']['width'],"atas":boxes['atas']['width'],"bawah":boxes['bawah']['width']},
      "tinggi_objek":{"depan":boxes['depan']['height'],"belakang":boxes['belakang']['height'],"kiri":boxes['kiri']['height'],"kanan":boxes['kanan']['height']},
      "kedalaman_objek":{"kiri":boxes['kiri']['width'],"kanan":boxes['kanan']['width'],"atas":boxes['atas']['height'],"bawah":boxes['bawah']['height']}}
    checks={}; warnings=[]
    for axis,vals in axes.items():
        vv=list(vals.values()); mean=float(np.mean(vv)); spread=(max(vv)-min(vv))/mean if mean else 0.0
        ok=spread<=tol; checks[axis]={"measurements":vals,"mean_extent":round(mean,6),"relative_spread":round(spread,6),"consistent":bool(ok)}
        if not ok: warnings.append(f"ketidaksesuaian skala pada sumbu {axis}")

    # Bandingkan posisi pusat objek setelah mengubah orientasi setiap view
    # ke sistem koordinat dunia yang sama. Ini mendeteksi translasi yang
    # tidak tertangkap oleh pemeriksaan ukuran bounding-box sebelumnya.
    centers = {
        "X": {"depan": boxes["depan"]["center_x"],
              "belakang": 1.0-boxes["belakang"]["center_x"],
              "atas": boxes["atas"]["center_x"],
              "bawah": boxes["bawah"]["center_x"]},
        "Y": {"kiri": boxes["kiri"]["center_x"],
              "kanan": 1.0-boxes["kanan"]["center_x"],
              "atas": boxes["atas"]["center_y"],
              "bawah": 1.0-boxes["bawah"]["center_y"]},
        "Z": {"depan": 1.0-boxes["depan"]["center_y"],
              "belakang": 1.0-boxes["belakang"]["center_y"],
              "kiri": 1.0-boxes["kiri"]["center_y"],
              "kanan": 1.0-boxes["kanan"]["center_y"]},
    }
    center_checks = {}
    for axis, vals in centers.items():
        vv = list(vals.values())
        spread = max(vv)-min(vv)
        ok = spread <= tol
        center_checks[axis] = {"measurements": vals,
                               "absolute_spread": round(float(spread), 6),
                               "consistent": bool(ok)}
        if not ok:
            warnings.append(f"pergeseran pusat objek pada sumbu {axis}")
    return {"status":"consistent" if not warnings else "review_required",
            "tolerance":tol,"bounding_boxes":boxes,"axis_consistency":checks,
            "center_consistency":center_checks,"warnings":warnings,
            "automatic_correction":False,
            "interpretation":"Audit diagnostik skala dan posisi pusat; tidak melakukan registrasi kamera atau koreksi mask."}


def audit_mask_tepi_enam_tampilan(masks, margin_piksel=1):
    """Deteksi mask yang menyentuh tepi bingkai dan berisiko terpotong."""
    if not isinstance(masks, dict) or set(masks) != set(VIEWS):
        raise ValueError("Audit membutuhkan tepat enam mask tampilan.")
    margin=int(margin_piksel)
    if margin < 0 or margin > 20:
        raise ValueError("margin_piksel harus antara 0 dan 20.")
    per_view={}
    warnings=[]
    for view in VIEWS:
        m=_mask01(masks[view], view)
        h,w=m.shape
        band=min(margin+1, h, w)
        edges={
            "atas": bool(m[:band,:].any()),
            "bawah": bool(m[h-band:,:].any()),
            "kiri": bool(m[:,:band].any()),
            "kanan": bool(m[:,w-band:].any()),
        }
        touched=[edge for edge,hit in edges.items() if hit]
        status="possible_crop" if touched else "clear_margin"
        if touched:
            warnings.append({"view":view,"edges":touched})
        per_view[view]={"status":status,"touching_edges":touched,
                        "foreground_pixels":int(m.sum()),
                        "image_pixels":int(h*w),
                        "foreground_ratio":round(float(m.mean()),6)}
    return {"status":"review_required" if warnings else "clear",
            "margin_pixels":margin,"per_view":per_view,"warnings":warnings,
            "automatic_correction":False,
            "interpretation":"Sentuhan tepi dapat menandakan objek terpotong, tetapi juga dapat terjadi pada objek yang memang memenuhi bingkai."}


def audit_komponen_mask_enam_tampilan(masks, minimum_komponen=2):
    """Audit fragmentasi mask dengan connected-components 4-neighbour."""
    if not isinstance(masks, dict) or set(masks) != set(VIEWS):
        raise ValueError("Audit membutuhkan tepat enam mask tampilan.")
    minimum = int(minimum_komponen)
    if minimum < 1:
        raise ValueError("minimum_komponen harus minimal 1.")
    per_view, warnings = {}, []
    for view in VIEWS:
        mask = _mask01(masks[view], view)
        h, w = mask.shape
        seen = np.zeros((h, w), dtype=bool)
        sizes = []
        for y, x in np.argwhere(mask):
            y, x = int(y), int(x)
            if seen[y, x]:
                continue
            seen[y, x] = True
            stack, size = [(y, x)], 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                for ny, nx in ((cy-1,cx),(cy+1,cx),(cy,cx-1),(cy,cx+1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx] = True
                        stack.append((ny,nx))
            sizes.append(size)
        sizes.sort(reverse=True)
        total = int(sum(sizes))
        largest = sizes[0] if sizes else 0
        ratio = largest / total if total else 0.0
        small = sum(size < minimum for size in sizes)
        status = "fragmented" if len(sizes) > 1 and ratio < 0.98 else "single_dominant_component"
        if status == "fragmented":
            warnings.append({"view": view, "component_count": len(sizes),
                             "largest_component_ratio": round(ratio, 6)})
        per_view[view] = {
            "status": status, "component_count": len(sizes),
            "largest_component_pixels": int(largest),
            "largest_component_ratio": round(float(ratio), 6),
            "small_component_count": int(small),
            "component_sizes_desc": [int(v) for v in sizes[:20]],
            "foreground_pixels": total,
        }
    return {
        "status": "review_required" if warnings else "clear",
        "connectivity": 4, "minimum_component_pixels": minimum,
        "per_view": per_view, "warnings": warnings,
        "automatic_cleanup": False,
        "interpretation": "Fragmentasi dapat berasal dari noise atau bagian objek terpisah; komponen tidak dihapus otomatis karena dapat merupakan detail yang sah.",
    }


def bangun_visual_hull(masks, resolusi=32, batas_voxel=1_000_000, penghalusan=0,
                       mode_registrasi="peringatan",
                       mode_reproyeksi="peringatan",
                       ambang_iou_reproyeksi=0.80):
    """Bangun mesh voxel dari irisan enam siluet ortografis.

    Sumbu: X kiri-kanan, Y depan-belakang, Z bawah-atas. Setiap proyeksi
    dianggap sudah terdaftar pada bingkai objek ternormalisasi [0,1]^2.
    Output mesh segitiga berpermukaan voxel (belum smooth/remesh).
    mode_registrasi='peringatan' mempertahankan perilaku default dan melampirkan
    audit; 'ketat' menolak input dengan peringatan registrasi; 'abaikan' tetap
    menjalankan builder tanpa memakai peringatan untuk memblokir proses.
    """
    if mode_registrasi not in ("peringatan", "ketat", "abaikan"):
        raise ValueError("mode_registrasi harus 'peringatan', 'ketat', atau 'abaikan'.")
    if mode_reproyeksi not in ("peringatan", "ketat", "abaikan"):
        raise ValueError("mode_reproyeksi harus 'peringatan', 'ketat', atau 'abaikan'.")
    if isinstance(ambang_iou_reproyeksi, (bool, np.bool_)) or not np.isscalar(ambang_iou_reproyeksi):
        raise ValueError("ambang_iou_reproyeksi harus berupa angka antara 0 dan 1.")
    ambang_iou_reproyeksi = float(ambang_iou_reproyeksi)
    if not np.isfinite(ambang_iou_reproyeksi) or not 0 <= ambang_iou_reproyeksi <= 1:
        raise ValueError("ambang_iou_reproyeksi harus antara 0 dan 1.")
    if not isinstance(masks, dict):
        raise ValueError("masks harus berupa dictionary enam tampilan.")
    missing = [v for v in VIEWS if v not in masks]
    unknown = sorted(set(masks) - set(VIEWS))
    if missing or unknown:
        raise ValueError(f"Enam mask wajib; hilang={missing}, tidak_dikenal={unknown}.")
    n = int(resolusi)
    if n < 8 or n > 128:
        raise ValueError("resolusi harus antara 8 dan 128 voxel per sumbu.")
    if n ** 3 > int(batas_voxel):
        raise ValueError("grid melebihi batas voxel yang diizinkan.")
    mm = {k: _mask01(masks[k], k) for k in VIEWS}
    alignment_audit = audit_konsistensi_mask_enam_tampilan(masks)
    registration_report = registrasi_tampilan.audit_registrasi_enam_tampilan(masks)
    if mode_registrasi == "ketat" and registration_report["peringatan"]:
        raise ValueError(
            "Registrasi enam tampilan gagal preflight ketat: "
            + "; ".join(registration_report["peringatan"])
        )
    edge_audit = audit_mask_tepi_enam_tampilan(masks)
    component_audit = audit_komponen_mask_enam_tampilan(masks)

    q = (np.arange(n, dtype=float) + 0.5) / n
    x, y, z = np.meshgrid(q, q, q, indexing="ij")
    occupied = (
        _ambil(mm["depan"], x, z)
        & _ambil(mm["belakang"], 1.0 - x, z)
        & _ambil(mm["kiri"], y, z)
        & _ambil(mm["kanan"], 1.0 - y, z)
        & _ambil(mm["atas"], x, 1.0 - y)
        & _ambil(mm["bawah"], x, y)
    )
    count = int(occupied.sum())
    if count == 0:
        raise ValueError("Irisan enam siluet kosong; periksa alignment dan arah foto.")
    reprojection_report = evaluasi_proyeksi_siluet(occupied, masks)
    reprojection_warning = (
        reprojection_report["minimum_iou"] < ambang_iou_reproyeksi
    )
    if mode_reproyeksi == "ketat" and reprojection_warning:
        raise ValueError(
            "Validasi reproyeksi gagal: IoU minimum "
            f"{reprojection_report['minimum_iou']:.4f} di bawah ambang "
            f"{ambang_iou_reproyeksi:.4f} (tampilan terburuk: "
            f"{reprojection_report['worst_view']})."
        )

    # Bangun permukaan voxel. Setiap sisi batas menjadi quad, lalu ditriangulasi.
    vertices, faces, lookup = [], [], {}
    directions = [
        ((-1, 0, 0), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1))),
        ((1, 0, 0), ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))),
        ((0, -1, 0), ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0))),
        ((0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),
        ((0, 0, -1), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))),
        ((0, 0, 1), ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1))),
    ]
    shape = occupied.shape

    def vertex_id(point):
        key = tuple(int(t) for t in point)
        idx = lookup.get(key)
        if idx is None:
            idx = len(vertices)
            lookup[key] = idx
            vertices.append([float(t) / n - 0.5 for t in key])
        return idx

    for i, j, k in np.argwhere(occupied):
        for (di, dj, dk), corners in directions:
            ni, nj, nk = i + di, j + dj, k + dk
            inside = (0 <= ni < shape[0] and 0 <= nj < shape[1]
                      and 0 <= nk < shape[2])
            if inside and occupied[ni, nj, nk]:
                continue
            ids = [vertex_id((i + a, j + b, k + c)) for a, b, c in corners]
            # Urutan sudut pada tabel arah di atas menghasilkan normal ke dalam.
            # Balik winding setiap segitiga agar normal muka mengarah keluar dari volume.
            faces.append([ids[0], ids[2], ids[1]])
            faces.append([ids[0], ids[3], ids[2]])

    if int(penghalusan) < 0 or int(penghalusan) > 50:
        raise ValueError("penghalusan harus antara 0 dan 50 iterasi.")
    laporan_penghalusan = None
    if int(penghalusan):
        laporan_penghalusan = haluskan_mesh_tervalidasi(
            vertices, faces, iterasi=int(penghalusan)
        )
        vertices = laporan_penghalusan["vertices"]

    normal_report = hitung_normal_vertex(vertices, faces)
    face_normal_report = hitung_normal_muka(vertices, faces)
    topology_report = audit_topologi_mesh(vertices, faces)
    return {
        "vertices": vertices,
        "faces": faces,
        "normals": normal_report["normals"],
        "normal_report": {k: v for k, v in normal_report.items() if k != "normals"},
        "face_normals": face_normal_report["face_normals"],
        "face_normal_report": {k: v for k, v in face_normal_report.items() if k != "face_normals" and k != "face_areas"},
        "face_areas": face_normal_report["face_areas"],
        "topology_validation": topology_report,
        "voxel_count": count,
        "resolution": n,
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "occupancy_ratio": round(count / float(n ** 3), 8),
        "silhouette_validation": reprojection_report,
        "reprojection_mode": mode_reproyeksi,
        "reprojection_threshold": ambang_iou_reproyeksi,
        "reprojection_gate": {
            "status": "review_required" if reprojection_warning else "passed",
            "strict_blocking_enabled": mode_reproyeksi == "ketat",
        },
        "alignment_audit": alignment_audit,
        "registration_report": registration_report,
        "registration_mode": mode_registrasi,
        "edge_audit": edge_audit,
        "component_audit": component_audit,
        "method": "six_view_orthographic_visual_hull_voxel",
        "smoothing": {
            "method": "taubin_validated",
            "iterations": int(penghalusan),
            "report": laporan_penghalusan,
        },
        "limitations": [
            "memerlukan enam siluet yang sudah disejajarkan dan dinormalisasi",
            "tidak memulihkan cekungan atau detail yang tidak terlihat pada siluet",
            "penghalusan Taubin opsional; tidak menambahkan detail anatomi yang tidak teramati",
            "bentuk permukaan tetap bergantung pada resolusi voxel dan belum anatomis",
            "tidak melakukan kalibrasi kamera, segmentasi, tekstur, atau rigging",
        ],
    }


def evaluasi_konvergensi_resolusi(masks, resolusi_list=(16, 24, 32, 48),
                                  toleransi_iou=0.02,
                                  toleransi_volume=0.05,
                                  batas_voxel=1_000_000):
    """Bandingkan stabilitas visual hull pada beberapa resolusi voxel.

    Uji ini mengukur stabilitas metrik siluet dan okupansi, bukan bukti
    konvergensi geometri kontinu atau kebenaran anatomi. Tidak mengganti mesh.
    """
    if not isinstance(resolusi_list, (list, tuple)) or len(resolusi_list) < 2:
        raise ValueError("resolusi_list harus berisi minimal dua resolusi.")
    resolutions = []
    for value in resolusi_list:
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError("Setiap resolusi harus berupa bilangan bulat.")
        number = int(value)
        if number != value or number < 8 or number > 128:
            raise ValueError("Resolusi harus bilangan bulat antara 8 dan 128.")
        if number ** 3 > int(batas_voxel):
            raise ValueError(f"Resolusi {number} melampaui batas_voxel.")
        if number in resolutions:
            raise ValueError("Resolusi tidak boleh duplikat.")
        resolutions.append(number)
    resolutions.sort()
    iou_tol, volume_tol = float(toleransi_iou), float(toleransi_volume)
    if not np.isfinite(iou_tol) or not 0 <= iou_tol <= 1:
        raise ValueError("toleransi_iou harus antara 0 dan 1.")
    if not np.isfinite(volume_tol) or not 0 <= volume_tol <= 1:
        raise ValueError("toleransi_volume harus antara 0 dan 1.")

    runs = []
    for n in resolutions:
        result = bangun_visual_hull(
            masks, resolusi=n, batas_voxel=batas_voxel,
            mode_registrasi="peringatan", mode_reproyeksi="peringatan")
        quality = ringkasan_kualitas_mesh(result["vertices"], result["faces"])
        runs.append({
            "resolution": n, "voxel_count": result["voxel_count"],
            "occupancy_ratio": result["occupancy_ratio"],
            "mean_iou": result["silhouette_validation"]["mean_iou"],
            "minimum_iou": result["silhouette_validation"]["minimum_iou"],
            "mean_dice": result["silhouette_validation"]["mean_dice"],
            "vertex_count": result["vertex_count"],
            "face_count": result["face_count"], "mesh_quality": quality})

    comparisons = []
    for previous, current in zip(runs[:-1], runs[1:]):
        di = abs(current["mean_iou"] - previous["mean_iou"])
        dv = abs(current["occupancy_ratio"] - previous["occupancy_ratio"])
        comparisons.append({
            "from_resolution": previous["resolution"],
            "to_resolution": current["resolution"],
            "absolute_mean_iou_change": round(float(di), 8),
            "absolute_occupancy_ratio_change": round(float(dv), 8),
            "iou_stable": bool(di <= iou_tol),
            "volume_stable": bool(dv <= volume_tol),
            "mesh_topology_nonmanifold_edges": quality["nonmanifold_edges"] if current is runs[-1] else current["mesh_quality"]["nonmanifold_edges"],
            "mesh_degenerate_faces": current["mesh_quality"]["degenerate_faces"]})
    final = comparisons[-1]
    stable = bool(final["iou_stable"] and final["volume_stable"])
    return {
        "method": "multi_resolution_visual_hull_stability_check",
        "status": "stable_within_configured_tolerances" if stable else "resolution_sensitive",
        "resolutions": runs, "pairwise_comparisons": comparisons,
        "tolerances": {"absolute_mean_iou_change": iou_tol,
                       "absolute_occupancy_ratio_change": volume_tol},
        "final_pair_stable": stable, "automatic_resolution_selection": False,
        "automatic_mesh_replacement": False,
        "interpretation": "Stabilitas metrik siluet dan okupansi pada dua resolusi tertinggi; bukan bukti bentuk 3D kontinu, detail permukaan, atau anatomi benar."}


def bandingkan_mesh_referensi(vertices_hasil, vertices_referensi,
                              maksimum_titik=3000):
    """Bandingkan dua mesh sebagai point-cloud vertex yang sudah sejajar.

    Menghitung jarak nearest-neighbour simetris pada vertex, bukan jarak
    permukaan-ke-permukaan. Untuk mesh besar, titik disubsampling deterministik.
    Kedua mesh harus sudah berada pada sistem koordinat, skala, dan orientasi
    yang sama; fungsi tidak melakukan registrasi atau ICP otomatis.
    """
    def validasi(data, nama):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 1:
            raise ValueError(f"{nama} harus berupa array Nx3 dengan minimal satu titik.")
        if not np.isfinite(arr).all():
            raise ValueError(f"{nama} mengandung nilai non-finite.")
        return arr

    hasil = validasi(vertices_hasil, "vertices_hasil")
    referensi = validasi(vertices_referensi, "vertices_referensi")
    if isinstance(maksimum_titik, (bool, np.bool_)) or not isinstance(
        maksimum_titik, (int, np.integer)
    ) or maksimum_titik < 2 or maksimum_titik > 10000:
        raise ValueError("maksimum_titik harus integer antara 2 dan 10000.")

    def sampel(arr):
        if len(arr) <= maksimum_titik:
            return arr
        idx = np.linspace(0, len(arr) - 1, maksimum_titik, dtype=np.int64)
        return arr[idx]

    a, b = sampel(hasil), sampel(referensi)

    def nearest_distances(source, target, chunk=128):
        nearest = np.empty(len(source), dtype=np.float64)
        for start in range(0, len(source), chunk):
            part = source[start:start + chunk]
            delta = part[:, None, :] - target[None, :, :]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            nearest[start:start + len(part)] = np.sqrt(np.min(squared, axis=1))
        return nearest

    d_ab = nearest_distances(a, b)
    d_ba = nearest_distances(b, a)
    bbox_diag = float(np.linalg.norm(np.ptp(referensi, axis=0)))
    scale = bbox_diag if bbox_diag > 1e-15 else 1.0
    chamfer = float((d_ab.mean() + d_ba.mean()) / 2.0)
    hausdorff = float(max(d_ab.max(), d_ba.max()))
    p95 = float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))
    return {
        "method": "symmetric_nearest_vertex_point_cloud",
        "coordinate_assumption": "kedua mesh sudah sejajar pada koordinat, skala, dan orientasi yang sama",
        "original_vertex_counts": {
            "result": int(len(hasil)), "reference": int(len(referensi))
        },
        "sampled_vertex_counts": {"result": int(len(a)), "reference": int(len(b))},
        "subsampling_applied": bool(len(a) != len(hasil) or len(b) != len(referensi)),
        "reference_bbox_diagonal": bbox_diag,
        "symmetric_chamfer_mean": chamfer,
        "symmetric_chamfer_normalized": float(chamfer / scale),
        "hausdorff_vertex_approx": hausdorff,
        "hausdorff_vertex_approx_normalized": float(hausdorff / scale),
        "symmetric_p95_vertex_distance": p95,
        "symmetric_p95_vertex_distance_normalized": float(p95 / scale),
        "directional_mean_result_to_reference": float(d_ab.mean()),
        "directional_mean_reference_to_result": float(d_ba.mean()),
        "limitations": [
            "Mengukur jarak antar-vertex, bukan jarak eksak antar-permukaan segitiga.",
            "Hausdorff dihitung pada sampel vertex dan dapat melewatkan ekstrem lokal.",
            "Tidak melakukan registrasi, penskalaan, atau penyelarasan otomatis.",
            "Bukan ukuran kebenaran anatomi dan sensitif terhadap kepadatan vertex."
        ],
    }

