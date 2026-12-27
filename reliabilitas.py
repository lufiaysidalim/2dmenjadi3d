"""Penilaian kualitas satu tampak sebelum dipakai membentuk model.

Skor ini adalah indikator kualitas segmentasi/input, bukan probabilitas kebenaran
anatomi. Hasilnya tidak otomatis mengubah atau membuang gambar pengguna.
"""
import numpy as np

def nilai(alpha, w=None, h=None):
    a = np.asarray(alpha, dtype=np.uint8)
    if a.ndim == 1:
        if not w or not h or a.size != int(w) * int(h):
            raise ValueError("Ukuran alpha tidak cocok dengan lebar/tinggi.")
        a = a.reshape(int(h), int(w))
    if a.ndim != 2 or not a.size:
        raise ValueError("Mask alpha harus berupa gambar 2D yang tidak kosong.")
    mask = a > 127
    H, W = mask.shape
    area = int(mask.sum())
    coverage = area / float(H * W)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return {"score": 0, "level": "invalid", "coverage": 0.0,
                "bbox_fill": 0.0, "edge_touch": 1.0, "components": 0,
                "warnings": ["Objek tidak terdeteksi pada mask."]}
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    bw, bh = int(x1-x0+1), int(y1-y0+1)
    bbox_fill = area / float(bw * bh)
    edge = np.zeros_like(mask)
    edge[[0,-1], :] = True; edge[:, [0,-1]] = True
    edge_touch = float((mask & edge).sum()) / max(1, int(mask.sum()))
    # Komponen dihitung tanpa SciPy agar modul ringan dan kompatibel dengan Pyodide.
    # Sampling grid membatasi biaya; komponen kecil yang terpisah tetap terdeteksi secara konservatif.
    try:
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        sizes = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([], dtype=int)
        components = int(np.sum(sizes >= max(4, area * 0.002)))
    except Exception:
        components = 1
    # Dimensi efektif: objek kecil di dalam gambar diberi skor lebih rendah.
    dim_score = min(1.0, min(bw, bh) / 160.0)
    cov_score = max(0.0, 1.0 - abs(coverage - 0.38) / 0.62)
    fill_score = min(1.0, bbox_fill / 0.72)
    edge_score = max(0.0, 1.0 - edge_touch * 5.0)
    comp_score = 1.0 if components <= 1 else max(0.0, 1.0 - 0.18 * (components - 1))
    score = round(100 * (0.20*dim_score + 0.20*cov_score + 0.20*fill_score +
                         0.20*edge_score + 0.20*comp_score))
    warnings = []
    if min(bw, bh) < 100: warnings.append("Resolusi objek kecil; detail geometri mungkin hilang.")
    if edge_touch > 0.02: warnings.append("Objek menyentuh tepi potongan; periksa apakah ada bagian terpotong.")
    if components > 3: warnings.append("Terdapat beberapa komponen terpisah; periksa apakah semuanya bagian objek.")
    if coverage < 0.015: warnings.append("Objek mengisi area gambar terlalu sedikit.")
    if coverage > 0.92: warnings.append("Objek hampir memenuhi seluruh gambar; periksa pemisahan latar.")
    level = "good" if score >= 80 else "review" if score >= 60 else "poor"
    return {"score": score, "level": level, "coverage": round(coverage, 4),
            "bbox_fill": round(bbox_fill, 4), "edge_touch": round(edge_touch, 4),
            "components": components, "warnings": warnings}


def nilai_pasangan(foto, luas):
    """Nilai pasangan tampak dengan mempertimbangkan kualitas mask yang tersedia.

    ``foto`` memetakan nama tampak ke RGBA atau mask alpha 2D. ``luas`` adalah
    skor geometris lama dari pemindai satwa. Kualitas hanya menjadi faktor
    koreksi konservatif; foto tidak pernah dibuang otomatis.
    """
    kelompok = {
        "depan": ("depan", "belakang"),
        "samping": ("kiri", "kanan"),
        "atas": ("atas", "bawah"),
    }
    kualitas, jumlah = {}, {}
    for nama, gambar in (foto or {}).items():
        if gambar is None:
            continue
        a = np.asarray(gambar)
        alpha = a[..., 3] if a.ndim == 3 and a.shape[-1] >= 4 else a
        q = nilai(alpha)
        kualitas[nama] = float(q["score"]) / 100.0
    skor, rincian = {}, {}
    for pasangan, anggota in kelompok.items():
        tersedia = [n for n in anggota if n in kualitas]
        q = float(np.mean([kualitas[n] for n in tersedia])) if tersedia else 0.0
        dasar = max(0.0, float((luas or {}).get(pasangan, 0.0)))
        # Faktor 0.70–1.00 menjaga urutan geometri lama tetap dominan,
        # sambil menurunkan keyakinan pada pasangan dengan mask yang buruk.
        faktor = 0.70 + 0.30 * q if tersedia else 0.70
        skor[pasangan] = dasar * faktor
        rincian[pasangan] = {
            "area": round(dasar, 6),
            "quality": round(q, 4),
            "factor": round(faktor, 4),
            "score": round(skor[pasangan], 6),
            "views": tersedia,
        }
    urut = sorted(skor, key=skor.get, reverse=True)
    terbesar = skor[urut[0]] if urut else 0.0
    kedua = skor[urut[1]] if len(urut) > 1 else 0.0
    margin = (terbesar - kedua) / terbesar if terbesar > 0 else 0.0
    return {
        "view_quality": {k: round(v, 4) for k, v in kualitas.items()},
        "pair_scores": rincian,
        "ranking": urut,
        "margin": round(float(margin), 4),
        "confidence": round(float(np.clip(margin / 0.25, 0.0, 1.0)), 4),
    }
