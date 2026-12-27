"""Audit registrasi enam tampilan ortografis.

Modul ini mengukur kesiapan registrasi (bounding box, pusat, skala relatif,
dan kelengkapan) tanpa mengubah mask atau mengklaim kesetaraan anatomi.
Mask harus sudah memisahkan objek dari latar; segmentasi otomatis bukan bagian
dari modul ini.
"""
from __future__ import annotations

import numpy as np

VIEWS = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
PAIRS = (("depan", "belakang"), ("kiri", "kanan"), ("atas", "bawah"))


def _mask01(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or not a.size:
        raise ValueError(f"Mask {name} harus berupa array 2D non-kosong.")
    if a.dtype.kind not in "buif":
        raise ValueError(f"Mask {name} harus bertipe boolean atau numerik real.")
    if not np.isfinite(a).all():
        raise ValueError(f"Mask {name} mengandung nilai non-finite.")
    return a > 0


def _bbox(m):
    y, x = np.nonzero(m)
    if not len(x):
        return None
    return (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)


def audit_registrasi_enam_tampilan(masks, toleransi_pusat=0.12,
                                    toleransi_skala=0.25,
                                    area_minimum=0.002):
    """Audit enam mask dengan koordinat ternormalisasi.

    toleransi_pusat: selisih pusat bbox maksimum sebagai fraksi diagonal kanvas.
    toleransi_skala: selisih relatif dimensi bbox pasangan.
    area_minimum: ambang okupansi bbox terhadap luas kanvas.
    """
    for label, value in (("toleransi_pusat", toleransi_pusat),
                         ("toleransi_skala", toleransi_skala),
                         ("area_minimum", area_minimum)):
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(f"{label} harus skalar numerik.")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{label} harus finite dan non-negatif.")
    if area_minimum > 1 or toleransi_skala > 2 or toleransi_pusat > 2:
        raise ValueError("Ambang toleransi di luar rentang yang wajar.")
    if not isinstance(masks, dict):
        raise ValueError("masks harus berupa dictionary.")
    hasil, data = {}, {}
    for name in VIEWS:
        if name not in masks or masks[name] is None:
            hasil[name] = {"status": "belum_tersedia"}
            continue
        m = _mask01(masks[name], name)
        h, w = m.shape
        box = _bbox(m)
        if box is None:
            hasil[name] = {"status": "kosong", "ukuran_kanvas": [w, h]}
            continue
        x0, y0, x1, y1 = box
        bw, bh = x1-x0, y1-y0
        cx, cy = ((x0+x1)/2/w, (y0+y1)/2/h)
        occupancy = float(m.mean())
        bbox_area = float((bw*bh)/(w*h))
        d = {"status": "terukur", "ukuran_kanvas": [w, h],
             "bbox_xyxy": [x0, y0, x1, y1],
             "bbox_normalisasi": [round(x0/w, 6), round(y0/h, 6),
                                  round(x1/w, 6), round(y1/h, 6)],
             "pusat_normalisasi": [round(cx, 6), round(cy, 6)],
             "lebar_normalisasi": round(bw/w, 6),
             "tinggi_normalisasi": round(bh/h, 6),
             "rasio_aspek_bbox": round(bw/bh, 6),
             "okupansi_mask": round(occupancy, 6),
             "okupansi_bbox": round(bbox_area, 6),
             "peringatan": []}
        if bbox_area < area_minimum:
            d["peringatan"].append("objek sangat kecil pada kanvas; periksa skala/crop")
        if x0 == 0 or y0 == 0 or x1 == w or y1 == h:
            d["peringatan"].append("siluet menyentuh tepi; kemungkinan terpotong")
        if min(bw/w, bh/h) < 0.015:
            d["peringatan"].append("dimensi siluet sangat tipis; periksa segmentasi")
        hasil[name] = d
        data[name] = d

    pasangan = []
    for a, b in PAIRS:
        if a not in data or b not in data:
            pasangan.append({"pasangan": [a, b], "status": "belum_dapat_dibandingkan"})
            continue
        A, B = data[a], data[b]
        # Selisih pusat dihitung sebagai jarak pada ruang kanvas ternormalisasi.
        pusat = float(np.hypot(A["pusat_normalisasi"][0]-B["pusat_normalisasi"][0],
                               A["pusat_normalisasi"][1]-B["pusat_normalisasi"][1]))
        skala_w = abs(A["lebar_normalisasi"]-B["lebar_normalisasi"]) / max(
            A["lebar_normalisasi"], B["lebar_normalisasi"], 1e-12)
        skala_h = abs(A["tinggi_normalisasi"]-B["tinggi_normalisasi"]) / max(
            A["tinggi_normalisasi"], B["tinggi_normalisasi"], 1e-12)
        isu = []
        if pusat > toleransi_pusat:
            isu.append("pusat_bbox berbeda; periksa posisi/crop")
        if max(skala_w, skala_h) > toleransi_skala:
            isu.append("skala_bbox berbeda; periksa ukuran objek dan framing")
        pasangan.append({"pasangan": [a, b], "status": "perlu_diperiksa" if isu else "konsisten_secara_teknis",
                         "selisih_pusat_normalisasi": round(pusat, 6),
                         "selisih_skala_lebar_relatif": round(skala_w, 6),
                         "selisih_skala_tinggi_relatif": round(skala_h, 6),
                         "peringatan": isu})
    lengkap = all(v in data for v in VIEWS)
    warnings = []
    if not lengkap:
        warnings.append("Enam tampilan belum lengkap; registrasi penuh tidak dapat dinilai.")
    if any(x["status"] == "perlu_diperiksa" for x in pasangan):
        warnings.append("Ada pasangan tampilan dengan perbedaan framing yang perlu ditinjau.")
    return {"status": "lengkap" if lengkap else "data_tidak_lengkap",
            "lengkap": lengkap, "jumlah_terukur": len(data),
            "tampilan": hasil, "pasangan": pasangan, "peringatan": warnings,
            "metode": "normalized_silhouette_bounding_box_audit",
            "batasan": "Audit framing teknis; bukan registrasi kamera, rekonstruksi anatomi, atau bukti kesamaan bentuk."}
