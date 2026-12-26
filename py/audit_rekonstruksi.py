"""Audit masukan visual dan kebijakan rekonstruksi untuk Detailed/Astra.

Heuristik di sini hanya menandai risiko pada mask; tidak menyatakan anatomi
berdasarkan mask saja. Komponen meragukan dikarantina dari pembentukan mesh
sampai dikonfirmasi atau direkonstruksi oleh tahap anatomi.
"""
from typing import Dict, Any
import hashlib
import numpy as np

VIEWS = ("depan", "belakang", "atas", "bawah", "kiri", "kanan")


def _mask(image):
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] >= 4:
        return a[..., 3] > 127
    if a.ndim == 3:
        return np.any(a[..., :3] > 0, axis=-1)
    if a.ndim == 2:
        return a > 127
    raise ValueError("Masukan harus berupa mask 2D atau gambar RGBA.")


def audit_tampilan(image, min_component_ratio=0.003, edge_ratio=0.005):
    """Tandai potensi potongan, komponen terpisah, dan kualitas mask rendah."""
    m = _mask(image)
    h, w = m.shape
    area = int(m.sum())
    if area == 0:
        return {"status": "invalid", "confidence": 0.0, "anomalies": ["objek_tidak_terdeteksi"],
                "components": [], "mask": m}
    ys, xs = np.where(m)
    touches = {
        "top": bool(m[0].any()), "bottom": bool(m[-1].any()),
        "left": bool(m[:, 0].any()), "right": bool(m[:, -1].any()),
    }
    edge_pixels = int((m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum()))
    edge_fraction = min(1.0, edge_pixels / max(area, 1))
    # Connected-component labeling; OpenCV optional, flood fill fallback.
    labels = None
    try:
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        comps = []
        for i in range(1, n):
            x, y, cw, ch, ca = [int(v) for v in stats[i]]
            comps.append({"area": ca, "ratio": ca / area, "bbox": [x, y, cw, ch],
                          "utama": ca / area >= min_component_ratio})
    except Exception:
        comps = [{"area": area, "ratio": 1.0, "bbox": [int(xs.min()), int(ys.min()),
                 int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)], "utama": True}]
    anomalies = []
    if any(touches.values()) and edge_fraction >= edge_ratio:
        anomalies.append("kemungkinan_terpotong_di_tepi")
    if len(comps) > 1:
        anomalies.append("komponen_terpisah_perlu_verifikasi")
    if min(w, h) < 96:
        anomalies.append("resolusi_mask_rendah")
    quarantined = [i for i, c in enumerate(comps) if not c["utama"]]
    if quarantined:
        anomalies.append("komponen_kecil_dikarantina")
    confidence = max(0.0, 1.0 - 0.18 * len(anomalies))
    return {"status": "review" if anomalies else "clear", "confidence": round(confidence, 4),
            "anomalies": anomalies, "touches_edge": touches,
            "edge_fraction": round(edge_fraction, 4), "components": comps,
            "quarantined_component_indices": quarantined, "mask": m}


def audit_semua_tampilan(images: Dict[str, Any]):
    """Audit semua tampilan yang tersedia; ketiadaan tampilan bukan otomatis error."""
    hasil = {}
    for view, image in (images or {}).items():
        if view in VIEWS and image is not None:
            hasil[view] = audit_tampilan(image)
    missing = [v for v in VIEWS if v not in hasil]
    return {"views": hasil, "missing_views": missing,
            "status": "review" if missing or any(x["status"] != "clear" for x in hasil.values()) else "clear"}



def audit_referensi_enam_tampilan(images: Dict[str, Any], min_resolution=96):
    """Preflight enam foto sebelum rekonstruksi; tidak menyunting atau menyamakan proyeksi.

    Memeriksa kelengkapan, mask kosong, resolusi, pemotongan tepi, dan duplikasi
    byte-identik. Duplikasi hanya menjadi peringatan; keputusan akhir tetap manual.
    """
    if int(min_resolution) < 16:
        raise ValueError("min_resolution minimal 16 piksel")
    images = images or {}
    unknown = sorted(set(images) - set(VIEWS))
    reports = {}
    hashes = {}
    for view in VIEWS:
        image = images.get(view)
        if image is None:
            continue
        arr = np.asarray(image)
        if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[-1] not in (3, 4)):
            raise ValueError(f"Format gambar tidak didukung untuk tampilan {view}")
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Dimensi gambar tidak valid untuk tampilan {view}")
        h, w = arr.shape[:2]
        try:
            base = audit_tampilan(arr)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Gambar {view} tidak dapat diaudit: {exc}") from exc
        anomalies = list(base.get("anomalies", []))
        if min(h, w) < int(min_resolution):
            anomalies.append("resolusi_di_bawah_ambang")
        # Hash data asli hanya untuk mendeteksi file yang persis sama, bukan siluet mirip.
        digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        hashes.setdefault(digest, []).append(view)
        reports[view] = {
            "status": "invalid" if base.get("status") == "invalid" else ("review" if anomalies else "clear"),
            "width": int(w), "height": int(h),
            "foreground_ratio": round(float(np.count_nonzero(_mask(arr)) / (h * w)), 6),
            "confidence": base.get("confidence", 0.0),
            "anomalies": anomalies,
            "touches_edge": base.get("touches_edge", {}),
            "component_count": len(base.get("components", [])),
        }
    duplicates = [views for views in hashes.values() if len(views) > 1]
    for group in duplicates:
        for view in group:
            reports[view]["anomalies"].append("file_identik_dengan_tampilan_lain")
            if reports[view]["status"] != "invalid":
                reports[view]["status"] = "review"
    missing = [v for v in VIEWS if v not in reports]
    invalid = [v for v, r in reports.items() if r["status"] == "invalid"]
    review = [v for v, r in reports.items() if r["status"] == "review"]
    ready = not missing and not invalid and not review and not unknown
    return {
        "views": reports, "missing_views": missing, "invalid_views": invalid,
        "review_views": review, "unknown_view_names": unknown,
        "exact_duplicate_groups": duplicates,
        "status": "ready_for_reconstruction" if ready else "needs_review",
        "ready_for_reconstruction": ready,
        "policy": "Preflight kualitas input; tidak menyimpulkan anatomi, kedalaman, atau kesesuaian bentuk 3D.",
    }

def kebijakan_rekonstruksi(mode="astra", evidence=None):
    """Tetapkan sumber kebenaran sesuai mode; tidak membuat geometri sendiri."""
    mode = str(mode).lower()
    if mode not in ("astra", "detailed"):
        raise ValueError("mode harus 'astra' atau 'detailed'.")
    if mode == "astra":
        return {
            "mode": mode,
            "source_of_truth": "model_anatomi_rekonstruksi",
            "image_role": "bukti_karakteristik_dan_kendala",
            "hidden_parts": "inferensi_berdasarkan_keluarga_anatomi_dengan_label_inferred",
            "views": list(VIEWS),
            "single_shared_mesh": True,
            "exclude_unverified_components": True,
        }
    return {
        "mode": mode,
        "source_of_truth": "bukti_visual_terverifikasi",
        "image_role": "referensi_geometri_dan_material",
        "hidden_parts": "jangan_mengarang_tandai_tidak_diketahui",
        "views": list(VIEWS),
        "single_shared_mesh": True,
        "exclude_unverified_components": True,
    }


def laporan_bagian(nama, status, sumber, keyakinan, alasan=""):
    """Skema provenance per bagian: observed/inferred/quarantined/unknown."""
    allowed = {"observed", "inferred", "quarantined", "unknown"}
    if status not in allowed:
        raise ValueError("status bagian tidak dikenal")
    if sumber not in {"gambar", "anatomi", "manual", "tidak_ada"}:
        raise ValueError("sumber tidak dikenal")
    if not 0 <= float(keyakinan) <= 1:
        raise ValueError("keyakinan harus 0..1")
    return {"part": str(nama), "status": status, "source": sumber,
            "confidence": round(float(keyakinan), 4), "reason": str(alasan)}
