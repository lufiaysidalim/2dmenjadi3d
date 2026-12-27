"""Validasi ringan per petak untuk lembar acuan 12 panel.

Pemeriksaan ini menilai keterbacaan teknis (bukan pemahaman semantik AI).
Tidak pernah menolak seluruh lembar hanya karena satu petak detail kosong/bermasalah.
"""
import cv2
import numpy as np
import lembar

LABEL = {
    "depan": "Tampak depan", "belakang": "Tampak belakang",
    "atas": "Tampak atas", "kiri": "Tampak samping kiri",
    "kanan": "Tampak samping kanan", "bawah": "Tampak bawah",
    "wajah_depan": "Detail wajah depan", "wajah_kiri": "Detail wajah samping",
    "kulit": "Detail kulit", "bahan": "Detail tekstur/bahan",
    "pose_kiri": "Pose 3/4 kiri", "pose_kanan": "Pose 3/4 kanan",
}
UTAMA = {"depan", "belakang", "atas", "kiri", "kanan", "bawah"}


def audit(rgba, paksa=False):
    """Kembalikan audit 12 petak; status teknis saja, tidak mengklaim benar secara semantik."""
    boxes = lembar.kotak(rgba, paksa)
    if boxes is None:
        return None
    out = []
    for name, idx in zip(lembar.ISI, range(len(lembar.ISI))):
        x, y, w, h = boxes[idx]
        crop = rgba[y:y+h, x:x+w, :3]
        # Abaikan header/teks; ukur isi gambar pada bagian utama kotak.
        body = crop[int(h*.20):, int(w*.04):int(w*.96)]
        gray = cv2.cvtColor(body, cv2.COLOR_RGB2GRAY)
        spread = float(np.std(gray))
        edge = float(np.mean(cv2.Canny(gray, 50, 120) > 0))
        # Indikator kasar bahwa kotak memuat isi visual, bukan penilaian apakah isinya cocok.
        if spread < 3.0 or edge < 0.001:
            status = "perlu_diperiksa"
            reason = "Kontras atau detail visual sangat rendah; periksa apakah panel kosong."
        else:
            status = "terisi_perlu_konfirmasi"
            reason = "Panel berisi gambar; kecocokan objek dengan label belum diverifikasi."
        out.append({
            "nama": name, "label": LABEL[name], "kelompok": "utama" if name in UTAMA else "detail",
            "wajib": name == "depan", "status": status, "alasan": reason,
            "lebar": int(w), "tinggi": int(h),
            "indikator_kontras": round(spread, 2), "indikator_tepi": round(edge, 4),
        })
    return out


def pratinjau(rgba, paksa=False, batas_lebar=320):
    """Potong dan kecilkan 12 panel untuk galeri verifikasi visual browser."""
    boxes = lembar.kotak(rgba, paksa)
    if boxes is None:
        return []
    out = []
    for name, (x, y, w, h) in zip(lembar.ISI, boxes):
        crop = rgba[y:y+h, x:x+w].copy()
        nw = min(int(batas_lebar), int(w))
        nh = max(1, round(h * nw / max(1, w)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        if crop.ndim == 3 and crop.shape[-1] == 3:
            crop = np.dstack([crop, np.full(crop.shape[:2], 255, np.uint8)])
        out.append({"nama": name, "w": int(crop.shape[1]), "h": int(crop.shape[0]),
                    "rgba": crop.tobytes()})
    return out
