"""Pengendali siklus optimasi iteratif berbasis kemiripan enam tampak.

Modul ini mengelola target, penerimaan kandidat, dan rollback. Ia tidak
menghasilkan geometri atau menghitung kemiripan dari gambar secara mandiri;
nilai aktual harus berasal dari pembandingan render ortografis dengan acuan.
"""
from typing import Dict

VIEWS = ("depan", "belakang", "atas", "bawah", "kiri", "kanan")
TARGET_AWAL = 90.0
FAKTOR_KENAIKAN = 1.01  # kenaikan relatif 1% dari skor siklus sebelumnya


def target_siklus(target: float = TARGET_AWAL, faktor_kenaikan: float = FAKTOR_KENAIKAN) -> float:
    """90 -> 90.9 -> 91.809 ...; naik 1% relatif, dibatasi maksimum 100%."""
    if not 0 <= target <= 100:
        raise ValueError("Target harus berada pada rentang 0..100.")
    if faktor_kenaikan < 1:
        raise ValueError("faktor_kenaikan minimal 1.0.")
    return min(100.0, target * faktor_kenaikan)


def target_berikutnya(target: float) -> float:
    return target_siklus(target)


def validasi_skor(scores: Dict[str, float]) -> Dict[str, float]:
    if set(scores) != set(VIEWS):
        raise ValueError("Harus ada tepat enam skor: depan, belakang, atas, bawah, kiri, kanan.")
    out = {}
    for view in VIEWS:
        value = float(scores[view])
        if not 0 <= value <= 100:
            raise ValueError(f"Skor {view} harus 0..100.")
        out[view] = value
    return out


def evaluasi_kandidat(sebelum: Dict[str, float], sesudah: Dict[str, float],
                      toleransi_regresi: float = 0.0) -> dict:
    """Terima hanya bila tak ada tampak turun dan minimal satu tampak naik."""
    a, b = validasi_skor(sebelum), validasi_skor(sesudah)
    delta = {v: round(b[v] - a[v], 4) for v in VIEWS}
    regressions = {v: d for v, d in delta.items() if d < -abs(toleransi_regresi)}
    improvements = {v: d for v, d in delta.items() if d > 0}
    accepted = not regressions and bool(improvements)
    return {
        "diterima": accepted, "delta": delta, "regresi": regressions,
        "peningkatan": improvements,
        "alasan": ("diterima: ada peningkatan tanpa regresi" if accepted else
                   "ditolak: ada tampak menurun" if regressions else "ditolak: tidak ada peningkatan"),
        "skor_sebelum": a, "skor_sesudah": b,
        "skor_minimum": min(b.values()),
        "skor_rata_rata": round(sum(b.values()) / 6.0, 4),
    }


def status_siklus(scores: Dict[str, float], target: float = TARGET_AWAL) -> dict:
    s = validasi_skor(scores)
    kurang = {v: x for v, x in s.items() if x < target}
    return {"selesai": not kurang, "tampak_belum_lolos": kurang,
            "skor_minimum": min(s.values()),
            "skor_rata_rata": round(sum(s.values()) / 6.0, 4), "target": float(target)}
