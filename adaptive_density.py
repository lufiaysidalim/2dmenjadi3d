"""Perencana kepadatan detail adaptif dan level-of-detail (LOD).

Modul ini merencanakan jumlah elemen detail berdasarkan ukuran proyeksi,
kepentingan visual, biaya elemen, profil perangkat, dan anggaran global.
Ia tidak membuat atau menghapus geometri; hasilnya adalah rencana terukur
untuk dipakai generator detail pada tahap integrasi berikutnya.
"""
from __future__ import annotations

import math

_DEFAULT_PROFILES = {
    "high": {"min_projected_px": 120.0, "density_factor": 1.0},
    "medium": {"min_projected_px": 40.0, "density_factor": 0.5},
    "low": {"min_projected_px": 10.0, "density_factor": 0.15},
    "culled": {"min_projected_px": 0.0, "density_factor": 0.0},
}


def _finite_number(value, label, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} harus angka finite.")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} di bawah batas minimum {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} melebihi batas maksimum {maximum}.")
    return value


def _validate_profiles(profiles):
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("lod_profiles harus dictionary non-kosong.")
    normalized = {}
    for name, profile in profiles.items():
        if not isinstance(name, str) or not name or not isinstance(profile, dict):
            raise ValueError("Setiap profil LOD harus memiliki nama dan dictionary.")
        threshold = _finite_number(profile.get("min_projected_px"), f"{name}.min_projected_px", 0)
        factor = _finite_number(profile.get("density_factor"), f"{name}.density_factor", 0, 1)
        normalized[name] = {"min_projected_px": threshold, "density_factor": factor}
    thresholds = [p["min_projected_px"] for p in normalized.values()]
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Ambang min_projected_px harus unik.")
    return normalized


def _choose_lod(projected_px, importance, profiles):
    # Kepentingan menaikkan ukuran proyeksi efektif secara terbatas (0.75x–1.25x).
    effective = projected_px * (0.75 + 0.5 * importance)
    ordered = sorted(profiles.items(), key=lambda pair: pair[1]["min_projected_px"], reverse=True)
    for name, profile in ordered:
        if effective >= profile["min_projected_px"]:
            return name, profile["density_factor"], effective
    # Profil dengan ambang terendah menjadi fallback; profil bawaan menyediakan culled=0.
    name, profile = min(profiles.items(), key=lambda pair: pair[1]["min_projected_px"])
    return name, profile["density_factor"], effective


def rencana_kepadatan_adaptif(items, budget_units, device_profile=None, lod_profiles=None):
    """Buat rencana LOD deterministik di bawah anggaran biaya global.

    Setiap item memerlukan: id, projected_size_px, importance, base_count.
    `cost_per_element` opsional (default 1). `device_profile` dapat menyediakan
    `budget_units` dan `quality_scale` (0..2). Anggaran membatasi total
    allocated_count * cost_per_element; prioritas lebih tinggi dialokasikan dulu.
    """
    if not isinstance(items, (list, tuple)):
        raise ValueError("items harus list atau tuple.")
    if isinstance(budget_units, bool) or not isinstance(budget_units, int) or budget_units < 0:
        raise ValueError("budget_units harus integer non-negatif.")
    if device_profile is not None:
        if not isinstance(device_profile, dict):
            raise ValueError("device_profile harus dictionary.")
        if "budget_units" in device_profile:
            device_budget = device_profile["budget_units"]
            if isinstance(device_budget, bool) or not isinstance(device_budget, int) or device_budget < 0:
                raise ValueError("device_profile.budget_units harus integer non-negatif.")
            budget_units = min(budget_units, device_budget)
        quality_scale = _finite_number(device_profile.get("quality_scale", 1.0), "quality_scale", 0, 2)
    else:
        quality_scale = 1.0
    profiles = _validate_profiles(lod_profiles or _DEFAULT_PROFILES)

    normalized = []
    seen = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"items[{index}] harus dictionary.")
        ident = item.get("id")
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError(f"items[{index}].id harus teks non-kosong.")
        if ident in seen:
            raise ValueError(f"ID item duplikat: {ident}")
        seen.add(ident)
        projected = _finite_number(item.get("projected_size_px"), f"{ident}.projected_size_px", 0)
        importance = _finite_number(item.get("importance"), f"{ident}.importance", 0, 1)
        base_count = item.get("base_count")
        if isinstance(base_count, bool) or not isinstance(base_count, int) or base_count < 0:
            raise ValueError(f"{ident}.base_count harus integer non-negatif.")
        cost = item.get("cost_per_element", 1)
        if isinstance(cost, bool) or not isinstance(cost, int) or cost < 1:
            raise ValueError(f"{ident}.cost_per_element harus integer positif.")
        lod, factor, effective = _choose_lod(projected, importance, profiles)
        desired = min(base_count, int(math.floor(base_count * factor * quality_scale + 1e-12)))
        priority = importance * math.sqrt(effective + 1.0)
        normalized.append({"id": ident, "lod": lod, "projected_size_px": projected,
                           "effective_projected_size_px": effective, "importance": importance,
                           "base_count": base_count, "desired_count": desired,
                           "allocated_count": 0, "cost_per_element": cost,
                           "priority": priority})

    # Stable priority allocation; ID menjadi tie-break agar hasil dapat direproduksi.
    allocation_order = sorted(range(len(normalized)),
                              key=lambda i: (-normalized[i]["priority"], normalized[i]["id"]))
    remaining = budget_units
    for index in allocation_order:
        entry = normalized[index]
        affordable = remaining // entry["cost_per_element"]
        count = min(entry["desired_count"], affordable)
        entry["allocated_count"] = count
        remaining -= count * entry["cost_per_element"]

    for entry in normalized:
        entry["allocated_cost"] = entry["allocated_count"] * entry["cost_per_element"]
        entry["budget_limited"] = entry["allocated_count"] < entry["desired_count"]
        entry.pop("priority")

    total_desired = sum(x["desired_count"] * x["cost_per_element"] for x in normalized)
    total_allocated = sum(x["allocated_cost"] for x in normalized)
    return {
        "items": normalized,
        "budget_units": budget_units,
        "total_desired_cost": total_desired,
        "total_allocated_cost": total_allocated,
        "remaining_budget": budget_units - total_allocated,
        "budget_exceeded": total_allocated > budget_units,
        "quality_scale": quality_scale,
        "lod_profiles": {k: dict(v) for k, v in profiles.items()},
        "note": "Rencana LOD/kepadatan; tidak menghasilkan mesh dan tidak mengukur frame time perangkat secara langsung.",
    }
