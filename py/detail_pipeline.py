"""Jembatan tervalidasi antara katalog detail generik dan perencana LOD.

Modul ini menggabungkan validasi instance keluarga detail dengan perencanaan
kepadatan adaptif. Ia menghasilkan rencana, bukan mesh, material, atau draw call.
"""
from __future__ import annotations
from copy import deepcopy

try:
    from .adaptive_density import rencana_kepadatan_adaptif
except ImportError:  # dukungan impor langsung dari folder py
    from adaptive_density import rencana_kepadatan_adaptif


def rencana_lod_instansi(catalog, instances, budget_units, device_profile=None, lod_profiles=None):
    """Validasi instance katalog lalu alokasikan kepadatan detail secara deterministik.

    Setiap instance memerlukan `id`, `family_id`, `parameters`,
    `projected_size_px`, `importance`, dan `base_count`. `cost_per_element`
    opsional. Input tidak dimutasi; output menandai bahwa geometri belum dibuat.
    """
    if not hasattr(catalog, "instantiate") or not callable(catalog.instantiate):
        raise ValueError("catalog harus menyediakan metode instantiate().")
    if not isinstance(instances, (list, tuple)):
        raise ValueError("instances harus list atau tuple.")

    validated = []
    planner_items = []
    seen = set()
    for index, raw in enumerate(instances):
        if not isinstance(raw, dict):
            raise ValueError(f"instances[{index}] harus dictionary.")
        required = ("id", "family_id", "parameters", "projected_size_px", "importance", "base_count")
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValueError(f"instances[{index}] kehilangan field: {missing}")
        ident = raw["id"]
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError(f"instances[{index}].id harus teks non-kosong.")
        if ident in seen:
            raise ValueError(f"ID instance duplikat: {ident}")
        seen.add(ident)
        if not isinstance(raw["family_id"], str) or not raw["family_id"].strip():
            raise ValueError(f"{ident}.family_id harus teks non-kosong.")
        # Catalog performs schema/type/range/default validation for the family.
        contract = catalog.instantiate(raw["family_id"], deepcopy(raw["parameters"]))
        if contract.get("geometry_generated") is not False:
            raise ValueError("Kontrak katalog harus menyatakan geometry_generated=False.")
        validated.append({"id": ident, "family_id": raw["family_id"], "contract": contract})
        planner_item = {key: raw[key] for key in
                        ("id", "projected_size_px", "importance", "base_count")}
        if "cost_per_element" in raw:
            planner_item["cost_per_element"] = raw["cost_per_element"]
        planner_items.append(planner_item)

    plan = rencana_kepadatan_adaptif(
        planner_items, budget_units, device_profile=device_profile, lod_profiles=lod_profiles
    )
    by_id = {entry["id"]: entry for entry in validated}
    for item in plan["items"]:
        source = by_id[item["id"]]
        item["family_id"] = source["family_id"]
        item["instance_contract"] = deepcopy(source["contract"])
        item["geometry_generated"] = False
    plan["integration_status"] = "validated_plan_only"
    plan["note"] = (
        "Instance keluarga detail telah divalidasi dan kepadatannya direncanakan; "
        "mesh, material, renderer, dan frame time belum dihasilkan atau diintegrasikan."
    )
    return plan
