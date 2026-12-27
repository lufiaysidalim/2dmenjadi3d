"""Registry template anatomi keluarga dari data/satwa.json.

Registry ini mengatur spesifikasi awal dan pemeriksaan kelengkapan; bukan
segmentasi semantik atau generator mesh otomatis. Template tetap perlu
divalidasi per spesies sebelum dijadikan sumber geometri.
"""
import json
import os

# Bagian minimum adalah daftar audit, bukan instruksi untuk memaksakan geometri.
FAMILI = {
    "kaki4": {
        "parts": ["kepala", "torso", "kaki_depan_kiri", "kaki_depan_kanan",
                  "kaki_belakang_kiri", "kaki_belakang_kanan", "ekor"],
        "optional": ["telinga", "moncong", "cakar"],
        "views_priority": ["samping", "depan", "atas"],
        "checks": ["empat_kaki_terpisah", "keseimbangan_torso", "pangkal_ekor"],
    },
    "primata": {
        "parts": ["kepala", "torso", "lengan_kiri", "lengan_kanan",
                  "kaki_kiri", "kaki_kanan", "tangan_kiri", "tangan_kanan"],
        "optional": ["ekor", "telinga", "jari"],
        "views_priority": ["depan", "samping", "belakang"],
        "checks": ["rentang_lengan", "telapak_tangan", "mobilitas_bahu"],
    },
    "katak": {
        "parts": ["kepala", "badan", "kaki_depan_kiri", "kaki_depan_kanan",
                  "kaki_belakang_kiri", "kaki_belakang_kanan"],
        "optional": ["jari_kaki", "kantung_suara"],
        "views_priority": ["atas", "samping", "depan"],
        "checks": ["proporsi_kaki_belakang", "bentuk_kepala", "selaput_jari"],
    },
    "kadal": {
        "parts": ["kepala", "torso", "ekor", "kaki_depan_kiri",
                  "kaki_depan_kanan", "kaki_belakang_kiri", "kaki_belakang_kanan"],
        "optional": ["cakar", "duri", "lipatan_kulit"],
        "views_priority": ["atas", "samping", "depan"],
        "checks": ["kontinuitas_ekor", "lebar_torso", "posisi_kaki"],
    },
    "kura": {
        "parts": ["kepala", "badan", "karapas", "plastron",
                  "kaki_depan_kiri", "kaki_depan_kanan",
                  "kaki_belakang_kiri", "kaki_belakang_kanan"],
        "optional": ["ekor", "cakar"],
        "views_priority": ["atas", "samping", "bawah"],
        "checks": ["ketebalan_cangkang", "hubungan_karapas_plastron"],
    },
    "burung": {
        "parts": ["kepala", "badan", "paruh", "sayap_kiri", "sayap_kanan",
                  "ekor", "kaki_kiri", "kaki_kanan"],
        "optional": ["jambul", "bulu"],
        "views_priority": ["samping", "depan", "atas"],
        "checks": ["rentang_sayap", "ketebalan_sayap", "posisi_paruh"],
    },
    "burung_darat": {
        "parts": ["kepala", "badan", "paruh", "sayap_kiri", "sayap_kanan",
                  "kaki_kiri", "kaki_kanan"],
        "optional": ["ekor", "jambul", "bulu"],
        "views_priority": ["samping", "depan", "atas"],
        "checks": ["keseimbangan_berdiri", "panjang_kaki", "rentang_sayap"],
    },
    "ikan": {
        "parts": ["kepala", "badan", "sirip_punggung", "sirip_dada_kiri",
                  "sirip_dada_kanan", "sirip_perut", "sirip_ekor"],
        "optional": ["barbel", "sungut", "duri"],
        "views_priority": ["samping", "atas", "depan"],
        "checks": ["kontinuitas_badan", "ketebalan_sirip", "simetri_bilateral"],
    },
    "paus": {
        "parts": ["kepala", "badan", "sirip_dada_kiri", "sirip_dada_kanan",
                  "sirip_punggung", "sirip_ekor"],
        "optional": ["lubang_sembur", "lipatan"],
        "views_priority": ["samping", "atas", "depan"],
        "checks": ["proporsi_kepala", "bentuk_sirip_ekor", "volume_badan"],
    },
    "pari": {
        "parts": ["kepala", "badan_pipih", "sirip_dada_kiri",
                  "sirip_dada_kanan", "ekor"],
        "optional": ["sirip_perut", "duri_ekor"],
        "views_priority": ["atas", "depan", "samping"],
        "checks": ["bentuk_cakram", "ketebalan_badan", "pangkal_ekor"],
    },
    "belut": {
        "parts": ["kepala", "badan_memanjang", "ekor"],
        "optional": ["sirip", "insang"],
        "views_priority": ["samping", "atas", "depan"],
        "checks": ["kontinuitas_tubuh", "kelengkungan", "ketebalan"],
    },
    "laba": {
        "parts": ["prosoma", "abdomen", "kaki_1_kiri", "kaki_1_kanan",
                  "kaki_2_kiri", "kaki_2_kanan", "kaki_3_kiri",
                  "kaki_3_kanan", "kaki_4_kiri", "kaki_4_kanan"],
        "optional": ["pedipalpus", "taring"],
        "views_priority": ["atas", "depan", "samping"],
        "checks": ["delapan_kaki", "segmentasi_kaki", "sambungan_prosoma"],
    },
}


def _load_config(path=None):
    path = path or os.path.join(os.path.dirname(__file__), "..", "data", "satwa.json")
    try:
        with open(path, encoding="utf8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"keluarga": {}, "jenis": {}}


def daftar_keluarga(path=None):
    cfg = _load_config(path)
    result = []
    for family, defaults in cfg.get("keluarga", {}).items():
        spec = FAMILI.get(family, {})
        result.append({
            "family": family,
            "cara_bentuk": defaults.get("cara", "rangka"),
            "rangka": defaults.get("rangka"),
            "parts_required": list(spec.get("parts", [])),
            "parts_optional": list(spec.get("optional", [])),
            "priority_views": list(spec.get("views_priority", ["depan", "samping", "atas"])),
            "validation_checks": list(spec.get("checks", [])),
            "template_status": "defined" if spec else "needs_template",
        })
    return result


def validasi_template(family, observed_parts, path=None):
    known = {x["family"]: x for x in daftar_keluarga(path)}
    if family not in known:
        raise ValueError("Keluarga tidak ditemukan pada konfigurasi satwa.")
    spec = known[family]
    observed = set(observed_parts or [])
    required = set(spec["parts_required"])
    missing = sorted(required - observed)
    extra = sorted(observed - required - set(spec["parts_optional"]))
    return {
        "family": family,
        "required": spec["parts_required"],
        "missing_required": missing,
        "unrecognized_parts": extra,
        "ready_for_review": not missing and not extra and spec["template_status"] == "defined",
        "template_status": spec["template_status"],
        "checks": spec["validation_checks"],
        "warning": "Kelengkapan label tidak membuktikan anatomi benar; perlu inspeksi geometri dan bukti.",
    }



def audit_provenance(family, parts, path=None):
    """Audit bagian anatomi beserta status bukti; tidak menyamakan label dengan fakta.

    parts: daftar {"name": str, "status": observed|inferred|quarantined|unknown,
                   "source": gambar|anatomi|manual|tidak_ada, "confidence": 0..1}.
    """
    spec = {x["family"]: x for x in daftar_keluarga(path)}.get(family)
    if spec is None:
        raise ValueError("Keluarga tidak ditemukan pada konfigurasi satwa.")
    if not isinstance(parts, list):
        raise ValueError("parts harus berupa daftar objek bagian.")
    valid_status = {"observed", "inferred", "quarantined", "unknown"}
    valid_source = {"gambar", "anatomi", "manual", "tidak_ada"}
    by_name = {}
    for item in parts:
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError("Setiap bagian harus memiliki name.")
        name = str(item["name"])
        status = item.get("status", "unknown")
        source = item.get("source", "tidak_ada")
        confidence = float(item.get("confidence", 0.0))
        if status not in valid_status:
            raise ValueError("Status provenance tidak valid: " + str(status))
        if source not in valid_source:
            raise ValueError("Sumber provenance tidak valid: " + str(source))
        if not 0 <= confidence <= 1:
            raise ValueError("confidence harus berada pada rentang 0..1.")
        if name in by_name:
            raise ValueError("Nama bagian duplikat: " + name)
        by_name[name] = {"name": name, "status": status, "source": source,
                         "confidence": confidence, "reason": str(item.get("reason", ""))}
    required = set(spec["parts_required"])
    optional = set(spec["parts_optional"])
    known = required | optional
    records = []
    for name in sorted(known):
        item = by_name.get(name, {"name": name, "status": "unknown",
                                  "source": "tidak_ada", "confidence": 0.0, "reason": ""})
        item = dict(item)
        item["required"] = name in required
        if item["status"] == "quarantined":
            item["mesh_action"] = "exclude"
        elif item["status"] == "observed" and item["source"] in {"gambar", "manual"}:
            item["mesh_action"] = "eligible_with_provenance"
        elif item["status"] == "inferred":
            item["mesh_action"] = "review_before_mesh"
        else:
            item["mesh_action"] = "hold_unknown"
        records.append(item)
    unrecognized = sorted(set(by_name) - known)
    missing_required = [x["name"] for x in records if x["required"] and x["status"] == "unknown"]
    quarantined_required = [x["name"] for x in records if x["required"] and x["status"] == "quarantined"]
    inferred_required = [x["name"] for x in records if x["required"] and x["status"] == "inferred"]
    ready = (not missing_required and not quarantined_required and
             not inferred_required and not unrecognized and
             all(x["mesh_action"] == "eligible_with_provenance"
                 for x in records if x["required"]))
    return {
        "family": family, "parts": records,
        "missing_required": missing_required,
        "inferred_required_review": inferred_required,
        "quarantined_required": quarantined_required,
        "unrecognized_parts": unrecognized,
        "counts": {
            "observed": sum(x["status"] == "observed" for x in records),
            "inferred": sum(x["status"] == "inferred" for x in records),
            "quarantined": sum(x["status"] == "quarantined" for x in records),
            "unknown": sum(x["status"] == "unknown" for x in records),
        },
        "ready_for_mesh_review": ready,
        "policy": "Hanya observed yang eligible; inferred wajib ditinjau; quarantined dikeluarkan; unknown tidak dikarang.",
        "warning": "Audit label/provenance bukan segmentasi gambar atau validasi geometri 3D."
    }



def buat_rencana_rekonstruksi(mode, family, available_views, evidence=None, path=None):
    """Satukan template keluarga dan manifest rekonstruksi berbasis provenance.

    Fungsi ini menghasilkan rencana dan gerbang kesiapan, bukan geometri mesh.
    """
    import rekonstruksi
    registry = {x["family"]: x for x in daftar_keluarga(path)}
    if family not in registry:
        raise ValueError("Keluarga tidak ditemukan pada konfigurasi satwa.")
    spec = registry[family]
    evidence = evidence or {}
    names = list(spec["parts_required"]) + list(spec["parts_optional"])
    manifest = rekonstruksi.buat_manifest(
        mode, family,
        [{"name": n, "required": n in spec["parts_required"]} for n in names],
        available_views, evidence
    )
    audit = audit_provenance(family, [
        {"name": n, **(evidence.get(n, {}) if isinstance(evidence.get(n, {}), dict) else {})}
        for n in names if n in evidence
    ], path)
    # Readiness dibuat konservatif: template wajib, provenance, dan cakupan tampilan.
    required_template_defined = spec["template_status"] == "defined" and bool(spec["parts_required"])
    observed_required = all(
        next(x for x in manifest["parts"] if x["part"] == n)["status"] == "observed"
        for n in spec["parts_required"]
    )
    views_complete = len(manifest["views_missing"]) == 0
    return {
        "mode": mode, "family": family,
        "template": spec,
        "manifest": manifest,
        "provenance_audit": audit,
        "gates": {
            "template_defined": required_template_defined,
            "all_required_parts_observed": observed_required,
            "six_views_available": views_complete,
            "no_required_part_quarantined": not audit["quarantined_required"],
        },
        "ready_for_geometry_review": (
            required_template_defined and observed_required and views_complete
            and not audit["quarantined_required"] and not audit["unrecognized_parts"]
        ),
        "not_a_mesh": True,
        "warning": "Rencana ini menghubungkan template dan bukti; belum melakukan segmentasi semantik, rekonstruksi geometri, atau pengukuran similarity."
    }
