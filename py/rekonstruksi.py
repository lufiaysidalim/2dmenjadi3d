"""Perencana rekonstruksi anatomi berbasis bukti dan keluarga.

Tidak membuat mesh dan tidak mengklaim memahami semantik gambar. Modul ini
membuat manifest yang dapat dipakai UI/engine berikutnya untuk memisahkan
observasi, inferensi, anomali, dan bagian yang belum diketahui.
"""
from audit_rekonstruksi import VIEWS, laporan_bagian

STATUS = {"observed", "inferred", "quarantined", "unknown"}
MODES = {"astra", "detailed"}


def buat_manifest(mode, family, parts, available_views, evidence=None):
    mode = str(mode).lower()
    if mode not in MODES:
        raise ValueError("mode harus 'astra' atau 'detailed'")
    if not family or not str(family).strip():
        raise ValueError("family wajib diisi")
    views = sorted(set(available_views))
    invalid = set(views) - set(VIEWS)
    if invalid:
        raise ValueError(f"Nama tampilan tidak dikenal: {sorted(invalid)}")
    evidence = evidence or {}
    manifest = []
    for part in parts:
        if isinstance(part, str):
            name, required = part, True
        else:
            name, required = part["name"], bool(part.get("required", True))
        item = evidence.get(name, {})
        status = item.get("status", "unknown")
        source = item.get("source", "tidak_ada")
        confidence = float(item.get("confidence", 0.0))
        if status not in STATUS:
            raise ValueError(f"Status tidak valid untuk {name}: {status}")
        if source not in {"gambar", "anatomi", "manual", "tidak_ada"}:
            raise ValueError(f"Sumber tidak valid untuk {name}: {source}")
        if mode == "detailed" and status == "inferred":
            # Detailed tidak boleh diam-diam mengubah inferensi menjadi fakta.
            action = "tampilkan_sebagai_inferensi_dan_minta_review"
        elif status == "quarantined":
            action = "jangan_masukkan_ke_mesh"
        elif status == "unknown" and mode == "astra" and required:
            action = "buat_usulan_inferensi_anatomi_dan_tandai"
        elif status == "unknown" and required:
            action = "tandai_kekurangan_referensi"
        else:
            action = "boleh_dipakai_dengan_provenance"
        manifest.append({
            "part": name, "required": required, "status": status,
            "source": source, "confidence": confidence, "action": action,
            "reason": str(item.get("reason", "")),
        })
    return {
        "mode": mode, "family": str(family), "views_observed": views,
        "views_missing": [v for v in VIEWS if v not in views],
        "single_shared_mesh": True,
        "parts": manifest,
        "mesh_ready": all(x["action"] == "boleh_dipakai_dengan_provenance"
                          for x in manifest if x["required"]),
        "must_review": any(x["action"] != "boleh_dipakai_dengan_provenance"
                           for x in manifest),
        "policy": ("rekonstruksi model anatomi; gambar sebagai bukti karakteristik"
                   if mode == "astra" else
                   "gambar terverifikasi sebagai acuan; bagian tersembunyi tidak dikarang"),
    }


def evaluasi_kandidat_bagian(nama, kandidat, bukti_lawan=None, ambang=0.65):
    """Tentukan perlakuan kandidat bagian; konflik bukti memaksa karantina."""
    if not 0 <= float(ambang) <= 1:
        raise ValueError("ambang harus 0..1")
    kandidat = float(kandidat)
    if not 0 <= kandidat <= 1:
        raise ValueError("keyakinan harus 0..1")
    lawan = float(bukti_lawan or 0)
    if not 0 <= lawan <= 1:
        raise ValueError("bukti_lawan harus 0..1")
    if lawan >= ambang and kandidat >= ambang:
        status, alasan = "quarantined", "bukti saling bertentangan"
    elif kandidat >= ambang:
        status, alasan = "inferred", "inferensi cukup kuat; tetap bukan observasi langsung"
    else:
        status, alasan = "unknown", "bukti belum cukup"
    return laporan_bagian(nama, status, "anatomi" if status == "inferred" else "tidak_ada",
                           kandidat, alasan)
