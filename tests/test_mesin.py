"""Uji mesin di Python biasa:  python tests/test_mesin.py [folder_keluaran]

Semua entri klasifikasi dibuat modelnya dari siluet buatan, lalu GLB-nya diperiksa.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

DASAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DASAR / "py"))
sys.path.insert(0, str(DASAR / "tests"))
import alur    # noqa: E402
import export  # noqa: E402
from contoh_bentuk import contoh  # noqa: E402

KELUAR = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if KELUAR:
    KELUAR.mkdir(parents=True, exist_ok=True)

daftar = json.loads((DASAR / "data" / "klasifikasi.json").read_text(encoding="utf-8"))
gagal = []
for e in daftar:
    opsi = {k: v for k, v in e.items()
            if k not in ("id", "l1", "l2", "l3", "contoh", "struktur", "gerak", "rig", "animasi", "catatan",
                         "keluarga", "foto", "gerakan")}
    try:
        m = alur.bangun({"depan": contoh(e["keluarga"], opsi)},
                        dict(keluarga=e["keluarga"], foto=e["foto"], opsi=opsi, gerakan=e["gerakan"],
                             poligon=3000, mutu=384, tekstur=512, topologi="quad", tinggi_cm=20,
                             cetakan=e.get("cetakan"), jenis_mobil=e.get("jenis_mobil"),
                             sudut="samping", kepala="kiri"))
        glb = export.glb(m)
        gltf = json.loads(glb[20:20 + struct.unpack("<I", glb[12:16])[0]])
        klip = [a["name"] for a in gltf.get("animations", [])]
        kurang = [g for g in e["gerakan"] if g not in klip]
        assert not kurang, f"gerakan hilang: {kurang}"
        assert m["statistik"]["tertutup_rapat"], "mesh tidak rapat"
        rig = m["rig"]
        assert np.isfinite(m["v"]).all()
        # tiap gerakan harus benar-benar menggerakkan sesuatu
        for c in rig["klip"][1:]:
            assert np.isfinite(c["rot"]).all() and np.isfinite(c["geser"]).all(), c["nama"]
            awal = rig["klip"][0]
            beda = max(np.abs(c["rot"] - awal["rot"][0]).max(), np.abs(c["geser"] - awal["geser"][0]).max(),
                       0 if c["skala"] is None else np.abs(c["skala"] - 1).max())
            assert beda > 1e-4, f"{c['nama']} tidak bergerak"
        print(f"{e['id']} {e['keluarga']:13} quad={m['statistik']['polygon']:5} sendi={len(rig['nama']):3} "
              f"bagian={m['statistik']['bagian']} gerakan={len(klip) - 1:2}")
        if KELUAR:
            (KELUAR / f"{e['id']}.glb").write_bytes(glb)
    except Exception as x:  # noqa: BLE001
        gagal.append((e["id"], e["keluarga"], repr(x)))
        print(e["id"], e["keluarga"], "GAGAL", repr(x))

print(f"\n{len(daftar) - len(gagal)}/{len(daftar)} lulus")
for g in gagal:
    print(g)
sys.exit(1 if gagal else 0)
