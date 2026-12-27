import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "py"))
import acuan_astra
import alur
import figur

HEWAN = [k["kode"] for k in acuan_astra.muat()["karakter"] if k["bentuk"] == "hewan"]


def test_semua_acuan_hewan_punya_figur():
    assert len(HEWAN) == 26 and all(figur.ada(k) for k in HEWAN)


@pytest.mark.parametrize("kode", HEWAN)
def test_figur_utuh_dan_bergerak(kode):
    b = figur.bentuk(acuan_astra.cari(kode))
    m = alur.bangun({}, dict(mode3d="astra", acuan_astra=kode, gerak=True, gerakan=None, tinggi_cm=50))
    s = m["statistik"]
    assert s["tertutup_rapat"] and np.isfinite(m["v"]).all()
    assert s["acuan_astra"]["kode"] == kode and s["tampilan"] == []
    assert len(b["palet"]) <= 64 and np.allclose(b["bobot"].sum(1), 1)
    rig = m["rig"]
    assert len(rig["klip"]) == 1 + len(b["gerakan"]) and s["gerakan"] == len(b["gerakan"])


def test_pilihan_pose_dipakai():
    m = alur.bangun({}, dict(mode3d="astra", acuan_astra="SA-020", gerakan=["Walk", "Fly"]))
    assert m["statistik"]["gerakan"] == 1


def test_kelelawar_berkostum_tetap_mesin_orang():
    with pytest.raises(ValueError):
        alur.bangun({}, dict(mode3d="astra", acuan_astra="SA-014", keluarga="humanoid"))


def test_figur_mc():
    m = alur.bangun({}, dict(mode3d="astra", acuan_astra="SA-088", keluarga="humanoid", tinggi_cm=170))
    s = m["statistik"]
    assert s["tertutup_rapat"] and s["tulang"] == 17 and s["acuan_astra"]["kode"] == "SA-088"
    assert [k["nama"] for k in m["rig"]["klip"]][1:] == ["Idle", "Walk", "Run", "Jump", "Attack", "Crouch"]
    assert m["rig"]["properti"] == {}
