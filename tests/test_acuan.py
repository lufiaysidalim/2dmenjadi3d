"""Database karakter Astra: lengkap, warna sah, gambar ada, dan pewarnaan menjaga mesh."""
import re
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "py"))
import acuan_astra  # noqa: E402

DATA = acuan_astra.muat()


def test_isi_database():
    kode = [k["kode"] for k in DATA["karakter"]]
    assert len(kode) == 34 and len(set(kode)) == 34
    for k in DATA["karakter"]:
        assert (AKAR / "data" / "astra_acuan" / f"{k['kode']}.jpg").exists(), k["kode"]
        assert k["bentuk"] in ("manusia", "hewan") and k["kata"]
        for bagian, warna in k["warna"].items():
            assert re.fullmatch(r"#[0-9a-f]{6}", warna), (k["kode"], bagian)


def test_bagi_muka_tetap_tertutup():
    # kubus tertutup dibagi 3×3: tiap rusuk tetap dipakai tepat dua muka
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    b = dict(v=v, q=q, kunci=["badan"] * 6, idx=np.zeros((8, 2), int), bobot=np.tile([1.0, 0.0], (8, 1)),
             nama=["akar"])
    acuan_astra._bagi(b, {"badan": 3})
    assert len(b["q"]) == 54 and len(b["v"]) == 56
    rusuk = {}
    for muka in b["q"]:
        for i in range(4):
            r = tuple(sorted((int(muka[i]), int(muka[(i + 1) % 4]))))
            rusuk[r] = rusuk.get(r, 0) + 1
    assert set(rusuk.values()) == {2}
    assert np.allclose(b["bobot"].sum(1), 1)
