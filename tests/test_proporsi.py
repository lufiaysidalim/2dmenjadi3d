"""Panduan proporsi Astra: template harus konsisten dengan dirinya sendiri."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "py"))
import proporsi  # noqa: E402

DATA = proporsi.muat()


@pytest.mark.parametrize("nama", ["dewasa", "anak"])
def test_jumlah_bagian_sama_dengan_jumlah_kepala(nama):
    t = DATA["manusia"][nama]
    assert 1 + t["leher"] + t["torso"] + t["panggul"] + t["kaki"] == pytest.approx(t["kepala_total"], abs=0.05)


def test_rentang_hewan_dan_rujukan_jenis():
    for kelompok, isi in DATA["hewan"].items():
        for nama, (bawah, atas) in isi.items():
            assert 0 <= bawah < atas, (kelompok, nama)
    for tujuan in list(DATA["jenis"].values()) + list(DATA["rangka"].values()):
        assert tujuan in DATA["hewan"] or tujuan in DATA["manusia"]
