"""Uji pemilihan pasangan tampak berbasis kualitas referensi."""
import sys
from pathlib import Path
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
import satwa


class TestDominansi(unittest.TestCase):
    def setUp(self):
        self.baik = np.zeros((220, 220), np.uint8)
        self.baik[20:200, 60:160] = 255
        self.buruk = np.zeros((220, 220), np.uint8)
        self.buruk[:12, :12] = 255

    def test_quality_can_change_close_geometric_ranking(self):
        luas = {"depan": 10.0, "samping": 9.5, "atas": 2.0}
        d = satwa.nilai_diagnostik_pasangan(
            {"depan": self.buruk, "kiri": self.baik, "atas": self.baik}, luas)
        self.assertEqual(satwa.kelompok_utama({}, luas, d), "samping")

    def test_near_tie_remains_balanced(self):
        luas = {"depan": 10.0, "samping": 10.1, "atas": 2.0}
        d = satwa.nilai_diagnostik_pasangan(
            {"depan": self.baik, "kiri": self.baik, "atas": self.baik}, luas)
        self.assertEqual(satwa.kelompok_utama({}, luas, d), "seimbang")

    def test_manual_override_is_preserved(self):
        luas = {"depan": 10.0, "samping": 9.0, "atas": 2.0}
        d = satwa.nilai_diagnostik_pasangan(
            {"depan": self.baik, "kiri": self.baik, "atas": self.baik}, luas)
        self.assertEqual(satwa.kelompok_utama({"dominan": "atas"}, luas, d), "atas")


if __name__ == "__main__":
    unittest.main()
