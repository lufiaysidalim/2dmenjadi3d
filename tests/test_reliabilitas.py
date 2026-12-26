import sys
from pathlib import Path
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
import reliabilitas

class TestReliabilitas(unittest.TestCase):
    def test_empty_mask_invalid(self):
        q = reliabilitas.nilai(np.zeros((100, 100), np.uint8))
        self.assertEqual(q["score"], 0)
        self.assertEqual(q["level"], "invalid")

    def test_valid_object_returns_score(self):
        a = np.zeros((240, 160), np.uint8)
        a[20:220, 40:120] = 255
        q = reliabilitas.nilai(a)
        self.assertIn(q["level"], {"good", "review", "poor"})
        self.assertGreaterEqual(q["score"], 0)
        self.assertLessEqual(q["score"], 100)
        self.assertEqual(q["components"], 1)


    def test_pair_score_uses_quality_conservatively(self):
        good = np.zeros((220, 220), np.uint8)
        good[20:200, 60:160] = 255
        poor = np.zeros((220, 220), np.uint8)
        # Objek kecil dan menyentuh tepi: kualitas lebih rendah.
        poor[0:12, 0:12] = 255
        d = reliabilitas.nilai_pasangan(
            {"depan": poor, "kiri": good, "atas": good},
            {"depan": 10.0, "samping": 9.5, "atas": 2.0},
        )
        self.assertIn("depan", d["view_quality"])
        self.assertGreater(d["view_quality"]["kiri"], d["view_quality"]["depan"])
        self.assertGreater(d["pair_scores"]["samping"]["score"],
                           d["pair_scores"]["depan"]["score"])
        self.assertGreaterEqual(d["confidence"], 0.0)
        self.assertLessEqual(d["confidence"], 1.0)

    def test_pair_score_keeps_missing_views_visible(self):
        d = reliabilitas.nilai_pasangan({}, {"depan": 4.0, "samping": 0.0, "atas": 0.0})
        self.assertEqual(d["view_quality"], {})
        self.assertEqual(d["pair_scores"]["depan"]["views"], [])
        self.assertEqual(d["pair_scores"]["depan"]["score"], 2.8)

    def test_wrong_shape_raises(self):
        with self.assertRaises(ValueError):
            reliabilitas.nilai(np.zeros(100, np.uint8), 20, 20)

if __name__ == "__main__":
    unittest.main()
