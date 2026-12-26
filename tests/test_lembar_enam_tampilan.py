import os, sys, unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import lembar


class LembarEnamTampilanTests(unittest.TestCase):
    def test_panel_mapping_contains_all_six_orthographic_views(self):
        self.assertEqual(lembar.PAKAI, {
            "depan": 0, "belakang": 1, "atas": 2,
            "kiri": 3, "kanan": 4, "bawah": 5,
        })

    def test_extractor_retains_top_and_bottom_views(self):
        rgba = np.zeros((120, 160, 4), dtype=np.uint8)
        rgba[..., :3] = 180
        rgba[..., 3] = 255
        boxes = [(i * 10, 0, 10, 10) for i in range(12)]

        def fake_alpha(crop):
            out = np.zeros(crop.shape[:2], dtype=np.uint8)
            out[1:-1, 1:-1] = 255
            return out

        def fake_wajah(_):
            return None

        with patch.object(lembar, "kotak", return_value=boxes), \
             patch.object(lembar, "alpha", side_effect=fake_alpha), \
             patch.object(lembar, "_rapikan_tepi", side_effect=lambda c: c), \
             patch.object(lembar.wajah, "cari_dekat", side_effect=fake_wajah):
            views = lembar.tampilan(rgba, paksa=True)

        for name in ("depan", "belakang", "atas", "kiri", "kanan", "bawah"):
            self.assertIn(name, views)
            self.assertEqual(views[name].shape[2], 4)
            self.assertTrue(np.all(views[name][..., 3] > 127))
        self.assertIn("petak_bahan", views)
        self.assertEqual(views["petak_bahan"].ndim, 3)
        self.assertEqual(views["petak_bahan"].shape[2], 3)

    def test_extractor_keeps_front_back_side_compatibility(self):
        rgba = np.zeros((120, 160, 4), dtype=np.uint8)
        rgba[..., :3] = 180
        rgba[..., 3] = 255
        boxes = [(i * 10, 0, 10, 10) for i in range(12)]
        with patch.object(lembar, "kotak", return_value=boxes), \
             patch.object(lembar, "alpha", return_value=np.full((10, 10), 255, dtype=np.uint8)), \
             patch.object(lembar, "_rapikan_tepi", side_effect=lambda c: c), \
             patch.object(lembar.wajah, "cari_dekat", return_value=None):
            views = lembar.tampilan(rgba, paksa=True)
        self.assertTrue({"depan", "belakang", "kiri", "kanan", "atas", "bawah"} <= set(views))


if __name__ == "__main__":
    unittest.main()
