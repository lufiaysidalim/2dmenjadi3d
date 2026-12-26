import os, sys, unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import satwa_potong


class SatwaPotongEnamTampilanTests(unittest.TestCase):
    def test_required_view_names_include_all_six_orthographic_directions(self):
        self.assertEqual(set(satwa_potong.NAMA_TAMPAK),
                         {"depan", "belakang", "atas", "bawah", "kiri", "kanan"})

    def test_sheet_extractor_keeps_top_and_bottom_masks_when_valid(self):
        # Exercise the final six-view assembly with mocked segmentation masks.
        rgba = np.zeros((30, 30, 4), dtype=np.uint8)
        rgba[..., :3] = 180
        rgba[..., 3] = 255
        boxes = [(0, 0, 30, 30) for _ in range(12)]
        yy, xx = np.ogrid[:30, :30]
        disk = (xx - 15) ** 2 + (yy - 15) ** 2 <= 12 ** 2
        masks = {name: disk.copy() for name in satwa_potong.NAMA_TAMPAK}
        detail = {"wajah_depan": np.zeros((30, 30, 3), dtype=np.uint8),
                  "bahan": np.zeros((30, 30, 3), dtype=np.uint8),
                  "kulit": np.zeros((30, 30, 3), dtype=np.uint8)}
        with patch.object(satwa_potong.lembar, "kotak", return_value=boxes), \
             patch.object(satwa_potong, "_sifat", return_value=(-30.0, 40.0)), \
             patch.object(satwa_potong, "topeng", return_value=disk.copy()), \
             patch.object(satwa_potong, "_porsi_abu", return_value=0.0), \
             patch.object(satwa_potong, "_tanpa_pendar", side_effect=lambda rgb, m, abu: m), \
             patch.object(satwa_potong, "_tanpa_kisi", side_effect=lambda rgb: rgb), \
             patch.object(satwa_potong, "_rapikan", side_effect=lambda m: m):
            result = satwa_potong.potong_lembar(rgba, True)
        self.assertIsNotNone(result)
        views = result[0]
        self.assertEqual(set(views), set(satwa_potong.NAMA_TAMPAK))
        for name in ("atas", "bawah"):
            self.assertEqual(views[name].shape[2], 4)
            self.assertTrue(np.any(views[name][..., 3] == 255))


if __name__ == "__main__":
    unittest.main()
