import unittest
import numpy as np

import mesher


class TestKonsistensiTampakAtas(unittest.TestCase):
    def _bentuk_dummy(self):
        obj = mesher.Bentuk.__new__(mesher.Bentuk)
        obj.audit_tampilan = {}
        obj.buang_serpih = False
        return obj

    def test_tampak_atas_diterima_jika_rasio_selaras(self):
        obj = self._bentuk_dummy()
        mask = np.zeros((40, 80), np.uint8)
        mask[2:38, 2:78] = 255  # rasio sekitar 2.1
        hasil = obj._gabung_atas({"atas": np.dstack([mask, mask, mask, mask])}, 80, 38)
        self.assertIsNotNone(hasil)
        self.assertEqual(obj.audit_tampilan["atas"]["status"], "diterima")

    def test_tampak_atas_ditolak_jika_rasio_pose_tidak_selaras(self):
        obj = self._bentuk_dummy()
        mask = np.zeros((70, 70), np.uint8)
        mask[2:68, 2:68] = 255  # hampir persegi, padahal rasio model 2:1
        hasil = obj._gabung_atas({"atas": np.dstack([mask, mask, mask, mask])}, 80, 40)
        self.assertIsNone(hasil)
        self.assertEqual(obj.audit_tampilan["atas"]["status"], "ditolak_konsistensi")
        self.assertGreater(obj.audit_tampilan["atas"]["selisih_relatif"], 0.18)

    def test_tampilan_atas_dan_bawah_dapat_diseleksi_terpisah(self):
        obj = self._bentuk_dummy()
        good = np.zeros((40, 80), np.uint8); good[2:38, 2:78] = 255
        bad = np.zeros((70, 70), np.uint8); bad[2:68, 2:68] = 255
        hasil = obj._gabung_atas({
            "atas": np.dstack([bad, bad, bad, bad]),
            "bawah": np.dstack([good, good, good, good])
        }, 80, 38)
        self.assertIsNotNone(hasil)
        self.assertEqual(obj.audit_tampilan["atas"]["status"], "ditolak_konsistensi")
        self.assertEqual(obj.audit_tampilan["bawah"]["status"], "diterima")

    def test_humanoid_tidak_memakai_atas_bawah_sebagai_footprint(self):
        obj = self._bentuk_dummy()
        obj.buang_serpih = True
        mask = np.ones((40, 80), np.uint8) * 255
        rgba = np.dstack([mask, mask, mask, mask])
        hasil = obj._gabung_atas({"atas": rgba, "bawah": rgba}, 80, 40)
        self.assertIsNone(hasil)
        self.assertEqual(obj.audit_tampilan["atas"]["status"], "tidak_digunakan")
        self.assertEqual(obj.audit_tampilan["bawah"]["status"], "tidak_digunakan")


if __name__ == "__main__":
    unittest.main()
