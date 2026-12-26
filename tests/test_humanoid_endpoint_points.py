import unittest
from types import SimpleNamespace

import alur


class TestHumanoidEndpointPoints(unittest.TestCase):
    def test_endpoint_dipertahankan_setelah_pembuatan_rangka(self):
        r = SimpleNamespace(P={"kepala": [0.0, 1.0, 0.0]})
        posisi = {
            "kepala": [0.0, 1.0, 0.0],
            "kepala_atas": [0.0, 1.2, 0.0],
            "ujung_tanganA": [-0.5, 0.8, 0.0],
            "ujung_kakiA": [-0.1, 0.0, 0.0],
        }
        hasil = alur._pertahankan_titik_ujung(r, posisi)
        self.assertIs(hasil, r)
        self.assertEqual(hasil.P["kepala_atas"], [0.0, 1.2, 0.0])
        self.assertIn("ujung_tanganA", hasil.P)
        self.assertIn("ujung_kakiA", hasil.P)


if __name__ == "__main__":
    unittest.main()
