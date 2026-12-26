import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import satwa_potong


class TestDeteksiLembarHewanKonservatif(unittest.TestCase):
    def test_manusia_dengan_senjata_mendatar_tidak_dianggap_hewan(self):
        m = np.zeros((240, 180), dtype=bool)
        # Siluet tubuh manusia tampak samping: tinggi dan relatif ramping.
        m[15:225, 78:101] = True
        m[40:70, 65:115] = True  # bahu/lengan
        m[65:75, 10:170] = True  # kapak/senjata yang melebar hanya pada sedikit baris
        m[220:238, 72:108] = True
        rasio = satwa_potong.rasio_samping_tubuh(m)
        self.assertIsNotNone(rasio)
        self.assertLess(rasio, 0.40)

    def test_hewan_berbadan_lebar_tetap_terdeteksi_lebar(self):
        m = np.zeros((220, 260), dtype=bool)
        m[55:155, 30:230] = True  # badan quadruped
        m[90:210, 45:75] = True
        m[90:210, 185:215] = True
        m[15:75, 80:180] = True
        rasio = satwa_potong.rasio_samping_tubuh(m)
        self.assertIsNotNone(rasio)
        self.assertGreater(rasio, 0.85)

    def test_mask_tidak_memadai_menghasilkan_none(self):
        self.assertIsNone(satwa_potong.rasio_samping_tubuh(np.zeros((50, 50), dtype=bool)))


if __name__ == "__main__":
    unittest.main()
