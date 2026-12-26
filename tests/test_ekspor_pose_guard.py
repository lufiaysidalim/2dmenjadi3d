import unittest
import numpy as np

import ekspor_pose


class TransformasiPoseGuardTests(unittest.TestCase):
    def test_matriks_menerima_transformasi_valid(self):
        m = ekspor_pose._matriks([1, 2, 3], [0, 0, 0, 2], [2, 3, 4])
        np.testing.assert_allclose(m[:3, 3], [1, 2, 3])
        np.testing.assert_allclose(np.linalg.norm(m[:3, :3], axis=0), [2, 3, 4])
        self.assertTrue(np.isfinite(m).all())

    def test_quaternion_dinormalisasi_secara_stabil(self):
        a = ekspor_pose._matriks([0, 0, 0], [0, 0, 0, 1e300])
        b = ekspor_pose._matriks([0, 0, 0], [0, 0, 0, 1])
        np.testing.assert_allclose(a, b)

    def test_menolak_quaternion_nol(self):
        with self.assertRaisesRegex(ValueError, "quaternion tidak boleh"):
            ekspor_pose._matriks([0, 0, 0], [0, 0, 0, 0])

    def test_menolak_vektor_transformasi_salah_dimensi(self):
        with self.assertRaisesRegex(ValueError, "translasi harus memiliki 3"):
            ekspor_pose._matriks([1, 2], [0, 0, 0, 1])

    def test_menolak_transformasi_non_finite(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            ekspor_pose._matriks([0, np.inf, 0], [0, 0, 0, 1])

    def test_menolak_data_kompleks_dan_boolean(self):
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ekspor_pose._matriks([0, 0, 0], [0, 0, 1j, 1])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ekspor_pose._matriks([True, False, True], [0, 0, 0, 1])

    def test_menolak_skala_nol_yang_meruntuhkan_sumbu(self):
        with self.assertRaisesRegex(ValueError, "skala transformasi tidak boleh nol"):
            ekspor_pose._matriks([0, 0, 0], [0, 0, 0, 1], [1, 0, 1])

    def test_hierarki_menerima_pohon_valid_dan_beberapa_root(self):
        np.testing.assert_array_equal(
            ekspor_pose._validasi_hierarki([-1, 0, 1, -1]), [-1, 0, 1, -1]
        )

    def test_hierarki_menolak_siklus_dua_sendi(self):
        with self.assertRaisesRegex(ValueError, "mengandung siklus"):
            ekspor_pose._validasi_hierarki([1, 0])

    def test_hierarki_menolak_self_parent(self):
        with self.assertRaisesRegex(ValueError, "dirinya sendiri"):
            ekspor_pose._validasi_hierarki([-1, 1])

    def test_hierarki_menolak_parent_di_luar_rentang(self):
        with self.assertRaisesRegex(ValueError, "di luar rentang"):
            ekspor_pose._validasi_hierarki([-1, 3])

    def test_hierarki_menolak_parent_pecahan_nonfinite_dan_boolean(self):
        for data in ([-1, 0.5], [-1, np.nan], [False, True]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                ekspor_pose._validasi_hierarki(data)

    def test_hierarki_menolak_tipe_kompleks_dan_object(self):
        for data in (np.array([-1, 0j]), np.array([-1, 0], dtype=object)):
            with self.subTest(dtype=data.dtype), self.assertRaisesRegex(ValueError, "numerik real"):
                ekspor_pose._validasi_hierarki(data)

    def test_hierarki_menerima_float_bulat(self):
        np.testing.assert_array_equal(ekspor_pose._validasi_hierarki([-1.0, 0.0]), [-1, 0])


if __name__ == "__main__":
    unittest.main()
