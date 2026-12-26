import unittest
import numpy as np

import satwa
import templat


class TestAuditSkinningSparse(unittest.TestCase):
    def test_sparse_top4_dikonversi_ke_dense_untuk_audit(self):
        indeks = np.array([[0, 2, 1, 3], [3, 1, 0, 2]], dtype=np.int64)
        bobot = np.array([[0.7, 0.1, 0.15, 0.05],
                          [0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
        dense = satwa._bobot_padat(indeks, bobot, 4)
        self.assertEqual(dense.shape, (2, 4))
        self.assertTrue(np.allclose(dense.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(dense[0], [0.7, 0.15, 0.1, 0.05]))

    def test_dense_weights_diterima_validator_rig(self):
        nama = ["root", "child"]
        induk = np.array([-1, 0], dtype=np.int32)
        pos = np.array([[0, 0, 0], [0, 1, 0]], dtype=float)
        ujung = np.array([[0, 0.2, 0], [0, 1.2, 0]], dtype=float)
        vertices = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]], dtype=float)
        indeks = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [1, 0, 1, 0]])
        bobot = np.array([[0.8, 0.2, 0, 0], [0.6, 0.4, 0, 0], [0.3, 0.7, 0, 0]], dtype=np.float32)
        dense = satwa._bobot_padat(indeks, bobot, 2)
        hasil = templat.audit_hasil_penempatan_rangka(nama, induk, pos, ujung, dense, vertices)
        self.assertEqual(hasil["status"], "valid")


if __name__ == "__main__":
    unittest.main()
