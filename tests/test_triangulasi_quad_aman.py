import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import export


class TestTriangulasiQuadAman(unittest.TestCase):
    def test_quad_cekung_memilih_diagonal_valid_13(self):
        vertices = np.array([[0, 0, 0], [1, 0.3, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
        faces = np.array([[0, 1, 2, 3]], dtype=np.int64)
        pilih = export._pilih_diagonal_quad(vertices, faces)
        self.assertTrue(bool(pilih[0]))
        tri, _ = export._segitiga({"v": vertices, "muka": faces,
                                   "uv": np.zeros((1, 4, 2), dtype=float)})
        self.assertEqual(tri.tolist(), [[0, 1, 3], [1, 2, 3]])

    def test_quad_planar_konveks_tetap_memilih_diagonal_terpendek_jika_skor_seimbang(self):
        vertices = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], dtype=float)
        faces = np.array([[0, 1, 2, 3]], dtype=np.int64)
        pilih = export._pilih_diagonal_quad(vertices, faces)
        # kedua diagonal valid; diagonal 1-3 dan 0-2 sama panjang, tie stabil ke 0-2
        self.assertFalse(bool(pilih[0]))

    def test_triangle_input_tidak_diubah(self):
        vertices = np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
        faces = np.array([[0,1,2]],dtype=np.int64)
        uv = np.zeros((1,3,2),dtype=float)
        tri, tex = export._segitiga({"v":vertices,"muka":faces,"uv":uv})
        self.assertTrue(np.array_equal(tri,faces))
        self.assertTrue(np.array_equal(tex,uv))


if __name__ == "__main__":
    unittest.main()
