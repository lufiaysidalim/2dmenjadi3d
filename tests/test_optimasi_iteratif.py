import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import optimasi_iteratif as oi

class IterativeOptimizationTests(unittest.TestCase):
    def setUp(self): self.base = {v: 90.0 for v in oi.VIEWS}
    def test_compound_target_matches_spec(self):
        self.assertAlmostEqual(oi.target_berikutnya(90), 90.9, places=6)
        self.assertAlmostEqual(oi.target_berikutnya(90.9), 91.809, places=6)
        self.assertAlmostEqual(oi.target_berikutnya(91.809), 92.72709, places=6)
    def test_accepts_improvement_without_regression(self):
        after = dict(self.base, depan=91)
        self.assertTrue(oi.evaluasi_kandidat(self.base, after)["diterima"])
    def test_rejects_any_view_regression(self):
        after = dict(self.base, depan=92, kiri=89.99)
        result = oi.evaluasi_kandidat(self.base, after)
        self.assertFalse(result["diterima"])
        self.assertIn("kiri", result["regresi"])
    def test_all_six_views_must_pass(self):
        scores = dict(self.base, bawah=89.9)
        self.assertFalse(oi.status_siklus(scores, 90)["selesai"])
    def test_requires_exactly_six_views(self):
        with self.assertRaises(ValueError): oi.validasi_skor({"depan": 90})

if __name__ == "__main__": unittest.main()
