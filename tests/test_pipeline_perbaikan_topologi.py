import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import numpy as np
import audit_geometri as ag

class PipelinePerbaikanTopologiTests(unittest.TestCase):
    def test_cleanup_then_orientation_and_audit(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
        f = [[0,1,2],[1,2,3],[2,1,0]]  # duplicate + inconsistent winding
        r = ag.usulkan_perbaikan_topologi(v, f)
        self.assertTrue(r["safe_to_apply"])
        self.assertEqual(r["cleanup"]["removed_duplicate_faces"], [2])
        self.assertEqual(r["audit_after"]["topology"]["inconsistent_winding_edges"], 0)

    def test_does_not_mutate_inputs(self):
        v = np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
        f = np.array([[0,1,2],[1,2,3],[2,1,0]])
        vb, fb = v.copy(), f.copy()
        ag.usulkan_perbaikan_topologi(v, f)
        np.testing.assert_array_equal(v, vb)
        np.testing.assert_array_equal(f, fb)

    def test_nonmanifold_is_not_safe_to_apply(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]]
        f = [[0,1,2],[1,0,3],[0,1,4]]
        r = ag.usulkan_perbaikan_topologi(v, f)
        self.assertFalse(r["safe_to_apply"])
        self.assertIsNotNone(r["orientation_error"])

    def test_all_faces_removed_is_blocked(self):
        v = [[0,0,0],[1,0,0],[2,0,0]]
        r = ag.usulkan_perbaikan_topologi(v, [[0,1,2]])
        self.assertFalse(r["safe_to_apply"])
        self.assertEqual(r["status"], "tidak_ada_muka_tersisa")

    def test_report_contains_before_and_after_audit(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
        r = ag.usulkan_perbaikan_topologi(v, [[0,1,2],[1,2,3]])
        self.assertIn("audit_before", r)
        self.assertIn("audit_after", r)
        self.assertIn("boundary_edges", r["audit_after"]["topology"])

if __name__ == "__main__": unittest.main()
