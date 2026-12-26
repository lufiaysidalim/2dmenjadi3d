import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import numpy as np
import audit_geometri as ag

class OrientasiMeshTests(unittest.TestCase):
    def test_makes_adjacent_faces_consistent(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
        f = [[0,1,2],[1,2,3]]  # sisi bersama searah
        r = ag.orientasikan_muka(v, f)
        self.assertTrue(r['safe_to_apply'])
        self.assertEqual(r['inconsistent_winding_edges'], 0)
        self.assertEqual(r['changed_faces'], 1)

    def test_closed_tetrahedron_oriented_outward(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
        f = [[0,2,1],[0,1,3],[0,3,2],[1,2,3]]
        f[0] = f[0][::-1]
        r = ag.orientasikan_muka(v, f)
        self.assertEqual(r['boundary_edges'], 0)
        self.assertEqual(r['inconsistent_winding_edges'], 0)
        self.assertTrue(r['outward_orientation_guaranteed'])

    def test_open_mesh_only_claims_local_consistency(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
        r = ag.orientasikan_muka(v, [[0,1,2],[1,2,3]])
        self.assertEqual(r['open_components'], 1)
        self.assertFalse(r['outward_orientation_guaranteed'])

    def test_rejects_nonmanifold_edges(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]]
        f = [[0,1,2],[1,0,3],[0,1,4]]
        with self.assertRaisesRegex(ValueError, 'non-manifold'):
            ag.orientasikan_muka(v, f)

    def test_rejects_noninteger_indices(self):
        v = [[0,0,0],[1,0,0],[0,1,0]]
        with self.assertRaisesRegex(ValueError, 'bilangan bulat'):
            ag.orientasikan_muka(v, [[0,1.5,2]])

    def test_rejects_complex_vertices_without_silent_cast(self):
        v = np.array([[0+1j,0,0],[1,0,0],[0,1,0]])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.orientasikan_muka(v, [[0,1,2]])

    def test_rejects_complex_face_indices_cleanly(self):
        v = [[0,0,0],[1,0,0],[0,1,0]]
        f = np.array([[0+0j,1+0j,2+0j]])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.orientasikan_muka(v, f)

    def test_does_not_mutate_input(self):
        v = [[0,0,0],[1,0,0],[0,1,0],[1,1,0]]
        f = np.array([[0,1,2],[1,2,3]])
        before = f.copy()
        ag.orientasikan_muka(v, f)
        np.testing.assert_array_equal(f, before)

if __name__ == '__main__': unittest.main()
