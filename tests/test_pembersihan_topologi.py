import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import numpy as np
import audit_geometri as ag

class PembersihanTopologiTests(unittest.TestCase):
    def test_removes_duplicate_face_even_reversed(self):
        v=[[0,0,0],[1,0,0],[0,1,0],[0,0,1]]
        r=ag.bersihkan_muka_konservatif(v, [[0,1,2],[2,1,0],[0,1,3]])
        self.assertEqual(r['removed_duplicate_faces'], [1])
        self.assertEqual(r['remaining_face_count'], 2)

    def test_removes_repeated_index_face(self):
        v=[[0,0,0],[1,0,0],[0,1,0]]
        r=ag.bersihkan_muka_konservatif(v, [[0,1,1],[0,1,2]])
        self.assertEqual(r['removed_repeated_index_faces'], [0])
        self.assertEqual(r['remaining_face_count'], 1)

    def test_removes_zero_area_face(self):
        v=[[0,0,0],[1,0,0],[2,0,0],[0,1,0]]
        r=ag.bersihkan_muka_konservatif(v, [[0,1,2],[0,1,3]])
        self.assertEqual(r['removed_degenerate_area_faces'], [0])

    def test_does_not_mutate_vertices_or_faces(self):
        v=np.array([[0.,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,2],[2,1,0]])
        vb,fb=v.copy(),f.copy()
        ag.bersihkan_muka_konservatif(v,f)
        np.testing.assert_array_equal(v,vb)
        np.testing.assert_array_equal(f,fb)

    def test_rejects_invalid_face_indices(self):
        with self.assertRaisesRegex(ValueError, 'rentang'):
            ag.bersihkan_muka_konservatif([[0,0,0],[1,0,0],[0,1,0]], [[0,1,3]])

if __name__ == '__main__': unittest.main()
