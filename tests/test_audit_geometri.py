import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import numpy as np
import audit_geometri as ag

class MeshAuditTests(unittest.TestCase):
    def test_complete_closed_mesh_structurally_valid(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        p=ag.audit_mesh(v,f,[2,2,2,2,2,2],ag.VIEWS,min_faces=4)
        self.assertEqual(p['status'],'structurally_valid')
        self.assertTrue(p['finite_vertices'])

    def test_missing_views_require_review(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        p=ag.audit_mesh(v,f,[2,2,2],['depan','kiri'])
        self.assertEqual(p['status'],'review')
        self.assertIn('atas',p['views_missing'])

    def test_complex_vertices_are_rejected_without_discarding_imaginary_part(self):
        v = np.array([[0+1j,0,0],[1,0,0],[0,1,0]])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.audit_mesh(v, [[0,1,2]], min_faces=1, require_views=False)

    def test_boolean_vertices_are_rejected(self):
        v = np.array([[False,False,False],[True,False,False],[False,True,False]], dtype=bool)
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.audit_mesh(v, [[0,1,2]], min_faces=1, require_views=False)

    def test_complex_face_indices_are_rejected_cleanly(self):
        v = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=float)
        f = np.array([[0+0j,1+0j,2+0j]])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.audit_mesh(v, f, min_faces=1, require_views=False)

    def test_complex_edge_counts_are_rejected_cleanly(self):
        v = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=float)
        counts = np.array([2+0j,2+0j,2+0j])
        with self.assertRaisesRegex(ValueError, "numerik real"):
            ag.audit_mesh(v, [[0,1,2]], edge_use_counts=counts, min_faces=1, require_views=False)

    def test_nonfinite_vertices_invalid(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,float('nan')]])
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        p=ag.audit_mesh(v,f)
        self.assertEqual(p['status'],'invalid')
        self.assertIn('verteks_non_finite',p['errors'])

    def test_out_of_range_face_index_invalid(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,9]])
        self.assertIn('indeks_face_di_luar_rentang',ag.audit_mesh(v,f)['errors'])

    def test_unsigned_face_index_is_range_checked_before_int64_cast(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]])
        # uint64 besar dapat overflow bila langsung di-cast ke int64.
        # Nilai sumber harus tetap dikenali sebagai indeks di luar rentang.
        f=np.array([[0,1,np.iinfo(np.uint64).max]],dtype=np.uint64)
        report=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertIn('indeks_face_di_luar_rentang',report['errors'])
        self.assertEqual(report['face_count'],1)

    def test_out_of_range_signed_int64_max_is_rejected_without_indexing(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]])
        f=np.array([[0,1,np.iinfo(np.int64).max]],dtype=np.int64)
        report=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertIn('indeks_face_di_luar_rentang',report['errors'])
        self.assertEqual(report['face_count'],1)

    def test_extreme_finite_coordinates_are_rejected_before_float64_overflow(self):
        # Koordinat finite masih dapat membuat cross product/luas overflow.
        # Audit harus menolak rentang numerik sebelum menghitung geometri.
        v=np.array([[0.0,0.0,0.0],[1e200,0.0,0.0],[0.0,1e200,0.0]])
        f=np.array([[0,1,2]])
        report=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertTrue(report['finite_vertices'])
        self.assertFalse(report['geometric_range_safe'])
        self.assertIsNone(report['bounds'])
        self.assertIn('skala_koordinat_di_luar_rentang_numerik',report['errors'])
        self.assertEqual(report['status'],'invalid')
        self.assertIsNone(report['topology']['degenerate_area_faces'])

    def test_normal_large_coordinates_remain_auditable(self):
        # Skala besar tetapi masih berada dalam rentang aman operasi luas.
        v=np.array([[0,0,0],[1e50,0,0],[0,1e50,0],[0,0,1e50]],float)
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        report=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertTrue(report['geometric_range_safe'])
        self.assertNotIn('skala_koordinat_di_luar_rentang_numerik',report['errors'])

    def test_open_mesh_requires_review(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        f=np.array([[0,2,1],[0,1,3]])
        p=ag.audit_mesh(v,f,[1,2,1],ag.VIEWS)
        self.assertIn('mesh_tidak_tertutup_manifold_sederhana',p['warnings'])


    def test_detects_duplicate_faces_and_unused_vertices(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[2,2,2]],float)
        f=np.array([[0,1,2],[2,1,0]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['duplicate_faces'],1)
        self.assertEqual(p['topology']['unreferenced_vertices'],1)
        self.assertIn('face_duplikat',p['warnings'])
        self.assertIn('verteks_tidak_dipakai',p['warnings'])

    def test_detects_disconnected_mesh_components(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[3,0,0],[4,0,0],[3,1,0]],float)
        f=np.array([[0,1,2],[3,4,5]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['connected_components'],2)
        self.assertIn('mesh_memiliki_komponen_terpisah',p['warnings'])

    def test_detects_degenerate_area_face(self):
        v=np.array([[0,0,0],[1,0,0],[2,0,0]],float)
        f=np.array([[0,1,2]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['degenerate_area_faces'],1)
        self.assertIn('face_area_degenerat',p['warnings'])


    def test_auto_detects_boundary_edges(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        f=np.array([[0,1,2]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['boundary_edges'],3)
        self.assertFalse(p['closed_by_edge_count'])
        self.assertIn('mesh_memiliki_sisi_batas',p['warnings'])

    def test_auto_detects_nonmanifold_edges(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]],float)
        f=np.array([[0,1,2],[1,0,3],[0,1,4]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['nonmanifold_edges'],1)
        self.assertIn('mesh_memiliki_sisi_nonmanifold',p['warnings'])

    def test_detects_zero_length_geometric_edge_with_distinct_indices(self):
        # Indeks berbeda, tetapi dua verteks menempati koordinat yang sama.
        v=np.array([[0,0,0],[0,0,0],[0,1,0],[1,0,0]],float)
        f=np.array([[0,1,2],[1,3,2]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['zero_length_edges'],1)
        self.assertIn('sisi_geometris_panjang_nol',p['warnings'])

    def test_zero_length_edge_tolerance_scales_with_mesh(self):
        # Skala koordinat sangat kecil tetap diperiksa secara relatif.
        v=np.array([[0,0,0],[0,0,0],[0,1e-9,0],[1e-9,0,0]],float)
        f=np.array([[0,1,2],[1,3,2]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['zero_length_edges'],1)


    def test_degenerate_area_threshold_is_scale_relative(self):
        # Segitiga valid berukuran nano tidak boleh dinilai degenerat hanya
        # karena luasnya lebih kecil dari ambang absolut lama.
        v=np.array([[0,0,0],[1e-9,0,0],[0,1e-9,0],[0,0,1e-9]],float)
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['degenerate_area_faces'],0)
        self.assertNotIn('face_area_degenerat',p['warnings'])

    def test_near_collinear_face_is_detected_relative_to_large_mesh_scale(self):
        v=np.array([[0,0,0],[1e6,0,0],[1e6,1e-10,0]],float)
        f=np.array([[0,1,2]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertEqual(p['topology']['degenerate_area_faces'],1)
        self.assertIn('face_area_degenerat',p['warnings'])

    def test_auto_detects_inconsistent_face_winding(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],float)
        # Kedua muka memakai sisi bersama (1,2) dengan arah sama.
        f=np.array([[0,1,2],[1,2,3]])
        p=ag.audit_mesh(v,f,views=ag.VIEWS,min_faces=1)
        self.assertGreaterEqual(p['topology']['inconsistent_winding_edges'],1)
        self.assertIn('orientasi_muka_tidak_konsisten',p['warnings'])

class ExternalEdgeCountCrossCheckTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=float)
        self.f = np.array([[0,1,2]], dtype=int)

    def test_external_counts_cannot_falsely_mark_open_mesh_closed(self):
        report = ag.audit_mesh(self.v, self.f, edge_use_counts=[2,2,2],
                               views=ag.VIEWS, min_faces=1)
        self.assertFalse(report['closed_by_edge_count'])
        self.assertFalse(report['topology']['external_edge_counts_match'])
        self.assertIn('edge_use_counts_tidak_cocok_dengan_faces', report['warnings'])

    def test_external_counts_match_is_reported_without_overriding_topology(self):
        report = ag.audit_mesh(self.v, self.f, edge_use_counts=[1,1,1],
                               views=ag.VIEWS, min_faces=1)
        self.assertTrue(report['topology']['external_edge_counts_match'])
        self.assertFalse(report['closed_by_edge_count'])

    def test_external_count_order_does_not_matter(self):
        report = ag.audit_mesh(self.v, self.f, edge_use_counts=[1,1,1],
                               views=ag.VIEWS, min_faces=1)
        self.assertTrue(report['topology']['external_edge_counts_match'])

    def test_detects_self_intersecting_bow_tie_quad(self):
        v = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['self_intersecting_quad_faces'], 1)
        self.assertIn('quad_self_intersecting', report['warnings'])

    def test_concave_quad_is_not_misclassified_as_self_intersecting(self):
        v = np.array([[0, 0, 0], [2, 0, 0], [0.7, 0.6, 0], [0, 2, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['self_intersecting_quad_faces'], 0)
        self.assertNotIn('quad_self_intersecting', report['warnings'])

    def test_triangles_report_no_quad_self_intersections(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['self_intersecting_quad_faces'], 0)

    def test_detects_warped_quad_without_rejecting_mesh(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.1], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['non_planar_quad_faces'], 1)
        self.assertGreater(report['topology']['max_quad_planarity_deviation'], 1e-4)
        self.assertIn('quad_non_planar', report['warnings'])
        self.assertEqual(report['status'], 'review')

    def test_planar_quad_is_not_flagged(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['non_planar_quad_faces'], 0)
        self.assertNotIn('quad_non_planar', report['warnings'])


    def test_detects_concave_quad_with_invalid_fixed_02_diagonal(self):
        # Poligon sederhana dan cekung; diagonal 0-2 berada di luar bagian
        # interior sehingga triangulasi tetap (0,1,2)+(0,2,3) terlipat.
        v = np.array([[0, 0, 0], [1, 0.5, 0], [2, 0, 0], [0, 2, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['self_intersecting_quad_faces'], 0)
        self.assertEqual(report['topology']['invalid_quad_02_diagonal_faces'], 1)
        self.assertIn('quad_triangulasi_diagonal_tidak_valid', report['warnings'])

    def test_valid_concave_quad_with_internal_02_diagonal_is_not_flagged(self):
        v = np.array([[0, 0, 0], [2, 0, 0], [0.7, 0.6, 0], [0, 2, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        self.assertEqual(report['topology']['invalid_quad_02_diagonal_faces'], 0)
        self.assertNotIn('quad_triangulasi_diagonal_tidak_valid', report['warnings'])

    def test_detects_quad_with_collapsed_triangle_on_fixed_diagonal(self):
        # Quad memiliki luas total yang tidak nol, tetapi tiga titik pertama
        # segaris sehingga segitiga (0,1,2) runtuh pada diagonal 0-2.
        v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        report = ag.audit_mesh(v, f, views=ag.VIEWS, min_faces=1)
        # Audit luas total muka tidak menandainya karena segitiga kedua sehat;
        # audit diagonal harus tetap menangkap segitiga pertama yang runtuh.
        self.assertEqual(report['topology']['degenerate_area_faces'], 0)
        self.assertEqual(report['topology']['invalid_quad_02_diagonal_faces'], 1)
        self.assertIn('quad_triangulasi_diagonal_tidak_valid', report['warnings'])

    def test_collapsed_quad_triangle_detection_is_scale_invariant(self):
        base = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        for scale in (1e-8, 1.0, 1e8):
            report = ag.audit_mesh(base * scale, f, views=ag.VIEWS, min_faces=1)
            self.assertEqual(report['topology']['invalid_quad_02_diagonal_faces'], 1)

    def test_segment_intersection_uses_linear_tolerance_for_bounds(self):
        # Koordinat linear memakai L, sedangkan orientasi memakai L^2.
        # Titik yang hanya sedikit di luar segmen harus tetap diperlakukan
        # sesuai toleransi linear, bukan toleransi luas.
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([1.0 + 5e-13, -1.0])
        d = np.array([1.0 - 5e-13, 1.0])
        self.assertTrue(ag._segmen_berpotongan_2d(
            a, b, c, d, toleransi=1e-24, toleransi_linear=1e-12))

    def test_segment_intersection_does_not_use_area_tolerance_as_distance(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([1.0 + 1e-8, -1.0])
        d = np.array([1.0 + 1e-8, 1.0])
        self.assertFalse(ag._segmen_berpotongan_2d(
            a, b, c, d, toleransi=1e-24, toleransi_linear=1e-12))

    def test_quad_planarity_detection_is_scale_invariant(self):
        base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.1], [0, 1, 0]], dtype=float)
        f = np.array([[0, 1, 2, 3]], dtype=int)
        for scale in (1e-8, 1.0, 1e8):
            report = ag.audit_mesh(base * scale, f, views=ag.VIEWS, min_faces=1)
            self.assertEqual(report['topology']['non_planar_quad_faces'], 1)

if __name__ == '__main__': unittest.main()
