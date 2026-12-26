import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import numpy as np
import visual_hull as vh


def six(mask):
    return {k: mask.copy() for k in vh.VIEWS}


class VisualHullTests(unittest.TestCase):
    def test_six_full_masks_create_closed_box_like_hull(self):
        mask = np.ones((16, 16), dtype=np.uint8)
        r = vh.bangun_visual_hull(six(mask), 8)
        self.assertGreater(r["voxel_count"], 0)
        self.assertEqual(r["resolution"], 8)
        self.assertEqual(len(r["vertices"]), r["vertex_count"])
        self.assertEqual(len(r["faces"]), r["face_count"])
        self.assertGreater(r["face_count"], 0)

    def test_empty_intersection_is_rejected(self):
        masks = six(np.ones((12, 12), dtype=np.uint8))
        masks["belakang"][:] = 0
        with self.assertRaises(ValueError):
            vh.bangun_visual_hull(masks, 8)

    def test_missing_view_is_rejected(self):
        masks = six(np.ones((12, 12), dtype=np.uint8))
        del masks["atas"]
        with self.assertRaises(ValueError):
            vh.bangun_visual_hull(masks, 8)

    def test_resolution_bounds(self):
        with self.assertRaises(ValueError):
            vh.bangun_visual_hull(six(np.ones((8, 8), dtype=np.uint8)), 7)

    def test_nonfinite_mask_is_rejected(self):
        masks = six(np.ones((8, 8), dtype=float))
        masks["kiri"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            vh.bangun_visual_hull(masks, 8)

    def test_output_is_normalized_and_has_limitations(self):
        r = vh.bangun_visual_hull(six(np.ones((8, 8), dtype=np.uint8)), 8)
        v = np.asarray(r["vertices"])
        self.assertTrue(np.all(v >= -0.5))
        self.assertTrue(np.all(v <= 0.5))
        self.assertTrue(r["limitations"])

    def test_taubin_smoothing_returns_new_mesh_and_preserves_topology_counts(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        raw = vh.bangun_visual_hull(six(mask), 8)
        original = np.asarray(raw["vertices"], dtype=float).copy()
        smooth = vh.haluskan_mesh(raw["vertices"], raw["faces"], iterasi=3)
        self.assertEqual(len(smooth), len(raw["vertices"]))
        self.assertEqual(len(raw["faces"]), raw["face_count"])
        self.assertFalse(np.allclose(np.asarray(smooth), original))
        self.assertTrue(np.array_equal(np.asarray(raw["vertices"]), original))

    def test_visual_hull_optional_smoothing_metadata(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        raw = vh.bangun_visual_hull(six(mask), 8, penghalusan=2)
        self.assertEqual(raw["smoothing"]["method"], "taubin_validated")
        self.assertEqual(raw["smoothing"]["iterations"], 2)

    def test_smoothing_rejects_invalid_faces(self):
        with self.assertRaises(ValueError):
            vh.haluskan_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 4]])

    def test_smoothing_rejects_invalid_iteration_count(self):
        with self.assertRaises(ValueError):
            vh.haluskan_mesh([[0, 0, 0]], [], iterasi=51)


    def test_smoothing_validation_reports_quality_and_accepts_safe_candidate(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        raw = vh.bangun_visual_hull(six(mask), 8)
        report = vh.haluskan_mesh_tervalidasi(
            raw["vertices"], raw["faces"], iterasi=2
        )
        self.assertIn(report["status"], ("accepted", "rejected_original_preserved"))
        self.assertEqual(report["before"]["face_count"], len(raw["faces"]))
        self.assertIn("degenerate_faces", report["after"])
        self.assertTrue(np.isfinite(np.asarray(report["vertices"])).all())

    def test_smoothing_locks_open_boundary_vertices(self):
        vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0.2]]
        faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        result = np.asarray(vh.haluskan_mesh(
            vertices, faces, iterasi=3, kunci_batas=True
        ))
        self.assertTrue(np.allclose(result[:4], np.asarray(vertices[:4], dtype=float)))

    def test_validated_smoothing_rolls_back_when_displacement_limit_is_zero(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        raw = vh.bangun_visual_hull(six(mask), 8)
        report = vh.haluskan_mesh_tervalidasi(
            raw["vertices"], raw["faces"], iterasi=3, batas_pergeseran=0
        )
        self.assertFalse(report["accepted"])
        self.assertEqual(report["status"], "rejected_original_preserved")
        self.assertTrue(np.allclose(report["vertices"], raw["vertices"]))

    def test_quality_summary_detects_boundary_edges(self):
        report = vh.ringkasan_kualitas_mesh(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
        )
        self.assertEqual(report["boundary_edges"], 3)
        self.assertEqual(report["nonmanifold_edges"], 0)

    def test_visual_hull_returns_finite_vertex_normals(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        r = vh.bangun_visual_hull(six(mask), 8)
        normals = np.asarray(r["normals"], dtype=float)
        self.assertEqual(normals.shape, np.asarray(r["vertices"]).shape)
        self.assertTrue(np.isfinite(normals).all())
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 0
        self.assertTrue(np.allclose(lengths[valid], 1.0))
        self.assertEqual(r["normal_report"]["method"], "area_weighted_vertex_normals")

    def test_vertex_normals_respect_triangle_orientation(self):
        report = vh.hitung_normal_vertex(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
        )
        self.assertTrue(np.allclose(report["normals"], [[0, 0, 1]] * 3))
        self.assertEqual(report["valid_normal_count"], 3)

    def test_vertex_without_faces_has_zero_normal(self):
        report = vh.hitung_normal_vertex(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], [[0, 1, 2]]
        )
        self.assertEqual(report["zero_normal_vertices"], [3])
        self.assertEqual(report["normals"][3], [0.0, 0.0, 0.0])

    def test_face_normals_and_areas_are_calculated(self):
        report = vh.hitung_normal_muka(
            [[0, 0, 0], [2, 0, 0], [0, 2, 0]], [[0, 1, 2]]
        )
        self.assertTrue(np.allclose(report["face_normals"], [[0, 0, 1]]))
        self.assertAlmostEqual(report["face_areas"][0], 2.0)
        self.assertEqual(report["valid_face_normal_count"], 1)

    def test_degenerate_face_is_reported(self):
        report = vh.hitung_normal_muka(
            [[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]]
        )
        self.assertEqual(report["degenerate_faces"], [0])
        self.assertEqual(report["face_normals"], [[0.0, 0.0, 0.0]])

    def test_visual_hull_contains_face_normals_matching_face_count(self):
        r = vh.bangun_visual_hull(six(np.ones((10, 10), dtype=np.uint8)), 8)
        self.assertEqual(len(r["face_normals"]), r["face_count"])
        self.assertEqual(len(r["face_areas"]), r["face_count"])
        self.assertEqual(r["face_normal_report"]["face_count"], r["face_count"])

    def test_six_view_reprojection_report_exists(self):
        result = vh.bangun_visual_hull(six(np.ones((12, 12), dtype=np.uint8)), 8)
        report = result["silhouette_validation"]
        self.assertEqual(report["views_evaluated"], list(vh.VIEWS))
        self.assertEqual(set(report["per_view"]), set(vh.VIEWS))
        self.assertGreaterEqual(report["mean_iou"], 0.0)
        self.assertLessEqual(report["mean_iou"], 1.0)

    def test_consistent_full_masks_have_perfect_reprojection(self):
        report = vh.bangun_visual_hull(six(np.ones((12, 12), dtype=np.uint8)), 8)["silhouette_validation"]
        self.assertAlmostEqual(report["mean_iou"], 1.0)
        self.assertAlmostEqual(report["minimum_iou"], 1.0)

    def test_reprojection_metrics_are_bounded(self):
        report = vh.bangun_visual_hull(six(np.ones((16, 16), dtype=np.uint8)), 8)["silhouette_validation"]
        for item in report["per_view"].values():
            for key in ("iou", "precision", "recall"):
                self.assertGreaterEqual(item[key], 0.0)
                self.assertLessEqual(item[key], 1.0)

    def test_reprojection_detects_view_mismatch(self):
        masks = six(np.ones((12, 12), dtype=np.uint8))
        masks["belakang"][:, :3] = 0
        report = vh.bangun_visual_hull(masks, 8)["silhouette_validation"]
        self.assertLess(report["per_view"]["depan"]["recall"], 1.0)

    def test_alignment_audit_reports_six_views(self):
        r=vh.audit_konsistensi_mask_enam_tampilan(six(np.ones((12,12),dtype=np.uint8)))
        self.assertEqual(set(r['bounding_boxes']),set(vh.VIEWS)); self.assertEqual(r['status'],'consistent')

    def test_alignment_audit_detects_width_disagreement(self):
        masks=six(np.ones((20,20),dtype=np.uint8)); masks['depan'][:,:8]=0
        r=vh.audit_konsistensi_mask_enam_tampilan(masks,toleransi=0.10)
        self.assertEqual(r['status'],'review_required'); self.assertFalse(r['axis_consistency']['lebar_objek']['consistent'])

    def test_alignment_audit_integrated_in_builder(self):
        r=vh.bangun_visual_hull(six(np.ones((12,12),dtype=np.uint8)),8)
        self.assertIn('alignment_audit',r)

    def test_alignment_audit_requires_exact_six_views(self):
        masks=six(np.ones((12,12),dtype=np.uint8)); del masks['kanan']
        with self.assertRaises(ValueError): vh.audit_konsistensi_mask_enam_tampilan(masks)

    def test_alignment_audit_reports_center_consistency(self):
        r=vh.audit_konsistensi_mask_enam_tampilan(six(np.ones((16,16),dtype=np.uint8)))
        self.assertEqual(set(r["center_consistency"]), {"X", "Y", "Z"})
        self.assertTrue(all(x["consistent"] for x in r["center_consistency"].values()))

    def test_alignment_audit_detects_translated_view(self):
        masks=six(np.zeros((20,20),dtype=np.uint8))
        for m in masks.values(): m[5:15,5:15]=1
        masks["depan"][:]=0; masks["depan"][5:15,9:19]=1
        r=vh.audit_konsistensi_mask_enam_tampilan(masks,toleransi=0.10)
        self.assertIn("pergeseran pusat objek pada sumbu X",r["warnings"])
        self.assertFalse(r["center_consistency"]["X"]["consistent"])

    def test_edge_audit_flags_foreground_touching_frame(self):
        masks=six(np.zeros((16,16),dtype=np.uint8))
        for m in masks.values(): m[3:13,3:13]=1
        masks["depan"][:,0]=1
        report=vh.audit_mask_tepi_enam_tampilan(masks)
        self.assertEqual(report["status"],"review_required")
        self.assertIn("kiri",report["per_view"]["depan"]["touching_edges"])

    def test_edge_audit_accepts_clear_margins(self):
        masks=six(np.zeros((16,16),dtype=np.uint8))
        for m in masks.values(): m[3:13,3:13]=1
        report=vh.audit_mask_tepi_enam_tampilan(masks)
        self.assertEqual(report["status"],"clear")

    def test_edge_audit_integrated_into_visual_hull(self):
        masks=six(np.zeros((16,16),dtype=np.uint8))
        for m in masks.values(): m[3:13,3:13]=1
        result=vh.bangun_visual_hull(masks,8)
        self.assertIn("edge_audit",result)

    def test_edge_audit_rejects_invalid_margin(self):
        masks=six(np.ones((8,8),dtype=np.uint8))
        with self.assertRaises(ValueError): vh.audit_mask_tepi_enam_tampilan(masks,21)

    def test_edge_audit_requires_all_six_views(self):
        masks=six(np.ones((8,8),dtype=np.uint8)); del masks["atas"]
        with self.assertRaises(ValueError): vh.audit_mask_tepi_enam_tampilan(masks)


    def test_component_audit_single_component(self):
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[2:10, 2:10] = 1
        report = vh.audit_komponen_mask_enam_tampilan(six(mask))
        self.assertEqual(report["status"], "clear")
        self.assertEqual(report["per_view"]["depan"]["component_count"], 1)

    def test_component_audit_detects_fragmentation(self):
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[2:8, 2:8] = 1
        mask[12:14, 12:14] = 1
        report = vh.audit_komponen_mask_enam_tampilan(six(mask))
        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["per_view"]["depan"]["component_count"], 2)

    def test_component_audit_is_integrated_in_visual_hull(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        result = vh.bangun_visual_hull(six(mask), 8)
        self.assertIn("component_audit", result)
        self.assertEqual(result["component_audit"]["per_view"]["depan"]["component_count"], 1)

    def test_component_audit_does_not_modify_masks(self):
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[2:10, 2:10] = 1
        masks = six(mask)
        before = masks["depan"].copy()
        vh.audit_komponen_mask_enam_tampilan(masks)
        np.testing.assert_array_equal(masks["depan"], before)

    def test_component_audit_rejects_missing_view(self):
        masks = six(np.ones((12, 12), dtype=np.uint8))
        del masks["kanan"]
        with self.assertRaises(ValueError):
            vh.audit_komponen_mask_enam_tampilan(masks)



    def test_visual_hull_face_winding_points_outward(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        result = vh.bangun_visual_hull(six(mask), 8)
        vertices = np.asarray(result["vertices"], dtype=float)
        faces = np.asarray(result["faces"], dtype=int)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centers = tri.mean(axis=1)
        # For this centered convex solid, outward face normals have positive
        # dot product with the vector from the origin to each face centroid.
        orientation = np.einsum("ij,ij->i", normals, centers)
        self.assertTrue(np.all(orientation > 0.0))

    def test_visual_hull_winding_is_consistent_with_reported_face_normals(self):
        mask = np.ones((12, 12), dtype=np.uint8)
        result = vh.bangun_visual_hull(six(mask), 8)
        vertices = np.asarray(result["vertices"], dtype=float)
        faces = np.asarray(result["faces"], dtype=int)
        tri = vertices[faces]
        geometric = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        reported = np.asarray(result["face_normals"], dtype=float)
        dots = np.einsum("ij,ij->i", geometric, reported)
        self.assertTrue(np.all(dots > 0.0))

if __name__ == "__main__": unittest.main()
