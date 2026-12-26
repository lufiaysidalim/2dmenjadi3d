import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import audit_rekonstruksi as ar

class AuditRekonstruksiTests(unittest.TestCase):
    def test_empty_mask_invalid(self):
        r = ar.audit_tampilan(np.zeros((128, 128), dtype=np.uint8))
        self.assertEqual(r['status'], 'invalid')

    def test_small_detached_component_is_quarantined(self):
        m = np.zeros((160, 160), dtype=np.uint8)
        m[30:130, 50:110] = 255
        m[10:13, 10:13] = 255
        r = ar.audit_tampilan(m)
        self.assertIn('komponen_terpisah_perlu_verifikasi', r['anomalies'])
        self.assertTrue(r['quarantined_component_indices'])

    def test_edge_touch_flags_possible_crop(self):
        m = np.zeros((128, 128), dtype=np.uint8)
        m[0:100, 40:80] = 255
        r = ar.audit_tampilan(m)
        self.assertIn('kemungkinan_terpotong_di_tepi', r['anomalies'])

    def test_astra_uses_reconstructed_anatomy_as_truth(self):
        p = ar.kebijakan_rekonstruksi('astra')
        self.assertEqual(p['source_of_truth'], 'model_anatomi_rekonstruksi')
        self.assertEqual(len(p['views']), 6)
        self.assertTrue(p['single_shared_mesh'])

    def test_detailed_does_not_invent_hidden_parts(self):
        p = ar.kebijakan_rekonstruksi('detailed')
        self.assertIn('jangan_mengarang', p['hidden_parts'])

    def test_missing_views_are_reported_not_fabricated(self):
        m = np.zeros((128, 128), dtype=np.uint8); m[20:100, 20:100] = 255
        r = ar.audit_semua_tampilan({'depan': m})
        self.assertEqual(len(r['missing_views']), 5)
        self.assertEqual(r['status'], 'review')

    def test_part_provenance(self):
        p = ar.laporan_bagian('ekor', 'inferred', 'anatomi', .72, 'tertutup pada foto')
        self.assertEqual(p['status'], 'inferred')

    def test_six_view_preflight_ready_with_six_distinct_masks(self):
        imgs = {}
        for i, name in enumerate(ar.VIEWS):
            m = np.zeros((128, 128, 4), dtype=np.uint8)
            m[20+i:100, 25:90] = [80+i, 120, 160, 255]
            imgs[name] = m
        r = ar.audit_referensi_enam_tampilan(imgs)
        self.assertTrue(r["ready_for_reconstruction"])
        self.assertEqual(r["status"], "ready_for_reconstruction")

    def test_six_view_preflight_detects_missing_and_exact_duplicates(self):
        m = np.zeros((128, 128, 4), dtype=np.uint8)
        m[20:100, 20:100] = [120, 120, 120, 255]
        r = ar.audit_referensi_enam_tampilan({"depan": m, "belakang": m.copy()})
        self.assertEqual(len(r["missing_views"]), 4)
        self.assertEqual(r["exact_duplicate_groups"], [["depan", "belakang"]])
        self.assertFalse(r["ready_for_reconstruction"])

    def test_six_view_preflight_flags_low_resolution_and_empty_mask(self):
        low = np.zeros((64, 64, 4), dtype=np.uint8)
        low[10:50, 10:50, 3] = 255
        empty = np.zeros((128, 128, 4), dtype=np.uint8)
        r = ar.audit_referensi_enam_tampilan({"depan": low, "belakang": empty})
        self.assertIn("resolusi_di_bawah_ambang", r["views"]["depan"]["anomalies"])
        self.assertEqual(r["views"]["belakang"]["status"], "invalid")

    def test_six_view_preflight_rejects_unknown_view_name(self):
        r = ar.audit_referensi_enam_tampilan({"diagonal": np.ones((128,128), dtype=np.uint8)})
        self.assertEqual(r["unknown_view_names"], ["diagonal"])
        self.assertFalse(r["ready_for_reconstruction"])

if __name__ == '__main__': unittest.main()
