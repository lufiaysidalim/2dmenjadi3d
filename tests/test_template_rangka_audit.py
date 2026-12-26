import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py"))
import templat
from unittest.mock import patch
import numpy as np

class SkeletonTemplateAuditTests(unittest.TestCase):
    def test_all_registered_chain_templates_are_structurally_valid(self):
        report = templat.audit_struktur_template()
        self.assertEqual(report["status"], "valid", report)
        self.assertEqual(report["family_count"], len(templat.RANTAI))
        self.assertEqual(report["valid_family_count"], len(templat.RANTAI))

    def test_unknown_family_is_rejected(self):
        with self.assertRaises(ValueError):
            templat.audit_struktur_template("keluarga_tidak_ada")

    def test_options_are_evaluated_for_conditional_parts(self):
        report = templat.audit_struktur_template("laba", {"capit": True, "ekor": True})
        self.assertEqual(report["status"], "valid", report)


    def test_runtime_placement_rejects_invalid_template_before_silhouette_work(self):
        rusak = lambda opsi: [templat.rantai("rusak", "kaki", [(0.5, 0.5), (1.2, 0.7)])]
        with patch.dict(templat.RANTAI, {"rusak_uji": (rusak, (0.5, 0.5))}):
            with self.assertRaisesRegex(ValueError, "koordinat_di_luar_rentang"):
                templat.tata_rantai("rusak_uji", np.zeros((8, 8), dtype=np.uint8), {})

    def test_runtime_placement_rejects_unknown_family_cleanly(self):
        with self.assertRaisesRegex(ValueError, "tidak dikenal"):
            templat.tata_rantai("keluarga_tidak_ada", np.zeros((8, 8), dtype=np.uint8), {})

    def test_all_conditional_template_options_remain_valid(self):
        variasi = {
            "laba": [{}, {"capit": True, "ekor": True}],
            "serangga": [{}, {"antena": True}, {"capit": True, "sayap": True}],
            "kupu": [{}, {"sayap": 2}],
            "kepiting": [{}, {"capit": True}],
            "kaki4": [{}, {"kaki": "pendek", "ekor": "besar"}],
        }
        for keluarga, opsi_list in variasi.items():
            for opsi in opsi_list:
                with self.subTest(keluarga=keluarga, opsi=opsi):
                    laporan = templat.audit_struktur_template(keluarga, opsi)
                    self.assertEqual(laporan["status"], "valid", laporan)

    def test_report_does_not_claim_biological_accuracy(self):
        report = templat.audit_struktur_template("ikan")
        self.assertIn("bukan validasi anatomi biologis", report["families"][0]["note"])

    def test_runtime_rig_audit_accepts_valid_hierarchy_and_weights(self):
        report = templat.audit_hasil_penempatan_rangka(
            ["akar", "kaki"], [-1, 0],
            [[0, 0, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 0]],
            [[1, 0], [0.25, 0.75]], [[0, 0, 0], [1, 0, 0]])
        self.assertEqual(report["status"], "valid", report)

    def test_runtime_rig_audit_rejects_non_normalized_skinning(self):
        report = templat.audit_hasil_penempatan_rangka(
            ["akar", "kaki"], [-1, 0],
            [[0, 0, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 0]],
            [[0.8, 0.8]], [[0, 0, 0]])
        self.assertIn("jumlah_bobot_skinning_tidak_satu", report["issues"])

    def test_runtime_rig_audit_rejects_parent_cycle(self):
        report = templat.audit_hasil_penempatan_rangka(
            ["akar", "kaki"], [-1, 1],
            [[0, 0, 0], [0, 0, 0]], [[0, 0, 1], [0, 1, 0]],
            [[1, 0]], [[0, 0, 0]])
        self.assertIn("siklus_hierarki_bone", report["issues"])

if __name__ == "__main__":
    unittest.main()
