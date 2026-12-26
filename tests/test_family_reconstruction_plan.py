import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import template_anatomi as ta

class FamilyReconstructionPlanTests(unittest.TestCase):
    def setUp(self):
        self.required = ['kepala','torso','kaki_depan_kiri','kaki_depan_kanan',
                         'kaki_belakang_kiri','kaki_belakang_kanan','ekor']
        self.evidence = {n:{'status':'observed','source':'gambar','confidence':.95}
                         for n in self.required}

    def test_full_evidence_and_six_views_opens_geometry_review_gate(self):
        p = ta.buat_rencana_rekonstruksi('astra','kaki4',
            ['depan','belakang','kiri','kanan','atas','bawah'],self.evidence)
        self.assertTrue(p['ready_for_geometry_review'])
        self.assertTrue(all(p['gates'].values()))
        self.assertTrue(p['not_a_mesh'])

    def test_missing_view_blocks_gate(self):
        p = ta.buat_rencana_rekonstruksi('astra','kaki4',
            ['depan','kiri','atas'],self.evidence)
        self.assertFalse(p['gates']['six_views_available'])
        self.assertFalse(p['ready_for_geometry_review'])

    def test_inferred_required_part_does_not_pass_observed_gate(self):
        evidence=dict(self.evidence)
        evidence['ekor']={'status':'inferred','source':'anatomi','confidence':.8}
        p=ta.buat_rencana_rekonstruksi('astra','kaki4',
            ['depan','belakang','kiri','kanan','atas','bawah'],evidence)
        self.assertFalse(p['gates']['all_required_parts_observed'])
        self.assertFalse(p['ready_for_geometry_review'])

    def test_quarantined_required_part_blocks_gate(self):
        evidence=dict(self.evidence)
        evidence['ekor']={'status':'quarantined','source':'gambar','confidence':.2}
        p=ta.buat_rencana_rekonstruksi('detailed','kaki4',
            ['depan','belakang','kiri','kanan','atas','bawah'],evidence)
        self.assertFalse(p['gates']['no_required_part_quarantined'])

    def test_unknown_family_rejected(self):
        with self.assertRaises(ValueError):
            ta.buat_rencana_rekonstruksi('astra','unlisted',[],{})

if __name__ == '__main__': unittest.main()
