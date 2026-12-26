import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import template_anatomi as ta

class ProvenanceAuditTests(unittest.TestCase):
    def test_observed_parts_can_be_eligible_but_unknown_required_blocks(self):
        p = ta.audit_provenance('kadal', [
            {'name':'kepala','status':'observed','source':'gambar','confidence':.95},
            {'name':'torso','status':'observed','source':'gambar','confidence':.9},
            {'name':'ekor','status':'unknown'}])
        self.assertIn('ekor', p['missing_required'])
        self.assertFalse(p['ready_for_mesh_review'])

    def test_inferred_is_not_treated_as_observed(self):
        parts = [{'name':n,'status':'observed','source':'gambar'} for n in
                 ['kepala','torso','kaki_depan_kiri','kaki_depan_kanan',
                  'kaki_belakang_kiri','kaki_belakang_kanan']]
        parts.append({'name':'ekor','status':'inferred','source':'anatomi','confidence':.8})
        p = ta.audit_provenance('kaki4', parts)
        self.assertIn('ekor', p['inferred_required_review'])
        self.assertFalse(p['ready_for_mesh_review'])

    def test_quarantined_component_excluded(self):
        p = ta.audit_provenance('kadal', [{'name':'ekor','status':'quarantined','source':'gambar'}])
        tail = next(x for x in p['parts'] if x['name']=='ekor')
        self.assertEqual(tail['mesh_action'], 'exclude')
        self.assertIn('ekor', p['quarantined_required'])

    def test_optional_unknown_does_not_block_required_review(self):
        names = ['kepala','torso','kaki_depan_kiri','kaki_depan_kanan',
                 'kaki_belakang_kiri','kaki_belakang_kanan','ekor']
        parts = [{'name':n,'status':'observed','source':'manual'} for n in names]
        p = ta.audit_provenance('kaki4', parts)
        self.assertTrue(p['ready_for_mesh_review'])
        self.assertGreater(p['counts']['unknown'], 0)

    def test_duplicate_and_invalid_confidence_rejected(self):
        with self.assertRaises(ValueError):
            ta.audit_provenance('kadal',[{'name':'ekor'},{'name':'ekor'}])
        with self.assertRaises(ValueError):
            ta.audit_provenance('kadal',[{'name':'ekor','confidence':1.5}])

if __name__ == '__main__': unittest.main()
