import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import template_anatomi as ta

class FamilyTemplateTests(unittest.TestCase):
    def test_family_registry_matches_satwa_config(self):
        families = ta.daftar_keluarga(os.path.join(os.path.dirname(__file__), '..', 'data', 'satwa.json'))
        self.assertGreaterEqual(len(families), 10)
        self.assertTrue(all(x['family'] for x in families))

    def test_lizard_requires_tail_and_four_legs(self):
        p = ta.validasi_template('kadal', ['kepala','torso'])
        self.assertIn('ekor', p['missing_required'])
        self.assertIn('kaki_depan_kiri', p['missing_required'])
        self.assertFalse(p['ready_for_review'])

    def test_turtle_shell_components_are_distinct(self):
        p = ta.validasi_template('kura', ['kepala','badan','karapas','plastron',
            'kaki_depan_kiri','kaki_depan_kanan','kaki_belakang_kiri','kaki_belakang_kanan'])
        self.assertTrue(p['ready_for_review'])

    def test_unknown_part_is_flagged_not_silently_accepted(self):
        p = ta.validasi_template('ikan', ['kepala','badan','sirip_ajaib'])
        self.assertIn('sirip_ajaib', p['unrecognized_parts'])
        self.assertFalse(p['ready_for_review'])

    def test_missing_family_rejected(self):
        with self.assertRaises(ValueError):
            ta.validasi_template('alien_unknown', [])

if __name__ == '__main__': unittest.main()
