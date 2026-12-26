import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py'))
import rekonstruksi as r

class RekonstruksiPlanTests(unittest.TestCase):
    def test_astra_unknown_required_part_gets_inference_proposal(self):
        m = r.buat_manifest('astra', 'reptil', ['kepala','badan','ekor'], ['kiri'],
                            {'ekor': {'status':'unknown'}})
        ekor = next(x for x in m['parts'] if x['part']=='ekor')
        self.assertEqual(ekor['action'], 'buat_usulan_inferensi_anatomi_dan_tandai')
        self.assertEqual(len(m['views_missing']), 5)

    def test_detailed_does_not_silently_accept_inferred_part(self):
        m = r.buat_manifest('detailed', 'reptil', ['ekor'], ['depan'],
                            {'ekor': {'status':'inferred','source':'anatomi','confidence':.8}})
        self.assertFalse(m['mesh_ready'])
        self.assertIn('review', m['parts'][0]['action'])

    def test_quarantined_part_never_enters_mesh(self):
        m = r.buat_manifest('astra', 'burung', ['sayap'],
                            ['depan','belakang'],
                            {'sayap': {'status':'quarantined','source':'gambar','confidence':.4}})
        self.assertEqual(m['parts'][0]['action'], 'jangan_masukkan_ke_mesh')
        self.assertFalse(m['mesh_ready'])

    def test_observed_part_is_eligible(self):
        m = r.buat_manifest('astra', 'ikan', ['badan'],
                            ['depan','belakang','kiri','kanan','atas','bawah'],
                            {'badan': {'status':'observed','source':'gambar','confidence':.95}})
        self.assertTrue(m['mesh_ready'])

    def test_conflicting_evidence_is_quarantined(self):
        p = r.evaluasi_kandidat_bagian('ekor', .8, .9)
        self.assertEqual(p['status'], 'quarantined')

    def test_weak_evidence_remains_unknown(self):
        p = r.evaluasi_kandidat_bagian('duri', .4)
        self.assertEqual(p['status'], 'unknown')

    def test_invalid_view_rejected(self):
        with self.assertRaises(ValueError):
            r.buat_manifest('astra','ikan',['badan'],['diagonal'])

if __name__ == '__main__': unittest.main()
