import unittest
import numpy as np
import pose

class TestAuditDeformasiMesh(unittest.TestCase):
    def test_deformasi_rigid_valid(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        b=a+np.array([0,0,2])
        r=pose.audit_deformasi_mesh(a,b,[[0,1,2]])
        self.assertEqual(r['status'],'valid')
        self.assertEqual(r['collapsed_faces'],0)

    def test_face_kolaps_terdeteksi(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        b=np.array([[0,0,0],[1,0,0],[2,0,0]],float)
        r=pose.audit_deformasi_mesh(a,b,[[0,1,2]])
        self.assertEqual(r['status'],'review_required')
        self.assertIn('face_kolaps_setelah_deformasi',r['issues'])

    def test_bentuk_tidak_cocok_ditolak(self):
        r=pose.audit_deformasi_mesh(np.zeros((3,3)),np.zeros((2,3)))
        self.assertEqual(r['status'],'review_required')

    def test_non_finite_ditolak(self):
        a=np.zeros((3,3)); b=a.copy(); b[0,0]=np.nan
        r=pose.audit_deformasi_mesh(a,b)
        self.assertIn('vertex_tidak_finite',r['issues'])

    def test_tanpa_face_hanya_audit_vertex(self):
        a=np.zeros((2,3)); b=a.copy(); b[1,0]=1
        r=pose.audit_deformasi_mesh(a,b)
        self.assertEqual(r['status'],'valid')
        self.assertGreater(r['max_displacement'],0)

    def test_quad_diperiksa_dengan_dua_segitiga(self):
        a=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
        b=a+np.array([0,0,1])
        r=pose.audit_deformasi_mesh(a,b,[[0,1,2,3]])
        self.assertEqual(r['status'],'valid')
        self.assertEqual(r['face_count'],1)
        self.assertAlmostEqual(r['min_area_ratio'],1.0)

    def test_perubahan_luas_ekstrem_terdeteksi(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        b=np.array([[0,0,0],[100,0,0],[0,1,0]],float)
        r=pose.audit_deformasi_mesh(a,b,[[0,1,2]])
        self.assertIn('luas_face_mengembang_ekstrem',r['issues'])
        self.assertGreater(r['max_area_ratio'],20)

    def test_indeks_face_desimal_ditolak_tanpa_pemotongan(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        r=pose.audit_deformasi_mesh(a,a,[[0,1.5,2]])
        self.assertIn('indeks_face_bukan_bilangan_bulat',r['issues'])

    def test_format_face_tidak_dikenal_ditolak(self):
        a=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        r=pose.audit_deformasi_mesh(a,a,[[0,1]])
        self.assertIn('format_face_tidak_valid',r['issues'])


class TestSkinningIntegerVertexPrecision(unittest.TestCase):
    def _rangka_minimal(self, vertices):
        # Bangun objek minimal untuk menguji inti LBS tanpa ketergantungan
        # pada template anatomi atau pose produksi.
        r = pose.Rangka.__new__(pose.Rangka)
        r.v = np.asarray(vertices)
        r.ji = np.zeros((len(vertices), 1), dtype=np.int64)
        r.jw = np.ones((len(vertices), 1), dtype=np.float64)
        r.v_penuh = r.v.copy()
        r.ji_penuh = r.ji.copy()
        r.jw_penuh = r.jw.copy()
        joint = pose.SENDI[0]
        r.P = {joint: np.zeros(3, dtype=np.float64)}
        return r, joint

    def test_integer_vertices_menghasilkan_deformasi_float_tanpa_truncation(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.int32)
        r, joint = self._rangka_minimal(vertices)
        rot = np.eye(3, dtype=np.float64)
        translasi = np.array([0.25, 0.5, 0.75])
        hasil = r.kulit({joint: rot}, {joint: translasi})
        self.assertTrue(np.issubdtype(hasil.dtype, np.floating))
        np.testing.assert_allclose(hasil, vertices.astype(float) + translasi)

    def test_mode_penuh_juga_mempertahankan_presisi_float(self):
        vertices = np.array([[2, 1, 0], [0, 3, 1]], dtype=np.int64)
        r, joint = self._rangka_minimal(vertices)
        rot = np.eye(3, dtype=np.float64)
        translasi = np.array([-0.125, 0.375, 0.625])
        hasil = r.kulit({joint: rot}, {joint: translasi}, penuh=True)
        self.assertEqual(hasil.dtype, np.float64)
        np.testing.assert_allclose(hasil, vertices.astype(float) + translasi)

if __name__ == '__main__': unittest.main()


class TestAuditBobotSkinning(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0,0,0],[1,0,0],[0,1,0]], float)
        self.idx = np.zeros((3,2), dtype=int)
        self.w = np.array([[1,0],[0.7,0.3],[0.2,0.8]], float)

    def test_bobot_normal_valid(self):
        r=pose.audit_bobot_skinning(self.v,self.idx,self.w)
        self.assertEqual(r["status"],"valid")
        self.assertEqual(r["zero_weight_vertices"],0)

    def test_bobot_negatif_ditolak(self):
        w=self.w.copy(); w[0]=[1.2,-0.2]
        r=pose.audit_bobot_skinning(self.v,self.idx,w)
        self.assertIn("bobot_negatif",r["issues"])

    def test_vertex_tanpa_bobot_ditolak(self):
        w=self.w.copy(); w[1]=[0,0]
        r=pose.audit_bobot_skinning(self.v,self.idx,w)
        self.assertIn("vertex_tanpa_bobot",r["issues"])

    def test_jumlah_bobot_tidak_normal_ditolak(self):
        w=self.w.copy(); w[2]=[0.2,0.2]
        r=pose.audit_bobot_skinning(self.v,self.idx,w)
        self.assertIn("jumlah_bobot_tidak_normal",r["issues"])

    def test_indeks_sendi_di_luar_rentang(self):
        idx=self.idx.copy(); idx[0,0]=len(pose.SENDI)
        r=pose.audit_bobot_skinning(self.v,idx,self.w)
        self.assertIn("indeks_sendi_di_luar_rentang",r["issues"])

    def test_jumlah_vertex_dan_bobot_harus_cocok(self):
        r=pose.audit_bobot_skinning(self.v,self.idx[:2],self.w[:2])
        self.assertIn("jumlah_bobot_tidak_sama_dengan_vertex",r["issues"])

    def test_indeks_pecahan_ditolak(self):
        idx=self.idx.astype(float); idx[0,0]=0.5
        r=pose.audit_bobot_skinning(self.v,idx,self.w)
        self.assertIn("indeks_sendiri_tidak_bulat",r["issues"])

    def test_bobot_kompleks_ditolak_tanpa_membuang_bagian_imajiner(self):
        w=self.w.astype(complex); w[0,0]=1+2j
        r=pose.audit_bobot_skinning(self.v,self.idx,w)
        self.assertIn("tipe_bobot_tidak_valid",r["issues"])

    def test_indeks_sendi_kompleks_ditolak(self):
        idx=self.idx.astype(complex); idx[0,0]=0+1j
        r=pose.audit_bobot_skinning(self.v,idx,self.w)
        self.assertIn("tipe_indeks_sendi_tidak_valid",r["issues"])

    def test_bobot_boolean_ditolak(self):
        r=pose.audit_bobot_skinning(self.v,self.idx,np.ones((3,2),dtype=bool))
        self.assertIn("tipe_bobot_tidak_valid",r["issues"])

    def test_vertex_object_ditolak(self):
        v=self.v.astype(object)
        r=pose.audit_bobot_skinning(v,self.idx,self.w)
        self.assertIn("tipe_vertex_bukan_numerik_real",r["issues"])

    def test_bobot_float64_overflow_ditolak(self):
        w=self.w.copy(); w[0,0]=np.finfo(np.float64).max
        r=pose.audit_bobot_skinning(self.v,self.idx,w)
        self.assertIn("jumlah_bobot_tidak_normal",r["issues"])

    def test_toleransi_boolean_ditolak(self):
        r=pose.audit_bobot_skinning(self.v,self.idx,self.w,toleransi_jumlah=True)
        self.assertIn("toleransi_tidak_valid",r["issues"])


class TestAuditKontinuitasAnimasi(unittest.TestCase):
    def setUp(self):
        base=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        self.frames=np.stack([base + [0,0,z] for z in (0,0.01,0.02,0.03)])

    def test_input_frame_ragged_ditolak_tanpa_exception(self):
        frames = [
            [[0, 0, 0], [1, 0, 0]],
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        ]
        r = pose.audit_kontinuitas_animasi(frames)
        self.assertEqual(r["status"], "review_required")
        self.assertIn("bentuk_frame_tidak_valid", r["issues"])

    def test_input_face_ragged_ditolak_tanpa_exception(self):
        base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        frames = np.stack([base, base + [0, 0, 0.01]])
        faces = [[0, 1, 2], [0, 1]]
        r = pose.audit_kontinuitas_animasi(frames, faces)
        self.assertEqual(r["status"], "review_required")
        self.assertIn("format_face_tidak_valid", r["issues"])

    def test_translasi_halus_valid(self):
        r=pose.audit_kontinuitas_animasi(self.frames, [[0,1,2]])
        self.assertEqual(r["status"],"valid")
        self.assertEqual(r["transition_count"],3)

    def test_lonjakan_frame_terdeteksi(self):
        f=self.frames.copy()
        f[2] += [0,0,5]
        r=pose.audit_kontinuitas_animasi(f)
        self.assertIn("lonjakan_perpindahan_antar_frame",r["issues"])
        self.assertTrue(r["spike_transitions"])

    def test_frame_non_finite_ditolak(self):
        f=self.frames.copy(); f[1,0,0]=np.nan
        r=pose.audit_kontinuitas_animasi(f)
        self.assertIn("frame_tidak_finite",r["issues"])

    def test_bentuk_frame_tidak_valid(self):
        r=pose.audit_kontinuitas_animasi(np.zeros((1,3,3)))
        self.assertIn("bentuk_frame_tidak_valid",r["issues"])

    def test_face_kolaps_antar_frame_terdeteksi(self):
        f=self.frames.copy()
        f[2,2]=f[2,1]
        r=pose.audit_kontinuitas_animasi(f, [[0,1,2]])
        self.assertIn("perubahan_topologi_lokal_antar_frame",r["issues"])


    def test_jitter_antar_frame_terdeteksi(self):
        base=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
        # Gerak kecil tetapi perubahan arah mendadak pada satu transisi.
        offsets=[0.0,0.01,0.02,0.45,0.46]
        frames=np.stack([base+[0,0,z] for z in offsets])
        r=pose.audit_kontinuitas_animasi(frames, ambang_langkah=1.0,
                                         rasio_lonjakan=100.0,
                                         ambang_jitter=0.20, rasio_jitter=5.0)
        self.assertIn("indikasi_jitter_antar_frame",r["issues"])
        self.assertTrue(r["jitter_transitions"])

    def test_parameter_jitter_tidak_valid(self):
        r=pose.audit_kontinuitas_animasi(self.frames, ambang_jitter=0)
        self.assertIn("parameter_audit_tidak_valid",r["issues"])

    def test_vertex_kompleks_ditolak_tanpa_cast_lossy(self):
        f=self.frames.astype(complex); f[0,0,0]=1+2j
        r=pose.audit_kontinuitas_animasi(f)
        self.assertIn("tipe_vertex_bukan_numerik_real",r["issues"])

    def test_vertex_boolean_ditolak(self):
        r=pose.audit_kontinuitas_animasi(self.frames.astype(bool))
        self.assertIn("tipe_vertex_bukan_numerik_real",r["issues"])

    def test_vertex_object_ditolak(self):
        r=pose.audit_kontinuitas_animasi(self.frames.astype(object))
        self.assertIn("tipe_vertex_bukan_numerik_real",r["issues"])

    def test_parameter_array_ditolak_terkendali(self):
        r=pose.audit_kontinuitas_animasi(self.frames, ambang_jitter=np.array([0.2]))
        self.assertIn("parameter_audit_tidak_valid",r["issues"])

    def test_parameter_boolean_ditolak(self):
        r=pose.audit_kontinuitas_animasi(self.frames, rasio_jitter=True)
        self.assertIn("parameter_audit_tidak_valid",r["issues"])

    def test_vertex_integer_valid_diterima(self):
        r=pose.audit_kontinuitas_animasi(self.frames.astype(np.int64))
        self.assertEqual(r["status"], "valid")


class TestAuditVolumeAnimasi(unittest.TestCase):
    def setUp(self):
        self.v=np.array([
            [0,0,0],[1,0,0],[1,1,0],[0,1,0],
            [0,0,1],[1,0,1],[1,1,1],[0,1,1]],float)
        self.f=np.array([
            [0,2,1],[0,3,2], [4,5,6],[4,6,7],
            [0,1,5],[0,5,4], [1,2,6],[1,6,5],
            [2,3,7],[2,7,6], [3,0,4],[3,4,7]],int)

    def test_volume_kubus_konsisten_valid(self):
        frames=np.stack([self.v,self.v+[2,0,0],self.v+[3,1,2]])
        r=pose.audit_volume_animasi(frames,self.f,mesh_tertutup=True)
        self.assertEqual(r["status"],"valid")
        self.assertTrue(np.allclose(r["volume_ratios"],1))

    def test_volume_menyusut_ekstrem_terdeteksi(self):
        frames=np.stack([self.v,self.v*0.5])
        r=pose.audit_volume_animasi(frames,self.f,mesh_tertutup=True)
        self.assertIn("volume_menyusut_ekstrem",r["issues"])

    def test_volume_mengembang_ekstrem_terdeteksi(self):
        b=self.v.copy(); b[:,0]*=3
        r=pose.audit_volume_animasi(np.stack([self.v,b]),self.f,mesh_tertutup=True)
        self.assertIn("volume_mengembang_ekstrem",r["issues"])

    def test_mesh_terbuka_tidak_dinilai(self):
        r=pose.audit_volume_animasi(np.stack([self.v,self.v]),self.f,mesh_tertutup=False)
        self.assertEqual(r["status"],"not_evaluated")

    def test_indeks_face_di_luar_rentang(self):
        f=self.f.copy(); f[0,0]=99
        r=pose.audit_volume_animasi(np.stack([self.v,self.v]),f,mesh_tertutup=True)
        self.assertIn("indeks_face_tidak_valid",r["issues"])

    def test_face_quad_didukung(self):
        quads=np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],
                        [2,3,7,6],[3,0,4,7]],int)
        r=pose.audit_volume_animasi(np.stack([self.v,self.v]),quads,mesh_tertutup=True)
        self.assertEqual(r["status"],"valid")


class TestAuditKedekatanBagian(unittest.TestCase):
    def test_dua_bagian_berjauhan_valid(self):
        a=np.array([[[0,0,0],[0,1,0]]],float)
        b=np.array([[[2,0,0],[2,1,0]]],float)
        r=pose.audit_kedekatan_bagian_animasi({"lengan":a,"torso":b},0.1)
        self.assertEqual(r["status"],"valid")
        self.assertEqual(r["near_contact_count"],0)

    def test_dua_bagian_dekat_ditandai(self):
        a=np.array([[[0,0,0],[0,1,0]]],float)
        b=np.array([[[0.005,0,0],[0.005,1,0]]],float)
        r=pose.audit_kedekatan_bagian_animasi({"lengan":a,"torso":b},0.01)
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["near_contact_count"],1)

    def test_jumlah_frame_berbeda_ditolak(self):
        a=np.zeros((2,3,3)); b=np.zeros((3,3,3))
        r=pose.audit_kedekatan_bagian_animasi({"a":a,"b":b})
        self.assertIn("jumlah_frame_antarbagian_tidak_cocok",r["issues"])

    def test_koordinat_non_finite_ditolak(self):
        a=np.zeros((1,3,3)); b=np.zeros((1,3,3)); b[0,0,0]=np.nan
        r=pose.audit_kedekatan_bagian_animasi({"a":a,"b":b})
        self.assertIn("koordinat_bagian_tidak_finite",r["issues"])

    def test_satu_bagian_tidak_cukup(self):
        r=pose.audit_kedekatan_bagian_animasi({"a":np.zeros((1,3,3))})
        self.assertIn("minimal_dua_bagian_diperlukan",r["issues"])


class TestAuditKedekatanPermukaanMesh(unittest.TestCase):
    def _mesh(self, z):
        return {"vertices": [[[0,0,z],[1,0,z],[0,1,z]]],
                "faces": [[0,1,2]]}

    def test_dua_permukaan_berdekatan(self):
        r=pose.audit_kedekatan_permukaan_mesh_animasi(
            {"bawah":self._mesh(0.0),"atas":self._mesh(0.005)},0.01)
        self.assertEqual(r["status"],"review_required")
        self.assertLessEqual(r["pairs"][0]["min_vertex_surface_distance"],0.01)

    def test_dua_permukaan_berjauhan(self):
        r=pose.audit_kedekatan_permukaan_mesh_animasi(
            {"bawah":self._mesh(0.0),"atas":self._mesh(1.0)},0.01)
        self.assertEqual(r["status"],"valid")

    def test_indeks_face_invalid(self):
        a=self._mesh(0); b=self._mesh(1); b["faces"]=[[0,1,8]]
        r=pose.audit_kedekatan_permukaan_mesh_animasi({"a":a,"b":b})
        self.assertIn("indeks_face_di_luar_vertex",r["issues"])

    def test_quad_didukung(self):
        def quad(z):
            return {"vertices":[[[0,0,z],[1,0,z],[1,1,z],[0,1,z]]],
                    "faces":[[0,1,2,3]]}
        r=pose.audit_kedekatan_permukaan_mesh_animasi(
            {"a":quad(0),"b":quad(0.2)},0.01)
        self.assertEqual(r["status"],"valid")


class TestAuditIrisanMeshAntarbagian(unittest.TestCase):
    def _part(self, vertices, faces):
        return {"vertices":[vertices],"faces":faces}

    def test_segitiga_menyilang_terdeteksi(self):
        a=self._part([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        b=self._part([[0.25,-0.5,-1],[0.25,0.5,1],[0.25,1,-1]],[[0,1,2]])
        r=pose.audit_irisan_mesh_antarbagian({"bidang_a":a,"bidang_b":b})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["pair_frame_reports"][0]["intersection_count"],1)

    def test_segitiga_terpisah_tidak_terdeteksi(self):
        a=self._part([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        b=self._part([[0,0,2],[1,0,2],[0,1,2]],[[0,1,2]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b})
        self.assertEqual(r["status"],"no_intersection_detected")
        self.assertEqual(r["candidate_pair_tests"],0)

    def test_quad_dipecah_menjadi_dua_segitiga(self):
        a=self._part([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],[[0,1,2,3]])
        b=self._part([[0.5,0.2,-1],[0.5,0.2,1],[0.5,0.8,0]],[[0,1,2]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b})
        self.assertEqual(r["status"],"review_required")

    def test_batas_pasangan_dihormati(self):
        a=self._part([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        b=self._part([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2],[0,1,2]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b},batas_pasangan=1)
        self.assertIn("batas_pasangan_terlampaui",r["issues"])


class TestValidasiParameterIrisan(unittest.TestCase):
    def _part(self):
        return {"vertices":[[[0,0,0],[1,0,0],[0,1,0]]],"faces":[[0,1,2]]}

    def test_toleransi_boolean_ditolak(self):
        r=pose.audit_irisan_mesh_antarbagian({"a":self._part(),"b":self._part()},toleransi=True)
        self.assertEqual(r["issues"],["toleransi_tidak_valid"])

    def test_batas_pasangan_boolean_ditolak(self):
        r=pose.audit_irisan_mesh_antarbagian({"a":self._part(),"b":self._part()},batas_pasangan=True)
        self.assertEqual(r["issues"],["batas_pasangan_tidak_valid"])


class TestIrisanKoplanarMesh(unittest.TestCase):
    def _part(self, vertices):
        return {"vertices":[vertices],"faces":[[0,1,2]]}

    def test_segitiga_koplanar_overlap(self):
        a=self._part([[0,0,0],[2,0,0],[0,2,0]])
        b=self._part([[0.5,0.5,0],[2,0.5,0],[0.5,2,0]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b})
        self.assertEqual(r["status"],"review_required")

    def test_segitiga_koplanar_terpisah(self):
        a=self._part([[0,0,0],[1,0,0],[0,1,0]])
        b=self._part([[2,2,0],[3,2,0],[2,3,0]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b})
        self.assertEqual(r["status"],"no_intersection_detected")

    def test_segitiga_koplanar_satu_di_dalam_lainnya(self):
        a=self._part([[0,0,0],[3,0,0],[0,3,0]])
        b=self._part([[0.2,0.2,0],[0.8,0.2,0],[0.2,0.8,0]])
        r=pose.audit_irisan_mesh_antarbagian({"a":a,"b":b})
        self.assertEqual(r["status"],"review_required")


class TestAuditIntegritasMeshAnimasi(unittest.TestCase):
    def _part(self, z0=0.0, z1=0.0):
        v0=[[0,0,z0],[1,0,z0],[0,1,z0]]
        v1=[[0,0,z1],[1,0,z1],[0,1,z1]]
        return {"vertices":[v0,v1],"faces":[[0,1,2]]}

    def test_toleransi_irisan_string_ditolak_sebelum_audit(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()},toleransi_irisan="0.1")
        self.assertEqual(r["issues"],["toleransi_irisan_tidak_valid"])

    def test_toleransi_irisan_boolean_ditolak(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()},toleransi_irisan=True)
        self.assertEqual(r["issues"],["toleransi_irisan_tidak_valid"])

    def test_batas_pasangan_boolean_ditolak(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()},batas_pasangan=True)
        self.assertEqual(r["issues"],["batas_pasangan_tidak_valid"])

    def test_flag_mesh_tertutup_harus_boolean(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()},mesh_tertutup="yes")
        self.assertEqual(r["issues"],["flag_mesh_tertutup_tidak_valid"])

    def test_satu_bagian_laporan_gabungan(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()})
        self.assertEqual(r["part_count"],1)
        self.assertIn("deformasi",r["parts"]["panel"])
        self.assertIn("kontinuitas",r["parts"]["panel"])
        self.assertEqual(r["inter_part_intersection"]["status"],"not_evaluated")

    def test_jumlah_frame_bagian_tidak_cocok_ditolak_sebelum_audit(self):
        a=self._part()
        b={"vertices":[[[0,0,2],[1,0,2],[0,1,2]]],"faces":[[0,1,2]]}
        r=pose.audit_integritas_mesh_animasi({"a":a,"b":b})
        self.assertEqual(r["status"],"review_required")
        self.assertIn("jumlah_frame_antarbagian_tidak_cocok",r["issues"])
        self.assertEqual(r["expected_frame_count"],2)
        self.assertEqual(r["actual_frame_count"],1)
        self.assertNotIn("parts",r)

    def test_ringkasan_frame_count_sesuai_semua_bagian(self):
        r=pose.audit_integritas_mesh_animasi({"a":self._part(),"b":self._part(2,2)})
        self.assertEqual(r["frame_count"],2)

    def test_dua_bagian_beririsan_ditandai(self):
        a=self._part()
        b={"vertices":[[[0.2,-0.5,-1],[0.2,0.5,1],[0.2,1,-1]],
                       [[0.2,-0.5,-1],[0.2,0.5,1],[0.2,1,-1]]],
           "faces":[[0,1,2]]}
        r=pose.audit_integritas_mesh_animasi({"a":a,"b":b})
        self.assertEqual(r["status"],"review_required")
        self.assertGreater(r["issue_count"],0)

    def test_mesh_bagian_tidak_valid_ditolak(self):
        r=pose.audit_integritas_mesh_animasi({"bad":{"vertices":[[[0,0,0]]],"faces":[[0,1,2]]}})
        self.assertEqual(r["status"],"review_required")
        self.assertIn("vertex_mesh_bagian_tidak_valid",r["issues"])

    def test_indeks_face_float_bulat_diterima_konsisten(self):
        bagian=self._part()
        bagian["faces"]=[[0.0,1.0,2.0]]
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["frame_count"],2)
        self.assertIn("panel",r["parts"])

    def test_indeks_face_float_pecahan_ditolak(self):
        bagian=self._part()
        bagian["faces"]=[[0.0,1.5,2.0]]
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["face_mesh_bagian_tidak_valid"])

    def test_indeks_face_non_finite_ditolak(self):
        bagian=self._part()
        bagian["faces"]=[[0.0,float("nan"),2.0]]
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["face_mesh_bagian_tidak_valid"])

    def test_vertex_boolean_ditolak_tanpa_kast(self):
        bagian=self._part()
        bagian["vertices"]=np.asarray(bagian["vertices"],dtype=bool)
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["vertex_mesh_bagian_tidak_valid"])

    def test_vertex_kompleks_ditolak_tanpa_membuang_imajiner(self):
        bagian=self._part()
        bagian["vertices"]=np.asarray(bagian["vertices"],dtype=np.complex128)+1j
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["vertex_mesh_bagian_tidak_valid"])

    def test_vertex_object_ditolak_meski_berisi_angka(self):
        bagian=self._part()
        bagian["vertices"]=np.asarray(bagian["vertices"],dtype=object)
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["vertex_mesh_bagian_tidak_valid"])

    def test_vertex_finite_tetapi_di_luar_rentang_geometri_ditolak(self):
        bagian=self._part()
        bagian["vertices"]=np.asarray(bagian["vertices"],dtype=np.float64)
        bagian["vertices"][...,0]=np.finfo(np.float64).max/2
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["vertex_mesh_bagian_di_luar_rentang_numerik"])

    def test_face_boolean_ditolak_tanpa_kast(self):
        bagian=self._part()
        bagian["faces"]=np.asarray([[False,True,True]])
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertEqual(r["status"],"review_required")
        self.assertEqual(r["issues"],["face_mesh_bagian_tidak_valid"])

    def test_kanonisasi_tidak_memutasi_input_asli(self):
        bagian=self._part()
        bagian["faces"]=[[0.0,1.0,2.0]]
        sebelum=np.asarray(bagian["faces"]).dtype
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        self.assertIn(r["status"],("audit_passed","review_required"))
        self.assertEqual(np.asarray(bagian["faces"]).dtype,sebelum)

    def test_deformasi_transien_di_frame_tengah_tidak_terlewat(self):
        dasar=[[0,0,0],[1,0,0],[0,1,0]]
        kolaps=[[0,0,0],[0,0,0],[0,0,0]]
        bagian={"vertices":[dasar,kolaps,dasar],"faces":[[0,1,2]]}
        r=pose.audit_integritas_mesh_animasi({"panel":bagian})
        per_frame=r["parts"]["panel"]["deformasi_per_frame"]
        self.assertEqual(len(per_frame),3)
        self.assertEqual(per_frame[1]["collapsed_faces"],1)
        self.assertIn("face_kolaps_setelah_deformasi",per_frame[1]["issues"])
        self.assertTrue(any(x.get("audit")=="deformasi_per_frame" and
                            x.get("frame")==1 for x in r["issues"]))

    def test_deformasi_per_frame_mencakup_frame_dasar(self):
        r=pose.audit_integritas_mesh_animasi({"panel":self._part()})
        per_frame=r["parts"]["panel"]["deformasi_per_frame"]
        self.assertEqual([x["frame"] for x in per_frame],[0,1])
        self.assertEqual(per_frame[0]["status"],"valid")

    def test_topologi_per_frame_terlaporkan(self):
        a=self._part()
        r=pose.audit_integritas_mesh_animasi({"panel":a})
        self.assertEqual(len(r["parts"]["panel"]["topologi_per_frame"]),2)
        self.assertIn("boundary_edges",r["parts"]["panel"]["topologi_per_frame"][0]["topology"])

    def test_topologi_mesh_terbuka_masuk_issue(self):
        a=self._part()
        r=pose.audit_integritas_mesh_animasi({"panel":a})
        self.assertEqual(r["status"],"review_required")
        self.assertTrue(any(x["audit"]=="topologi" for x in r["issues"]))


class TestAuditTopologiTanpaReferensi(unittest.TestCase):
    def test_tidak_meminta_enam_foto(self):
        import audit_geometri
        v=[[0,0,0],[1,0,0],[0,1,0]]
        r=audit_geometri.audit_mesh(v,[[0,1,2]],min_faces=1,require_views=False)
        self.assertEqual(r["views_missing"],[])
        self.assertNotIn("tampilan_referensi_tidak_lengkap",r["warnings"])


class TestValidasiIndeksTopologiKetat(unittest.TestCase):
    def setUp(self):
        import audit_geometri
        self.audit=audit_geometri.audit_mesh
        self.v=[[0,0,0],[1,0,0],[0,1,0]]

    def test_indeks_pecahan_ditolak_tidak_dipotong(self):
        with self.assertRaises(ValueError):
            self.audit(self.v,[[0,1.9,2]],min_faces=1,require_views=False)

    def test_indeks_nan_ditolak(self):
        with self.assertRaises(ValueError):
            self.audit(self.v,[[0,np.nan,2]],min_faces=1,require_views=False)

    def test_indeks_integer_float_boleh(self):
        r=self.audit(self.v,[[0.0,1.0,2.0]],min_faces=1,require_views=False)
        self.assertIn(r["status"],("review","structurally_valid"))

    def test_edge_count_negatif_ditolak(self):
        with self.assertRaises(ValueError):
            self.audit(self.v,[[0,1,2]],edge_use_counts=[2,-1],min_faces=1,require_views=False)

    def test_edge_count_pecahan_ditolak(self):
        with self.assertRaises(ValueError):
            self.audit(self.v,[[0,1,2]],edge_use_counts=[2,1.5],min_faces=1,require_views=False)


class TestGuardOverflowIndeksDanHitungan(unittest.TestCase):
    def setUp(self):
        import audit_geometri
        self.mod = audit_geometri
        self.v = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]

    def test_edge_use_counts_uint64_maksimum_ditolak_sebelum_cast(self):
        nilai = np.array([np.iinfo(np.uint64).max], dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, "melebihi rentang int64"):
            self.mod.audit_mesh(self.v, [[0, 1, 2]], edge_use_counts=nilai,
                                min_faces=1, require_views=False)

    def test_edge_use_counts_integer_float_di_luar_rentang_ditolak(self):
        nilai = np.array([float(2**63)], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "melebihi rentang int64"):
            self.mod.audit_mesh(self.v, [[0, 1, 2]], edge_use_counts=nilai,
                                min_faces=1, require_views=False)

    def test_orientasikan_muka_uint64_maksimum_ditolak(self):
        faces = np.array([[0, 1, np.iinfo(np.uint64).max]], dtype=np.uint64)
        with self.assertRaisesRegex(ValueError, "di luar rentang"):
            self.mod.orientasikan_muka(self.v, faces)

    def test_orientasikan_muka_indeks_valid_tetap_berfungsi(self):
        hasil = self.mod.orientasikan_muka(self.v, [[0, 1, 2]])
        self.assertEqual(len(hasil["faces"]), 1)
        self.assertTrue(hasil["safe_to_apply"])


class TestRangkaCanonicalSkinningInputs(unittest.TestCase):
    def _buat(self, idx_dtype=float, vertex_dtype=float):
        vertices = np.array([[0, 0, 0], [1, 1, 0], [0, 2, 1]], dtype=vertex_dtype)
        indices = np.zeros((3, 1), dtype=idx_dtype)
        weights = np.ones((3, 1), dtype=np.float32)
        posisi = {nama: np.zeros(3, dtype=float) for nama in pose.SENDI}
        return pose.Rangka(posisi, vertices, indices, weights)

    def test_indeks_float_bulat_dikanonisasi_sebelum_dipakai(self):
        r = self._buat(idx_dtype=np.float64)
        self.assertEqual(r.ji.dtype, np.int64)
        self.assertEqual(r.ji_penuh.dtype, np.int64)
        hasil = r.kulit(
            {nama: np.eye(3) for nama in pose.SENDI},
            {nama: np.zeros(3) for nama in pose.SENDI})
        self.assertTrue(np.isfinite(hasil).all())

    def test_vertex_integer_dikanonisasi_ke_float64_di_rangka(self):
        r = self._buat(idx_dtype=np.int32, vertex_dtype=np.int32)
        self.assertEqual(r.v.dtype, np.float64)
        self.assertEqual(r.v_penuh.dtype, np.float64)
        self.assertEqual(r.jw.dtype, np.float64)

    def test_vertex_float128_di_luar_rentang_float64_ditolak(self):
        if not hasattr(np, "float128"):
            self.skipTest("float128 tidak tersedia pada platform ini")
        vertices = np.array([[0, 0, 0], [1, 1, 0], [0, 2, 1]], dtype=np.float128)
        vertices[0, 0] = np.finfo(np.float128).max
        indices = np.zeros((3, 1), dtype=np.int64)
        weights = np.ones((3, 1), dtype=np.float64)
        posisi = {nama: np.zeros(3, dtype=float) for nama in pose.SENDI}
        with self.assertRaisesRegex(ValueError, "direpresentasikan dengan aman"):
            pose.Rangka(posisi, vertices, indices, weights)

class TestValidasiPosisiSendiRangka(unittest.TestCase):
    def setUp(self):
        self.posisi = {nama: np.zeros(3, dtype=float) for nama in pose.SENDI}
        self.vertices = np.array([[0, 0, 0], [1, 1, 0], [0, 2, 1]], dtype=float)
        self.indices = np.zeros((3, 1), dtype=np.int64)
        self.weights = np.ones((3, 1), dtype=float)

    def _buat(self, posisi=None):
        return pose.Rangka(self.posisi if posisi is None else posisi,
                           self.vertices, self.indices, self.weights)

    def test_posisi_sendiri_valid_dikanonisasi_dan_disalin(self):
        sumber = {nama: np.array([1, 2, 3], dtype=np.int32) for nama in pose.SENDI}
        r = self._buat(sumber)
        self.assertEqual(r.P[pose.SENDI[0]].dtype, np.float64)
        sumber[pose.SENDI[0]][0] = 99
        self.assertEqual(r.P[pose.SENDI[0]][0], 1.0)

    def test_posisi_sendiri_harus_mapping(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            self._buat([])

    def test_posisi_sendiri_yang_hilang_ditolak(self):
        posisi = dict(self.posisi)
        posisi.pop(pose.SENDI[0])
        with self.assertRaisesRegex(ValueError, "tidak lengkap"):
            self._buat(posisi)

    def test_koordinat_salah_dimensi_ditolak(self):
        posisi = dict(self.posisi)
        posisi[pose.SENDI[0]] = [0, 1]
        with self.assertRaisesRegex(ValueError, "vektor numerik real 3D"):
            self._buat(posisi)

    def test_koordinat_non_finite_ditolak(self):
        posisi = dict(self.posisi)
        posisi[pose.SENDI[0]] = [0, np.nan, 1]
        with self.assertRaisesRegex(ValueError, "tidak finite"):
            self._buat(posisi)

    def test_koordinat_boolean_ditolak(self):
        posisi = dict(self.posisi)
        posisi[pose.SENDI[0]] = np.array([True, False, True])
        with self.assertRaisesRegex(ValueError, "numerik real 3D"):
            self._buat(posisi)

    def test_koordinat_kompleks_ditolak(self):
        posisi = dict(self.posisi)
        posisi[pose.SENDI[0]] = np.array([0+1j, 0, 0])
        with self.assertRaisesRegex(ValueError, "numerik real 3D"):
            self._buat(posisi)

class TestBatasRentangGeometriRangka(unittest.TestCase):
    def setUp(self):
        self.posisi = {nama: np.zeros(3, dtype=float) for nama in pose.SENDI}
        self.vertices = np.array([[0, 0, 0], [1, 1, 0], [0, 2, 1]], dtype=float)
        self.indices = np.zeros((3, 1), dtype=np.int64)
        self.weights = np.ones((3, 1), dtype=float)

    def _buat(self, posisi=None, vertices=None):
        return pose.Rangka(self.posisi if posisi is None else posisi,
                           self.vertices if vertices is None else vertices,
                           self.indices, self.weights)

    def test_vertex_finite_ekstrem_ditolak_sebelum_norma_overflow(self):
        vertices = self.vertices.copy()
        vertices[0, 0] = 1e200
        with self.assertRaisesRegex(ValueError, "Vertex terlalu besar"):
            self._buat(vertices=vertices)

    def test_posisi_sendi_finite_ekstrem_ditolak(self):
        posisi = dict(self.posisi)
        posisi[pose.SENDI[0]] = np.array([1e200, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "terlalu besar untuk operasi geometri"):
            self._buat(posisi=posisi)

    def test_geometri_skala_normal_tetap_diterima(self):
        r = self._buat()
        self.assertTrue(np.isfinite(r.H))
        self.assertGreaterEqual(r.H, 0.0)

class TestAuditDeformasiInputCanonicalization(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)

    def test_vertex_boolean_ditolak(self):
        r = pose.audit_deformasi_mesh(self.vertices.astype(bool), self.vertices)
        self.assertIn("tipe_vertex_bukan_numerik_real", r["issues"])

    def test_vertex_kompleks_ditolak_tanpa_membuang_imajiner(self):
        a = self.vertices.astype(complex)
        a[0, 0] = 1 + 2j
        r = pose.audit_deformasi_mesh(a, self.vertices)
        self.assertIn("tipe_vertex_bukan_numerik_real", r["issues"])

    def test_vertex_object_ditolak(self):
        r = pose.audit_deformasi_mesh(self.vertices.astype(object), self.vertices)
        self.assertIn("tipe_vertex_bukan_numerik_real", r["issues"])

    def test_face_boolean_ditolak(self):
        r = pose.audit_deformasi_mesh(self.vertices, self.vertices, np.array([[0, 1, 1]], dtype=bool))
        self.assertIn("format_face_tidak_valid", r["issues"])

    def test_face_uint64_di_luar_rentang_ditolak_sebelum_cast(self):
        faces = np.array([[0, 1, np.iinfo(np.uint64).max]], dtype=np.uint64)
        r = pose.audit_deformasi_mesh(self.vertices, self.vertices, faces)
        self.assertIn("indeks_face_tidak_valid", r["issues"])

    def test_koordinat_di_luar_rentang_geometri_ditolak(self):
        a = self.vertices.copy()
        a[1, 0] = np.sqrt(np.finfo(np.float64).max)
        r = pose.audit_deformasi_mesh(a, a)
        self.assertIn("skala_vertex_di_luar_rentang_numerik", r["issues"])

    def test_float64_normal_tetap_valid(self):
        r = pose.audit_deformasi_mesh(self.vertices, self.vertices, [[0, 1, 2]])
        self.assertEqual(r["status"], "valid")


class TestAuditDeformasiParameterCanonicalization(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])

    def _audit(self, **kwargs):
        return pose.audit_deformasi_mesh(self.vertices, self.vertices, [[0, 1, 2]], **kwargs)

    def test_parameter_string_ditolak_tanpa_exception(self):
        r = self._audit(toleransi_luas="0.001")
        self.assertIn("parameter_audit_tidak_valid", r["issues"])

    def test_parameter_boolean_ditolak(self):
        r = self._audit(rasio_luas_min=True)
        self.assertIn("parameter_audit_tidak_valid", r["issues"])

    def test_parameter_array_ditolak_tanpa_ambiguous_truth_value(self):
        r = self._audit(rasio_luas_maks=np.array([2.0]))
        self.assertIn("parameter_audit_tidak_valid", r["issues"])

    def test_parameter_kompleks_ditolak(self):
        r = self._audit(toleransi_luas=1e-8 + 1j)
        self.assertIn("parameter_audit_tidak_valid", r["issues"])

    def test_parameter_nan_ditolak(self):
        r = self._audit(rasio_luas_min=np.nan)
        self.assertIn("parameter_audit_tidak_valid", r["issues"])

    def test_parameter_integer_float_numpy_scalar_diterima(self):
        r = self._audit(toleransi_luas=np.float64(1e-8),
                        rasio_luas_min=np.int64(0), rasio_luas_maks=np.float64(20))
        self.assertEqual(r["status"], "valid")

    def test_parameter_relasi_batas_ditolak(self):
        r = self._audit(rasio_luas_min=1.0, rasio_luas_maks=20.0)
        self.assertIn("parameter_audit_tidak_valid", r["issues"])
