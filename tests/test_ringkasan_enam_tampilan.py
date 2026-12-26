import unittest

import cocokkan


class RingkasanEnamTampilanTests(unittest.TestCase):
    def test_semua_enam_dinilai_dan_lolos(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        scores = {n: 94.0 for n in names}
        result = cocokkan.ringkasan_enam_tampilan(
            {"awal": scores, "akhir": scores, "target": 90.0}, names
        )
        self.assertEqual(result["jumlah_dinilai"], 6)
        self.assertTrue(result["lengkap"])
        self.assertTrue(result["semua_lolos_target"])

    def test_tampilan_hilang_tidak_dianggap_lulus(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas")
        scores = {n: 99.0 for n in names}
        result = cocokkan.ringkasan_enam_tampilan(
            {"awal": scores, "akhir": scores, "target": 90.0}, names
        )
        self.assertEqual(result["jumlah_dinilai"], 5)
        self.assertFalse(result["lengkap"])
        self.assertFalse(result["semua_lolos_target"])
        self.assertEqual(result["tampilan"]["bawah"]["status"], "belum_dinilai")

    def test_skor_di_bawah_target_ditandai(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        scores = {n: 95.0 for n in names}
        scores["kiri"] = 88.0
        result = cocokkan.ringkasan_enam_tampilan(
            {"awal": scores, "akhir": scores, "target": 90.0}, names
        )
        self.assertTrue(result["lengkap"])
        self.assertFalse(result["semua_lolos_target"])
        self.assertFalse(result["tampilan"]["kiri"]["lolos_target"])

    def test_ringkasan_menyebut_tampilan_yang_gagal_dan_rata_rata(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        scores = {n: 94.0 for n in names}
        scores["bawah"] = 80.0
        report = cocokkan.ringkasan_enam_tampilan(
            {"awal": scores, "akhir": scores, "target": 90.0}, names
        )
        self.assertEqual(report["tampilan_belum_lolos"], ["bawah"])
        self.assertEqual(report["status"], "target_belum_tercapai")
        self.assertAlmostEqual(report["skor_rata_rata_terukur"], 91.67, places=2)

    def test_status_data_tidak_lengkap(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas")
        scores = {n: 99.0 for n in names}
        report = cocokkan.ringkasan_enam_tampilan(
            {"awal": scores, "akhir": scores, "target": 90.0}, names
        )
        self.assertEqual(report["status"], "data_tidak_lengkap")
        self.assertEqual(report["tampilan_belum_dinilai"], ["bawah"])

    def test_audit_anti_regresi_menerima_enam_tampilan_tanpa_penurunan(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        awal = {n: 90.0 for n in names}
        akhir = {n: 91.0 for n in names}
        report = cocokkan.audit_anti_regresi(
            {"awal": awal, "akhir": akhir}, names
        )
        self.assertEqual(report["status"], "lulus")
        self.assertTrue(report["diterima"])

    def test_audit_anti_regresi_menolak_penurunan_satu_tampilan(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        awal = {n: 90.0 for n in names}
        akhir = dict(awal)
        akhir["kiri"] = 89.9
        report = cocokkan.audit_anti_regresi(
            {"awal": awal, "akhir": akhir}, names
        )
        self.assertEqual(report["status"], "ditolak")
        self.assertIn("kiri", report["tampilan_regresi"])

    def test_audit_anti_regresi_memerlukan_enam_foto(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas")
        scores = {n: 90.0 for n in names}
        report = cocokkan.audit_anti_regresi(
            {"awal": scores, "akhir": scores}, names
        )
        self.assertEqual(report["status"], "tidak_dapat_diaudit")

    def test_checkpoint_menerima_skor_yang_stabil_atau_naik(self):
        before = {"depan": 91.0, "belakang": 92.0}
        after = {"depan": 91.0, "belakang": 92.2}
        result = cocokkan.audit_checkpoint(after, before)
        self.assertTrue(result["aman"])
        self.assertEqual(result["regresi"], {})

    def test_checkpoint_mendeteksi_regresi_di_atas_toleransi(self):
        before = {"depan": 91.0, "belakang": 92.0}
        after = {"depan": 90.8, "belakang": 92.0}
        result = cocokkan.audit_checkpoint(after, before)
        self.assertFalse(result["aman"])
        self.assertAlmostEqual(result["regresi"]["depan"], -0.2)

    def test_checkpoint_mendeteksi_tampilan_yang_hilang(self):
        before = {"depan": 91.0, "belakang": 92.0}
        after = {"depan": 91.0}
        result = cocokkan.audit_checkpoint(after, before)
        self.assertFalse(result["aman"])
        self.assertIn("belakang", result["regresi"])

    def test_ringkasan_diteruskan_ke_statistik_mesh(self):
        names = ("depan", "belakang", "kiri", "kanan", "atas", "bawah")
        scores = {n: 92.0 for n in names}
        laporan = {"awal": scores, "akhir": scores, "target": 90.0}
        report = cocokkan.ringkasan_enam_tampilan(laporan, names)
        self.assertIn("jumlah_dinilai", report)
        self.assertEqual(report["jumlah_dinilai"], 6)


if __name__ == "__main__":
    unittest.main()
