import io
import unittest
import zipfile
import numpy as np

import checkpoint
import export


class CheckpointPortabelTests(unittest.TestCase):
    def sample(self):
        return {
            "v": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            "muka": np.array([[0, 1, 2]], dtype=np.int32),
            "uv": np.zeros((3, 2), dtype=np.float32),
            "atlas": np.zeros((8, 8, 4), dtype=np.uint8),
            "statistik": {"polygon": 1, "ukuran_cm": [1, 1, 0]},
        }

    def test_roundtrip_checkpoint_geometri(self):
        data = checkpoint.ekspor_checkpoint(self.sample())
        restored = checkpoint.baca_checkpoint(data)
        np.testing.assert_array_equal(restored["arrays"]["v"], self.sample()["v"])
        np.testing.assert_array_equal(restored["arrays"]["muka"], self.sample()["muka"])
        self.assertEqual(restored["metadata"]["statistik"]["polygon"], 1)

    def test_menolak_indeks_muka_di_luar_rentang(self):
        model = self.sample()
        model["muka"] = np.array([[0, 1, 9]], dtype=np.int32)
        data = checkpoint.ekspor_checkpoint(model)
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(data)

    def test_menolak_checkpoint_rusak(self):
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(b"bukan zip")

    def test_menolak_field_manifest_tidak_dikenal(self):
        data = checkpoint.ekspor_checkpoint(self.sample())
        source = zipfile.ZipFile(io.BytesIO(data), "r")
        manifest = __import__("json").loads(source.read("manifest.json"))
        geometry = source.read("geometry.npz")
        manifest["fields"].append("payload")
        forged = io.BytesIO()
        with zipfile.ZipFile(forged, "w", zipfile.ZIP_DEFLATED) as target:
            target.writestr("manifest.json", __import__("json").dumps(manifest))
            target.writestr("geometry.npz", geometry)
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(forged.getvalue())

    def test_menolak_uv_dengan_bentuk_tidak_valid(self):
        model = self.sample()
        model["uv"] = np.zeros((3, 3), dtype=np.float32)
        data = checkpoint.ekspor_checkpoint(model)
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(data)

    def test_menolak_checkpoint_melebihi_batas(self):
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(b"0" * (checkpoint.MAX_ARCHIVE_BYTES + 1))

    def test_menolak_array_non_finite(self):
        model = self.sample()
        model["v"][1, 0] = np.nan
        with self.assertRaises(ValueError):
            checkpoint.ekspor_checkpoint(model)


    def test_menolak_jumlah_uv_tidak_konsisten(self):
        model = self.sample()
        model["uv"] = np.zeros((5, 2), dtype=np.float32)
        data = checkpoint.ekspor_checkpoint(model)
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(data)

    def test_menolak_array_object(self):
        model = self.sample()
        model["tepi"] = np.array([[object()]], dtype=object)
        with self.assertRaises(ValueError):
            checkpoint.ekspor_checkpoint(model)


    def test_menolak_geometri_yang_checksum_nya_berubah(self):
        data = checkpoint.ekspor_checkpoint(self.sample())
        source = zipfile.ZipFile(io.BytesIO(data), "r")
        manifest = source.read("manifest.json")
        geometry = bytearray(source.read("geometry.npz"))
        geometry[-1] ^= 1
        forged = io.BytesIO()
        with zipfile.ZipFile(forged, "w", zipfile.ZIP_DEFLATED) as target:
            target.writestr("manifest.json", manifest)
            target.writestr("geometry.npz", bytes(geometry))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            checkpoint.baca_checkpoint(forged.getvalue())

    def test_menolak_atlas_berdimensi_tidak_valid(self):
        model = self.sample()
        model["atlas"] = np.zeros((2, 2, 2, 2), dtype=np.uint8)
        data = checkpoint.ekspor_checkpoint(model)
        with self.assertRaises(ValueError):
            checkpoint.baca_checkpoint(data)

    def test_pulihkan_dictionary_model_dari_checkpoint_lengkap(self):
        model = self.sample()
        model.update({
            "normal": np.array([[0, 0, 1]] * 3, dtype=np.float32),
            "peta_normal": np.zeros((8, 8, 3), dtype=np.uint8),
            "tepi": np.array([[0, 1, 1, 2]], dtype=np.int32),
            "sisi": np.array([0], dtype=np.int32),
            "param": {"metal": 0.1, "kasar": 0.7, "tembus": False},
        })
        hasil = checkpoint.model_dari_checkpoint(checkpoint.ekspor_checkpoint(model))
        np.testing.assert_array_equal(hasil["v"], model["v"])
        self.assertEqual(hasil["param"]["kasar"], 0.7)
        self.assertEqual(hasil["statistik"]["polygon"], 1)

    def test_tolak_pemulihan_checkpoint_tidak_lengkap(self):
        with self.assertRaisesRegex(ValueError, "belum lengkap"):
            checkpoint.model_dari_checkpoint(checkpoint.ekspor_checkpoint(self.sample()))

    def test_checkpoint_lengkap_dapat_dibangun_menjadi_glb(self):
        model = self.sample()
        model.update({
            "normal": np.array([[0, 0, 1]] * 3, dtype=np.float32),
            "peta_normal": np.zeros((8, 8, 3), dtype=np.uint8),
            "tepi": np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int32),
            "sisi": np.array([0], dtype=np.int32),
            "param": {"metal": 0.1, "kasar": 0.7, "tembus": False},
        })
        restored = checkpoint.model_dari_checkpoint(checkpoint.ekspor_checkpoint(model))
        glb = export.glb(restored)
        self.assertEqual(glb[:4], b"glTF")
        self.assertGreater(len(glb), 100)
        self.assertGreater(len(restored["garis_glb"]), 0)


if __name__ == "__main__":
    unittest.main()
