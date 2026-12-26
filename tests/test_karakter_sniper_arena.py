import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(__file__))

class TestKarakterSniperArena(unittest.TestCase):
    def test_master_has_118_unique_stable_ids(self):
        path = os.path.join(ROOT, "data", "karakter_sniper_arena.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data), 118)
        ids = [x["character_id"] for x in data]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "SA-001")
        self.assertEqual(ids[-1], "SA-118")

    def test_no_unvalidated_taxonomy_assignment(self):
        path = os.path.join(ROOT, "data", "karakter_sniper_arena.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertTrue(all(x["classification_id"] is None for x in data))
        self.assertTrue(all(x["status_pemetaan"] == "belum_divalidasi" for x in data))

if __name__ == "__main__":
    unittest.main()
