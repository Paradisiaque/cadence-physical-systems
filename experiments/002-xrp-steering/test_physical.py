"""End-to-end replay and counterexamples with temporary copies of the public archive."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import replay_physical as physical
from steering import Steering


class PhysicalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Steering.fit()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.raw = Path(directory.name)
        for name in ("turns.json", "ble-preview.csv", "preflight.csv"):
            shutil.copyfile(physical.RAW / name, self.raw / name)
        self.turns = self.raw / "turns.json"
        self.data = json.loads(self.turns.read_text(encoding="utf-8"))
        self.enterContext(patch.object(physical, "RAW", self.raw))

    def test_matches_all_votes_and_no_third_turn_vote(self):
        with patch.object(self.model, "decide", wraps=self.model.decide) as decide:
            report, packet = physical.replay(self.model)
        json.dumps([report, packet], allow_nan=False)
        self.assertEqual(report["observations"], dict(preflight=20, preview=5, survey=5, total=30))
        self.assertEqual(report["preview"]["matched"], 15)
        self.assertEqual(report["preview"]["dispatched"], 0)
        self.assertEqual(report["preflight"]["recomputed_checks"], 40)
        self.assertEqual(report["preflight"]["logged_votes"], 0)
        self.assertEqual(report["summary"]["matched"], 17)
        self.assertEqual(decide.call_count, 15 + 40 + 2)
        self.assertEqual(report["checkpoint_sha256"],
                         "439eab63a8e7e29ae2609c61571222df9df9da6aecfd7512cabb1bdb414b98b1")
        turns = report["moves"]
        self.assertEqual([t["choice"] for t in turns], ["left", "right"])
        self.assertEqual([t["slots"] for t in turns], [[0, 1, 0], [1, 0, 0]])
        self.assertTrue(all(t["qualified"] for t in turns))
        self.assertEqual([t["counts"] for t in turns], [[0, 16], [17, 0]])
        self.assertAlmostEqual(turns[0]["yaw_delta"], 1.26470)
        self.assertAlmostEqual(turns[1]["yaw_delta"], -1.47438)
        self.assertAlmostEqual(turns[1]["error_deg"], 11.26689)
        self.assertEqual([t["drive_ms"] for t in turns], [101, 102])
        self.assertEqual(report["limits"]["limit_ms"], 100)
        self.assertEqual(report["limits"]["drive_max_ms"], 120)
        guard = report["forward"]
        self.assertFalse(guard["requested_vote"] or guard["dispatched"] or guard["in_range"])
        self.assertTrue(guard["withheld"] and guard["aligned"])
        self.assertEqual(guard["range_cm"], [40, 49.039])
        self.assertEqual(guard["cm"], 58.19588)
        self.assertAlmostEqual(guard["alignment_deg"], .20470)
        # Reference coordinates from the original survey, with no absolute IMU angle.
        self.assertAlmostEqual(packet["bearing"], .20470)
        self.assertAlmostEqual(packet["x"], -.00539993227)
        self.assertAlmostEqual(packet["y"], .53161371667)
        self.assertEqual(len(packet["path"]), 3)
        self.assertEqual(len(packet["points"]), 5)
        self.assertAlmostEqual(packet["points"][-1][0], .20251540451)
        self.assertAlmostEqual(packet["points"][-1][1], 58.72712230786)

    def _reject(self, message):
        self.turns.write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, message):
            physical.replay(self.model)

    def test_rejects_vote_and_geometry_corruption(self):
        for key, value, message in (
            ("error_deg", 10, "heading"),
            ("counts", [-17, 0], "encoder"),
            ("yaw_delta", 1.47438, "yaw"),
            ("drive_ms", 121, "timing"),
        ):
            with self.subTest(key=key), patch.dict(self.data["moves"][1], {key: value}):
                self._reject(message)
        for key, value in (("slots", [0, 1, 1]), ("qualified", False), ("residual", .001)):
            decision = self.data["moves"][0]["decision"]
            with self.subTest(key=key), patch.dict(decision, {key: value}):
                self._reject("qualified")

    def test_forward_guard_checks_inclusive_range_boundary(self):
        self.data["moves"][-1]["after"]["cm"] = 49.039
        self._reject("Forward hold")

    def test_rejects_preview_and_preflight_corruption(self):
        for name, key, value, message in (
            ("ble-preview.csv", "dispatched", "true", "preview"),
            ("ble-preview.csv", "arm_slot", "1", "qualified"),
            ("preflight.csv", "left_counts", "1", "stationary"),
        ):
            path = self.raw / name
            source = path.read_text(encoding="utf-8")
            with self.subTest(key=key):
                rows = list(csv.DictReader(source.splitlines()))
                rows[-1][key] = value
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                self._reject(message)
            path.write_text(source, encoding="utf-8")

    def test_rejects_incorrect_model_output_even_with_intact_log(self):
        wrong = dict(self.data["moves"][0]["decision"], slots=[0, 0, 0])
        with patch.object(self.model, "decide", return_value=wrong):
            self._reject("qualified")


if __name__ == "__main__":
    unittest.main()
