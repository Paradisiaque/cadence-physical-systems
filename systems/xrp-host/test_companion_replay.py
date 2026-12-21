"""The companion simulations run with no local lesson files or pretrained models."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from companion_replay import replay
import sensor_stream


class CompanionReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            unused = Path(tmp)/"missing-floor.npz"
            with mock.patch.object(sensor_stream, "SOURCE", unused), \
                 mock.patch("socket.create_connection", side_effect=AssertionError("Unexpected network I/O")):
                cls.result = replay()
                if sensor_stream.SOURCE != unused or list(Path(tmp).iterdir()):
                    raise AssertionError("The temporary simulation changed the source configuration.")

    def test_stripe_and_action_replays(self):
        json.dumps(self.result, allow_nan=False)
        self.assertTrue(self.result["simulated"])
        stripe = self.result["stripe"]
        self.assertEqual(stripe["frames"], sum(stripe["actions"].values()))
        self.assertLess(stripe["max_horizontal_offset_cm"], 2.25)
        self.assertTrue(stripe["signal_held_six_frames"])
        self.assertAlmostEqual(stripe["final_sonar_cm"], 20, delta=1)
        five = self.result["five_actions"]
        self.assertEqual(five["matched"], 5)
        self.assertEqual([r["slots"] for r in five["results"]],
                         [[0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])

    def test_range_forecasting_and_overshoot(self):
        slow, fast = self.result["range"]
        self.assertEqual([slow["speed_cm_s"], fast["speed_cm_s"]], [1.8, 10.])
        for result in (slow, fast):
            self.assertEqual(result["scored"], result["frames"] - len(result["headings"]))
            self.assertEqual(result["scored"], result["repeat_correct"] + result["band_changes"])
            self.assertGreater(result["updates"], 0)
            self.assertLessEqual(result["correct_on_changes"], result["band_changes"])
        self.assertEqual(len(slow["headings"]), 3)
        self.assertTrue(all(10 <= leg["final_cm"] <= 12 for leg in slow["headings"]))
        self.assertEqual(len(fast["headings"]), 1)
        self.assertGreater(fast["headings"][0]["overshoot_cm"], 0)
