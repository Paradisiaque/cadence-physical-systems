"""Synthetic range timeline with two threshold crossings and a one-microsecond gap edge."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from replay_range import analyze, sensor_stream


def timeline():
    # Fixed synthetic reference. No archived XRP samples or stored weights.
    samples = [
        # stamp_us, cm, band, next, prior, repeat, frozen, correct, changed, updates, segment, dt
        (0,       56.,  2, 0, None, None, None, None,     0, 0, 1, None),
        (100000,  55.,  2, 2,    0,    2,    0, False, 3616, 1, 1, 100.),
        (750000,  54.,  1, 2,    2,    2,    0, False, 5200, 2, 1, 650.),
        (950000,  53.9, 0, 2,    2,    1,    0, False, 5200, 3, 1, 200.),
        (1600001, 56.,  2, 2, None, None, None, None,     0, 3, 2, None),
        (1700001, 56.,  2, 2,    2,    2,    0, True,     0, 3, 2, 100.),
    ]
    fields = ("band", "forecast", "predicted", "repeat", "frozen", "correct", "changed",
              "updates", "segment", "interval_ms")
    return [
        dict(seq=i, stamp_us=stamp, elapsed_ms=round(stamp / 1000, 1),
             reading=dict(left=.51, right=.56, cm=cm, yaw=0., counts=[0, 0],
                          powered=True, button=False),
             forecast=dict(zip(fields, forecast, strict=True)))
        for i, (stamp, cm, *forecast) in enumerate(samples)
    ]


class RangeReplayTests(TestCase):
    def test_next_observation_scored_once_and_never_across_a_gap(self):
        samples = timeline()
        original = json.dumps(samples)
        with TemporaryDirectory() as folder:
            unused = Path(folder) / "missing.npz"
            with mock.patch.object(sensor_stream, "SOURCE", unused), \
                 mock.patch("socket.create_connection", side_effect=AssertionError("Network I/O")):
                result = analyze(samples)
                self.assertEqual(sensor_stream.SOURCE, unused)
                self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertEqual(original, json.dumps(samples))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["total"], 6)
        self.assertEqual(result["origin_cm"], 56)
        self.assertEqual(result["thresholds_cm"], [54, 55])
        self.assertEqual(result["bands"], {"0": 1, "1": 1, "2": 4})
        self.assertEqual((result["segments"], result["gaps"]), (2, 1))
        self.assertEqual((result["scored"], result["transitions"]), (4, 2))
        self.assertEqual(result["updates"], 3)
        self.assertEqual(result["changed_weights"], 14016)
        for model, hits, changed_hits in [("online", 1, 0), ("frozen", 1, 1), ("repeat", 2, 0)]:
            self.assertEqual(result["scores"][model], dict(correct=hits, total=4, accuracy=hits/4))
            self.assertEqual(result["transition_scores"][model],
                             dict(correct=changed_hits, total=2, accuracy=changed_hits/2))

    def test_first_observation_has_no_outcome(self):
        result = analyze(timeline()[:1])
        self.assertEqual((result["updates"], result["scored"], result["gaps"]), (0, 0, 0))
        for key in ("scores", "transition_scores"):
            for score in result[key].values():
                self.assertEqual(score, dict(correct=0, total=0, accuracy=None))

    def test_rejects_tampered_forecasts_and_update_events(self):
        for key, value in (("correct", 0), ("predicted", 1), ("frozen", 1), ("repeat", 0),
                           ("forecast", 1), ("band", 1), ("updates", 0), ("changed", 0),
                           ("segment", 2), ("interval_ms", 99.)):
            samples = timeline()[:2]
            samples[1]["forecast"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                analyze(samples)

    def test_rejects_time_order_gaps_and_invalid_sensor_state(self):
        with self.assertRaises(ValueError):
            analyze([])
        for key, value in (("stamp_us", 0), ("seq", 2), ("elapsed_ms", -1), ("stamp_us", 650001)):
            samples = timeline()[:2]
            samples[1][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "observation 1"):
                analyze(samples)
        for key, value in (("cm", 49), ("left", float("nan")), ("powered", False)):
            samples = timeline()[:1]
            samples[0]["reading"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "observation 0"):
                analyze(samples)

    def test_reports_nonzero_count_variation(self):
        samples = timeline()[:2]
        count = samples[1]["forecast"]["changed"]
        first = analyze(samples)["changed_weight_differences"]
        replayed = first[0]["replayed"] if first else count
        samples[1]["forecast"]["changed"] = replayed - 1
        self.assertEqual(analyze(samples)["changed_weight_differences"],
                         [dict(seq=1, recorded=replayed-1, replayed=replayed)])
