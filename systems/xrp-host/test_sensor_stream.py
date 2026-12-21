"""Offline next-reading tests. Only temporary checkpoints and synthetic packets."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock, skipUnless

import numpy as np

from sensor_stream import Stream


BASE = Path(__file__).resolve().parent / "data/full/offline/floor/brain.npz"


@skipUnless(BASE.is_file(), "Requires the original local floor checkpoint.")
class SensorStreamTests(TestCase):
    def setUp(self):
        for target in ("serial.Serial", "socket.create_connection"):
            self.enterContext(mock.patch(target, side_effect=AssertionError("Unexpected live I/O")))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.s = Stream(self.root)
        self.addCleanup(lambda: self.s.close())
        self.now = datetime.now(timezone.utc)
        self.frame = 0

    def packet(self, cm=19., **changes):
        self.frame += 1
        self.now += timedelta(milliseconds=200)
        row = dict(frame=self.frame, time=self.now.isoformat(), age_ms=10,
                   left=.517, right=.572, cm=cm, powered=False, button=False,
                   stand=False, connected=True)
        row.update(changes)
        return row

    def weights(self):
        return self.s.brain.brain.weights.copy()

    def assert_unpaired(self, summary):
        for key in ("predicted", "correct", "frozen", "repeat"):
            self.assertIsNone(summary[key], key)
        self.assertEqual(summary["changed"], 0)

    def test_prequential_scores_and_band_edges(self):
        previous = None
        updates = 0
        for seq, (cm, actual) in enumerate(((24.99, 0), (25., 1), (34.99, 1),
                                            (35., 2), (44., 2), (19., 0)), 1):
            weights = self.weights()
            result = self.s.accept(self.packet(cm))
            self.assertEqual(result["seq"], seq)
            self.assertEqual(result["band"], actual)
            self.assertIn(result["forecast"], (0, 1, 2))
            if previous is None:
                self.assert_unpaired(result)
            else:
                self.assertEqual(result["predicted"], previous["forecast"])
                self.assertIs(result["correct"], previous["forecast"] == actual)
                self.assertEqual(result["repeat"], previous["band"])
                self.assertIn(result["frozen"], (0, 1, 2))
            delta = int(np.count_nonzero(weights != self.weights()))
            self.assertEqual(result["changed"], delta)
            updates += int(delta > 0)
            self.assertEqual(result["updates"], updates)
            previous = result
        self.assertGreater(updates, 0)

    def test_exact_duplicate_does_not_replace_forecast_or_teach(self):
        packet = self.packet()
        first = self.s.accept(packet)
        before = self.weights()
        self.assertIsNone(self.s.accept(packet.copy()))
        np.testing.assert_array_equal(self.weights(), before)
        second = self.s.accept(self.packet(45.))
        self.assertEqual(second["seq"], first["seq"] + 1)
        self.assertEqual(second["predicted"], first["forecast"])
        self.assertEqual(second["repeat"], first["band"])

    def test_bad_frames_do_not_train_or_count(self):
        before = self.weights()
        invalid = (dict(powered=True), dict(button=True), dict(stand=True),
                   dict(connected=False), dict(age_ms=9999), dict(age_ms=-1),
                   dict(cm=None), dict(cm=float("nan")), dict(cm=1.), dict(cm=65535),
                   dict(left=-.01), dict(right=1.01), dict(left=float("inf")))
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.s.accept(self.packet(**change))
        np.testing.assert_array_equal(before, self.weights())
        good = self.s.accept(self.packet())
        self.assert_unpaired(good)
        self.assertEqual((good["seq"], good["updates"]), (1, 0))

    def test_power_change_breaks_a_pending_pair(self):
        first = self.s.accept(self.packet(19.))
        with self.assertRaises(ValueError):
            self.s.accept(self.packet(44., powered=True))
        after = self.s.accept(self.packet(44.))
        self.assert_unpaired(after)
        self.assertEqual(after["seq"], first["seq"] + 1)

    def test_pause_ignores_input_and_resume_starts_a_new_pair(self):
        self.assertEqual(self.s.mode, "learn")
        first = self.s.accept(self.packet(44.))
        self.s.set_mode("pause")
        before = self.weights()
        for cm in (19., 30., 44.):
            self.assertIsNone(self.s.accept(self.packet(cm)))
        self.s.set_mode("learn")
        resumed = self.s.accept(self.packet(19.))
        self.assert_unpaired(resumed)
        self.assertEqual(resumed["seq"], first["seq"] + 1)
        np.testing.assert_array_equal(self.weights(), before)

    def test_gap_and_mode_changes_never_bridge_a_prediction(self):
        self.s.accept(self.packet(44.))
        self.s.gap()
        self.assert_unpaired(self.s.accept(self.packet(19.)))
        self.s.set_mode("test")
        self.assert_unpaired(self.s.accept(self.packet(44.)))
        self.s.set_mode("pause")
        self.s.set_mode("learn")
        self.assert_unpaired(self.s.accept(self.packet(19.)))

    def test_timing_gaps_and_lab_restarts_break_pairs(self):
        self.s.accept(self.packet(44.))
        self.now += timedelta(seconds=3)
        delayed = self.s.accept(self.packet(19.))
        self.assert_unpaired(delayed)
        self.frame = 0
        restarted = self.s.accept(self.packet(44.))
        self.assert_unpaired(restarted)
        self.assertGreater(restarted["segment"], delayed["segment"])
        self.assertEqual(self.s.accept(self.packet(19.))["interval_ms"], 200.)

    def test_bad_timestamps_reject_and_discard_pending_forecast(self):
        original = self.packet(44.)
        self.s.accept(original)
        for timestamp in (original["time"], "2000-01-01T10:00:00", "no timestamp"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                self.s.accept(self.packet(19., time=timestamp))
        self.assert_unpaired(self.s.accept(self.packet(30.)))

    def test_test_mode_scores_shifted_inputs_without_learning(self):
        self.s.set_mode("test")
        before = self.weights()
        previous = self.s.accept(self.packet(19.))
        for cm in (44., 44., 30., 19., 44.):
            result = self.s.accept(self.packet(cm))
            self.assertEqual(result["predicted"], previous["forecast"])
            self.assertEqual(result["repeat"], previous["band"])
            self.assertEqual((result["changed"], result["updates"]), (0, 0))
            previous = result
        np.testing.assert_array_equal(before, self.weights())

    def test_checkpoint_resumes_weights_and_counts_without_pending_pair(self):
        before = self.weights()
        for cm in (44., 44., 44., 19., 19., 30., 30., 44.):
            last = self.s.accept(self.packet(cm))
        learned = self.weights()
        self.assertGreater(last["updates"], 0)
        self.assertTrue(np.any(learned != before))
        self.s.close()
        self.s = Stream(self.root)
        np.testing.assert_array_equal(self.weights(), learned)
        first = self.s.accept(self.packet(19.))
        self.assert_unpaired(first)
        self.assertEqual(first["seq"], last["seq"] + 1)
        self.assertEqual(first["updates"], last["updates"])
        np.testing.assert_array_equal(self.weights(), learned)

    def test_stationary_then_shifted_stream_has_a_frozen_control(self):
        original = BASE.read_bytes()
        frozen = self.s.frozen.brain.weights.copy()
        observed = set()
        prior = self.s.accept(self.packet(44.))
        for cm in (44.,) * 8 + (19.,) * 8 + (44.,) * 8:
            current = self.s.accept(self.packet(cm))
            previous_band = prior["band"]
            observed.add(previous_band)
            self.assertIn(current["frozen"], (0, 1, 2))
            self.assertEqual(current["repeat"], previous_band)
            self.assertEqual(current["predicted"], prior["forecast"])
            prior = current
        self.assertEqual(observed, {0, 2})
        self.assertGreater(current["updates"], 0)
        np.testing.assert_array_equal(self.s.frozen.brain.weights, frozen)
        self.assertEqual(BASE.read_bytes(), original)

    def test_traces_and_deltas_match_the_active_checkpoint(self):
        for cm in (44., 44., 19., 19., 30., 30.):
            before = self.weights()
            result = self.s.accept(self.packet(cm))
            trace = self.s.latest
            self.assertEqual(trace["slots"][-1], result["forecast"])
            self.assertEqual(trace["sweeps"][-1], result["steps"])
            self.assertEqual(trace["version"], self.s.graph["version"])
            self.assertEqual(len(trace["states"][-1]), 281)
            self.assertAlmostEqual(trace["residuals"][-1], result["residual"], places=10)
            self.assertLessEqual(result["residual"], result["tolerance"])
            after = self.weights()
            np.testing.assert_array_equal(np.asarray(self.s.graph["edges"])[:, 2], after)
            if result["changed"]:
                self.assertEqual(self.s.delta_seq, result["seq"])
                np.testing.assert_array_equal(self.s.delta, after - before)
                self.assertEqual(result["increased"], int(np.sum(after > before)))
        self.assertGreater(self.s.delta_seq, 0)

    def test_only_measured_inputs_reach_the_model_and_history(self):
        token = "synthetic-lab-token-never-export"
        row = self.packet(token=token, choice="signal", previous="signal",
                          commanded_degrees=90, delta_encoder_counts=[77, 55])
        self.s.accept(row)
        self.assertEqual(self.s.latest["row"], {k:row[k] for k in ("left", "right", "cm")})
        self.assertNotIn(token, json.dumps(list(self.s.history)))
        self.assertNotIn(token, json.dumps(self.s.latest))
        for file in self.root.iterdir():
            if file.is_file():
                self.assertNotIn(token.encode(), file.read_bytes())
