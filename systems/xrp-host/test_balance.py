"""Offline trim rules and weight visualization. Never open a serial connection."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from cadence import Brain

from balance import effort, latest_packet, seed, target
from pilot import DATA, Pilot


TRIMS = (-2, -1, 0, 1, 2)


class BalanceRuleTests(TestCase):
    def test_reduces_only_the_faster_side(self):
        expected = [[26, 28], [27, 28], [28, 28], [28, 27], [28, 26]]
        for trim, pair in zip(TRIMS, expected, strict=True):
            with self.subTest(trim=trim):
                self.assertEqual(effort(trim), pair)
                self.assertTrue(all(type(n) is int for n in effort(trim)))

    def test_deadband_and_one_step_saturation(self):
        for trim in TRIMS:
            for gap in (-2, -1, 0, 1, 2):
                self.assertEqual(target([30, 30 + gap], trim), trim)
            for slower, faster in ((5, 8), (5, 120), (34, 38), (36, 47), (117, 120)):
                with self.subTest(trim=trim, slower=slower, faster=faster):
                    self.assertEqual(target([slower, faster], trim), min(2, trim + 1))
                    self.assertEqual(target([faster, slower], trim), max(-2, trim - 1))
        self.assertEqual(target([5, 5], 2), 2)
        self.assertEqual(target([120, 120], -2), -2)

    def test_trim_must_be_a_plain_integer_in_range(self):
        for bad in (-3, 3, False, True, None, 0., -1., 2., "1", [0], np.int64(1)):
            with self.subTest(trim=bad):
                with self.assertRaises(ValueError):
                    effort(bad)
                # Even a tie must validate the incoming trim.
                with self.assertRaises(ValueError):
                    target([30, 30], bad)

    def test_refuses_malformed_stalled_and_outlier_counts(self):
        invalid = [None, [], [30], [30, 31, 32], (36, 47), "47", {"left": 36, "right": 47}]
        for bad in (None, True, -1, 0, 4, 121, 36., "36", np.int64(36), float("nan")):
            invalid.extend(([bad, 36], [36, bad]))
        for pair in invalid:
            with self.subTest(counts=pair), self.assertRaises(ValueError):
                target(pair, 0)


class BalanceReplayTests(TestCase):
    def setUp(self):
        # Only import the archived inputs. Never copy an existing balance study.
        paths = (
            "steps.jsonl", "stand/trial-002.json", "stand/trial-003.json",
            "stand/first-trial.json", "stand/lessons.json", "stand/brain-2.npz",
            "stand/motion-prep/verified-stop.json", "stand/motion-prep/verified-forward.json",
        )
        if not all((DATA / path).is_file() for path in paths):
            self.skipTest("This machine lacks the private raised-wheel recordings.")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "data"
        self.inputs = {}
        for path in paths:
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(DATA / path, dest)
            self.inputs[dest] = dest.read_bytes()
        self.folder = root / "stand"
        seed(Pilot(self.folder))
        self.packet = latest_packet(self.folder)

    def test_two_recorded_pulses_and_recommendation(self):
        self.assertEqual(self.packet["source"], "balance")
        json.dumps(self.packet, allow_nan=False)
        info = self.packet["balance"]
        self.assertEqual(info["origin"], "recorded")
        self.assertIsInstance(info["id"], str)
        self.assertTrue(info["id"])
        self.assertEqual(datetime.fromisoformat(info["time"]).utcoffset(), timedelta(0))
        self.assertGreater(info["learn_ms"], 0)
        self.assertEqual([row["counts"] for row in info["history"]], [[36, 47], [34, 38]])
        self.assertEqual([row["effort"] for row in info["history"]], [[28, 28], [28, 28]])
        self.assertEqual(info["counts"], [34, 38])
        self.assertEqual(info["gap"], 4)
        self.assertEqual(info["tolerance"], 2)
        self.assertEqual(info["trim"], 0)
        self.assertEqual(info["effort"], [28, 28])
        self.assertEqual(info["choice"], 1)
        self.assertEqual(info["next"], [28, 27])
        self.assertEqual({p: p.read_bytes() for p in self.inputs}, self.inputs)

    def test_every_signed_update_and_sweep_matches_the_displayed_network(self):
        root = self.folder / "balance"
        runs = sorted(root.glob("run-*"))
        self.assertEqual([run.name for run in runs], ["run-000001", "run-000002"])
        old, new = [Brain.load(run / "candidate.npz", backend="cpu") for run in runs]
        graph, info = self.packet["graph"], self.packet["balance"]
        n = new.connectome.n
        self.assertEqual(old.connectome.n, n)
        groups = []
        start = 0
        for name in ("sensory", "association", "prefrontal", "motor"):
            indices = getattr(new, name + "_index")
            np.testing.assert_array_equal(indices, np.arange(start, start + len(indices)))
            groups.append([name, start, len(indices)])
            start += len(indices)
        self.assertEqual(start, n)
        self.assertEqual(graph["groups"], groups)
        self.assertEqual(len(new.motor_index), len(TRIMS))

        # Edge index is significant. A permuted delta list would light the wrong synapses.
        edges = np.asarray(graph["edges"])
        self.assertEqual(edges.shape, (len(new.brain.weights), 3))
        for model in (old, new):
            np.testing.assert_array_equal(edges[:, 0], model.connectome.pre)
            np.testing.assert_array_equal(edges[:, 1], model.connectome.post)
        np.testing.assert_array_equal(edges[:, 2], new.brain.weights)
        delta = new.brain.weights - old.brain.weights
        np.testing.assert_array_equal(info["delta"], delta)
        self.assertGreater(np.count_nonzero(delta), 0)
        self.assertEqual(info["changed"], int(np.count_nonzero(delta)))
        dense = np.zeros((n, n))
        np.add.at(dense, (new.connectome.pre, new.connectome.post), edges[:, 2])
        np.testing.assert_allclose(dense, new.brain.dense())

        self.assertEqual(len(self.packet["frames"]), 1)
        frame = self.packet["frames"][0]
        self.assertIsNotNone(frame["frame"])
        self.assertIs(frame["qualified"], True)
        self.assertEqual(frame["choice"], str(info["choice"]))
        self.assertGreater(frame["settle_ms"], 0)
        steps = frame["steps"]
        self.assertGreater(steps, 0)
        self.assertLessEqual(steps, frame["budget"])
        self.assertEqual(frame["sweeps"], list(range(steps + 1)))
        states = np.asarray(frame["states"])
        self.assertEqual(states.shape, (steps + 1, n))
        self.assertTrue(np.isfinite(states).all())
        self.assertTrue(np.any(states[-1]))
        self.assertEqual(TRIMS[int(np.argmax(states[-1, new.motor_index]))], info["choice"])
        self.assertEqual(len(frame["residuals"]), steps + 1)
        self.assertTrue(np.isfinite(frame["residuals"]).all())
        self.assertAlmostEqual(frame["residuals"][-1], frame["residual"], places=12)
        self.assertLessEqual(frame["residual"], frame["tolerance"])
