"""Offline tests for the visual observer. No serial, motion or user lessons."""
import json
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from brain_trace import graph, trace
from pilot import ACTIONS, ENCODER, Pilot, create_brain, evaluate, features


POSES = [
    dict(left=.1, right=.1, cm=40),
    dict(left=.8, right=.8, cm=40),
    dict(left=.8, right=.1, cm=40),
    dict(left=.1, right=.8, cm=40),
    dict(left=.8, right=.8, cm=20),
]


class TraceTests(TestCase):
    def check_replay(self, brain, row):
        expected = evaluate(brain, row)
        last = dict(brain.last_settlement)
        before = graph(brain)
        result = trace(brain, row, expected)
        self.assertEqual(dict(brain.last_settlement), last)
        self.assertEqual(graph(brain), before)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        steps = expected["steps"]
        self.assertEqual(result["sweeps"], list(range(steps + 1)))
        self.assertEqual(len(result["residuals"]), steps + 1)
        self.assertAlmostEqual(result["residuals"][-1], expected["residual"], places=14)
        self.assertLessEqual(result["residuals"][-1], expected["tolerance"])
        activations = np.array(result["states"])
        self.assertEqual(activations.shape, (steps + 1, 83))
        self.assertTrue(np.all(activations[0] == 0))
        # Independently compare *every* replayed sweep to Cadence's trajectory API.
        drive = brain.stimulus(ENCODER(features(row)), memory=False)
        reference = brain.brain.settle_batch(drive, steps=steps, trajectory=True)
        np.testing.assert_allclose(activations[1:], reference.trajectory[:, 0, :],
                                   rtol=1e-12, atol=1e-14)
        self.assertEqual(ACTIONS[np.argmax(activations[-1, brain.motor_index])],
                         expected["choice"])
        return activations

    def test_untrained_from_rest(self):
        brain = create_brain()
        activity = self.check_replay(brain, POSES[2])
        self.assertTrue(np.any(activity[1, brain.sensory_index]))
        self.assertTrue(np.any(activity[2, brain.association_index]))
        self.assertTrue(np.any(activity[3, brain.motor_index]))
        self.assertFalse(np.any(activity[:, brain.prefrontal_index]))

    def test_connectivity_and_effective_weights(self):
        brain = create_brain()
        data = graph(brain)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(data["groups"], [["sensory", 0, 30], ["association", 30, 24],
                                         ["prefrontal", 54, 24], ["motor", 78, 5]])
        self.assertEqual(len(data["edges"]), 1536)
        weights = np.zeros((83, 83))
        for src, dst, weight in data["edges"]:
            weights[src, dst] += weight
        np.testing.assert_allclose(weights, brain.brain.dense())

    def test_teach_and_load(self):
        with TemporaryDirectory() as directory:
            pilot = Pilot(directory)
            old = graph(pilot.brain)
            old_decision = evaluate(pilot.brain, POSES[0])
            for row, label in zip(POSES, ACTIONS):
                pilot.teach(row, label)
                self.check_replay(pilot.brain, row)
            self.assertNotEqual(old, graph(pilot.brain))
            resumed = Pilot(directory)
            self.assertEqual(graph(pilot.brain), graph(resumed.brain))
            for row in POSES:
                self.check_replay(resumed.brain, row)
            with self.assertRaises(ValueError):
                trace(resumed.brain, POSES[0], old_decision)

    def test_rejection_prevents_false_trace(self):
        brain = create_brain()
        row = POSES[1]
        decision = evaluate(brain, row)
        other = next(a for a in ACTIONS if decision["choice"] != a)
        for mismatch in (dict(qualified=False), dict(steps=0), dict(choice=other),
                         dict(residual=1e-3), dict(residual=float("nan")),
                         dict(tolerance=.5), dict(budget=1)):
            with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                trace(brain, row, dict(decision, **mismatch))
        for invalid in (None, float("nan"), -1, 65535):
            with self.assertRaises(ValueError):
                trace(brain, dict(row, cm=invalid), decision)
