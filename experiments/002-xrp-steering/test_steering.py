"""Synthetic steering checks. No XRP sessions, lab files or saved robot models."""
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from cadence import Brain
import numpy as np

from steering import Steering, _encode


SLOTS = {"left": [0, 1, 0], "right": [1, 0, 0], "forward": [1, 1, 0], "stop": [0, 0, 0]}
ROW = dict(left=.51, right=.56, cm=56.1)


class SteeringTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Steering.fit()

    def test_real_cadence_topology(self):
        b = self.policy.brain
        self.assertIsInstance(b, Brain)
        self.assertEqual(b.learner.updates, 100)
        self.assertEqual(tuple(b.learner.slot_sizes), (2, 2, 2))
        self.assertEqual((b.connectome.n, len(b.connectome.pre)), (278, 8176))
        self.assertEqual(b.describe()["layout"]["inputs"], 46)

    def test_held_out_poses_and_mixed_order(self):
        # None of these floor pairs appeared in training. Include both bounds,
        # the corners, long clearances, turn cues, and both stop and drive edges.
        pairs = list(product((.47581, .63577), (.52196, .68192))) + [(.51, .56)]
        cases = list(product(pairs, (2, 19.6, 34.8, 35, 40, 41.5, 56.1, 99.7, 150, 400),
                             (-180, -20, -12, -8, -5, -2, 0, 2, 5, 8, 12, 20, 180)))
        Random(187).shuffle(cases)
        for (left, right), cm, angle in cases:
            expected = ("stop" if cm <= 35 else "left" if angle <= -5 else
                        "right" if angle >= 5 else "forward")
            row = dict(left=left, right=right, cm=cm)
            with self.subTest(row=row, angle=angle):
                answer = self.policy.decide(row, angle)
                self.assertTrue(answer["qualified"])
                self.assertEqual(answer["choice"], expected)
                self.assertEqual(answer["slots"], SLOTS[expected])
                self.assertLessEqual(answer["residual"], answer["tolerance"])
                self.assertGreater(answer["steps"], 0)
                self.assertGreaterEqual(answer["settle_ms"], 0)

    def test_checkpoint_and_independent_raw_votes(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"steering.npz"
            self.policy.save(path)
            loaded = Steering.load(path)
            direct = Brain.load(path, backend="cpu")
            for angle in (12, 0, -12, 8, -8, 20, -20, 0):
                expected = self.policy.decide(ROW, angle)
                result = loaded.decide(ROW, angle)
                for key in ("slots", "choice", "steps", "residual", "tolerance"):
                    self.assertEqual(expected[key], result[key])
                raw = direct.predict(_encode([(.51, .56, 56.1, angle)]))
                self.assertEqual(raw[0].tolist(), result["slots"])
                json.dumps(result, allow_nan=False)
            # Equal input width alone does not identify a steering network.
            other = Path(root)/"other.npz"
            Brain.compose(inputs=46, actions=6, slots=(2, 2, 2), backend="cpu").save(other)
            with self.assertRaises(ValueError):
                Steering.load(other)

    def test_solver_controls_choice_even_if_goal_disagrees(self):
        # A controlled solver here verifies that decide never substitutes a turn
        # rule for the network. Independent authorization belongs to the caller.
        brain = mock.Mock(last_settlement=dict(qualified=True, steps=32,
                          max_residual=.00001, tolerance=.0003))
        policy = Steering(brain)
        brain.predict.return_value = np.array([[0, 1, 0]])
        self.assertEqual(policy.decide(ROW, 12)["choice"], "left")
        brain.predict.return_value = np.array([[1, 0, 1]])
        refused = policy.decide(ROW, 12)
        self.assertIsNone(refused["choice"])
        self.assertFalse(refused["qualified"])
        brain.predict.side_effect = RuntimeError("Refused")
        self.assertIsNone(policy.decide(ROW, 12)["slots"])
        self.assertEqual(brain.reset.call_count, 3)

    def test_invalid_inputs_never_reuse_previous_slots(self):
        self.assertEqual(self.policy.decide(ROW, 0)["choice"], "forward")
        invalid = [(ROW, a) for a in (None, True, "0", float("nan"), -181, 180.1)]
        invalid += [(dict(ROW, **change), 0) for change in
                    ({"left": -.01}, {"right": 1.1}, {"cm": None}, {"cm": 0},
                     {"cm": 401}, {"cm": float("inf")}, {"cm": True})]
        for row, angle in invalid + [({}, 0), (None, 0)]:
            answer = self.policy.decide(row, angle)
            self.assertFalse(answer["qualified"])
            self.assertIsNone(answer["slots"])
            self.assertIsNone(answer["choice"])
