"""Offline tests for the four-action Cadence policy on synthetic measurements."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from cadence import Brain

from autonomy import ACTIONS, Policy, digest, encode, nursery


ORIGIN = 360.


def measurements(cm=56., yaw=ORIGIN):
    return [dict(left=.55, right=.60, cm=value, yaw=yaw)
            for value in (cm+.2, 92., cm)]


def outcome(proposal, before):
    """Supply synthetic feedback for whichever action the policy sampled."""
    action = proposal["choice"]
    if action == "stop":
        return dict(proposal, before=before, after=None, counts=[0, 0], reason="stop")
    counts, turn = {"forward": ([15, 18], .3), "left": ([0, 16], 1.3),
                    "right": ([17, 0], -1.5)}[action]
    after = dict(before, cm=before["cm"]-.7, yaw=before["yaw"]+turn)
    return dict(proposal, before=before, after=after, counts=counts, reason="pulse")


class PolicyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained, cls.report = Policy.train()

    def setUp(self):
        self.policy = deepcopy(self.trained)

    def test_held_out_performance_including_all_stops(self):
        # Recompute the greedy evaluation separately from stochastic deployment.
        rows, truth = nursery(729, 160)
        predictions = self.policy.brain.predict(encode(rows))
        correct = int(np.count_nonzero(predictions == truth))
        self.assertGreaterEqual(correct, 145)
        self.assertEqual((self.report["correct"], self.report["total"]), (correct, 160))
        stop = ACTIONS.index("stop")
        self.assertEqual(np.count_nonzero(truth == stop), 40)
        self.assertTrue(np.all(predictions[truth == stop] == stop))
        confusion = np.zeros((len(ACTIONS), len(ACTIONS)), int)
        np.add.at(confusion, (truth, predictions), 1)
        self.assertEqual(confusion.tolist(), self.report["confusion"])
        self.assertEqual(digest(self.policy.brain), self.report["weights"])

    def test_three_fresh_readings_give_a_qualified_distribution(self):
        rows = measurements()
        p = self.policy
        proposal = p.propose(rows, ORIGIN)
        self.assertTrue(p.brain.last_settlement["qualified"])
        self.assertGreater(proposal["steps"], 0)
        self.assertTrue(0 <= proposal["residual"] <= p.brain.last_settlement["tolerance"] <= .0003)
        self.assertEqual(proposal["near"], 56.)
        np.testing.assert_allclose(proposal["forecast"], 56. + p.effects)
        self.assertEqual(proposal["weights_before"], self.report["weights"])
        probabilities = np.asarray(proposal["probabilities"])
        self.assertEqual(probabilities.shape, (len(ACTIONS),))
        self.assertTrue(np.isfinite(probabilities).all() and (probabilities >= 0).all())
        self.assertAlmostEqual(probabilities.sum(), 1.)
        self.assertIn(proposal["choice"], ACTIONS)
        self.assertGreater(probabilities[ACTIONS.index(proposal["choice"])], 0.)

    def test_reject_missing_extra_and_nonfinite_input_before_sampling(self):
        rows = measurements()
        with patch.object(self.policy.brain, "act", side_effect=AssertionError("unexpected proposal")):
            for invalid in ([], rows[:2], rows+rows[:1], measurements(yaw=float("nan"))):
                with self.subTest(rows=invalid), self.assertRaises(ValueError):
                    self.policy.propose(invalid, ORIGIN)

    def test_observed_feedback_changes_real_weights_and_preserves_finite_state(self):
        p, rows = self.policy, measurements()
        proposal = p.propose(rows, ORIGIN)
        before = p.brain.brain.weights.copy()
        event = outcome(proposal, rows[-1])
        result = p.feedback(event, ORIGIN)
        after = p.brain.brain.weights
        self.assertTrue(np.isfinite(after).all())
        changed = int(np.count_nonzero(after != before))
        self.assertGreater(changed, 0)
        self.assertEqual(result["changed"], changed)
        self.assertNotEqual(result["weights_after"], proposal["weights_before"])
        self.assertEqual(result["weights_after"], digest(p.brain))
        self.assertTrue(-1 <= result["reward"] <= 1)
        self.assertTrue(np.isfinite([result["td_error"], result["dopamine"]]).all())
        self.assertFalse(result["done"])

    def test_unverified_response_cannot_train_or_consume_a_novel_bearing(self):
        p, rows = self.policy, measurements()
        proposal = p.propose(rows, ORIGIN)
        event = dict(proposal, before=rows[-1], after=dict(rows[-1], yaw=ORIGIN+3), counts=[0, 25])
        effects, bearings = p.effects.copy(), p.bearings.copy()
        with patch.object(p.brain, "learn", side_effect=AssertionError("unexpected learning")):
            for reason in ("motion limit", "travel limit", "turn unverified", "forward unverified",
                           "time or range", "unconfirmed", None):
                with self.subTest(reason=reason), self.assertRaises(ValueError):
                    p.feedback(dict(event, reason=reason), ORIGIN)
                self.assertEqual(proposal["weights_before"], digest(p.brain))
                np.testing.assert_array_equal(p.effects, effects)
                self.assertEqual(p.bearings, bearings)

    def test_saved_brain_replays_sampled_choices_and_online_updates(self):
        # Start from the nursery checkpoint, before the session-local effects
        # and explored headings have changed. Replay the same measured outcomes.
        p = self.policy
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"initial.npz"
            p.brain.save(path)
            replay = Policy(Brain.load(path, backend="cpu"))
        self.assertEqual(digest(replay.brain), digest(p.brain))
        yaw = ORIGIN
        distances = (56., 48., 51., 65., 46., 41.)
        for index, cm in enumerate(distances):
            rows = measurements(cm, yaw)
            proposal = p.propose(rows, ORIGIN)
            restored = replay.propose(rows, ORIGIN)
            self.assertEqual(restored["choice"], proposal["choice"])
            np.testing.assert_allclose(restored["probabilities"], proposal["probabilities"])
            self.assertEqual(restored["weights_before"], proposal["weights_before"])
            event = outcome(proposal, rows[-1])
            done = index == len(distances)-1
            result = p.feedback(event, ORIGIN, done)
            repeated = replay.feedback(deepcopy(event), ORIGIN, done)
            self.assertEqual(result["done"], done)
            for field in ("reward", "td_error", "dopamine"):
                self.assertAlmostEqual(result[field], repeated[field])
            self.assertEqual(result["changed"], repeated["changed"])
            self.assertEqual(result["weights_after"], repeated["weights_after"])
            np.testing.assert_array_equal(p.effects, replay.effects)
            self.assertEqual(p.bearings, replay.bearings)
            yaw = (event["after"] or event["before"])["yaw"]
