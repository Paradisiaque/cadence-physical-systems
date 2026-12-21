"""In-memory synthetic forecasts, measured-outcome fixtures and temporary checkpoints."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
from cadence import Brain
from cadence.learning import OPEN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "002-xrp-steering"))

from steering import Steering
from yaw_study import YawStudy


ROW = dict(left=.51, right=.57, cm=50.)


class YawTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = Steering.fit()

    def setUp(self):
        self.study = YawStudy(self.policy)

    def test_learning_is_separate_and_checkpoint_reloads(self):
        original = self.policy.brain
        before = original.brain.weights.copy()
        updates = original.learner.updates
        first = self.study.predict(ROW, -10)
        self.assertTrue(first["qualified"])
        self.assertEqual(first["before_sha256"], first["frozen_sha256"])
        self.assertEqual(first["prediction"], "still")
        self.assertEqual(first["frozen"], "still")
        self.assertIsNone(first["repeat"])
        self.assertNotIn("actual", first)
        self.assertNotIn("delta_deg", first)
        old = self.study._brain.brain.weights.copy()
        self.assertEqual(first["before_sha256"], sha256(old.tobytes()).hexdigest())
        result = self.study.observe(1.3)
        self.assertTrue(result["accepted"])
        self.assertFalse(result["correct"])
        self.assertIsNone(result["repeat_correct"])
        self.assertTrue(result["rule_correct"])
        self.assertGreater(result["changed_weights"], 0)
        self.assertNotEqual(result["after_sha256"], first["before_sha256"])
        second = self.study.predict(ROW, -10)
        self.assertEqual(second["prediction"], "left")
        self.assertEqual(second["repeat"], "left")
        self.assertEqual(second["frozen"], "still")
        self.assertEqual(second["frozen_sha256"], first["frozen_sha256"])
        self.assertEqual(second["before_sha256"], result["after_sha256"])
        self.study.discard()
        with TemporaryDirectory() as tmp:
            path = self.study.save(Path(tmp)/"yaw.npz")
            saved = Brain.load(path, backend="cpu")
            self.assertEqual(tuple(saved.learner.slot_sizes), (2, 2, 2, 3))
            self.assertEqual(saved.learner.updates, updates + 1)
            self.assertEqual(sha256(saved.brain.weights.tobytes()).hexdigest(), result["after_sha256"])
            self.assertEqual(np.count_nonzero(old != saved.brain.weights), result["changed_weights"])
        np.testing.assert_array_equal(original.brain.weights, before)
        self.assertEqual(original.learner.updates, updates)
        self.assertEqual(tuple(original.learner.slot_sizes), (2, 2, 2))
        json.dumps([first, result, second], allow_nan=False)

    def test_goal_and_measured_yaw_have_opposite_sign_conventions(self):
        cases = [(-5, .25, "left"), (5, -.25, "right"), (0, 0, "still"),
                 (2, .2499, "still"), (-2, -.2499, "still")]
        previous = None
        for goal, measured, expected in cases:
            vote = self.study.predict(ROW, goal)
            self.assertEqual(vote["rule"], expected)
            self.assertEqual(vote["repeat"], previous)
            result = self.study.observe(measured)
            self.assertEqual(result["actual"], expected)
            self.assertEqual(result["repeat_correct"], None if previous is None else previous == expected)
            self.assertTrue(result["accepted"])
            previous = expected

    def test_only_observed_category_is_taught_and_forecast_cannot_be_overwritten(self):
        row = dict(ROW, delta_deg=99)
        proposal = self.study.predict(row, -10)
        proposal["prediction"] = "right"
        row.update(left=.1, cm=20)
        with self.assertRaises(RuntimeError):
            self.study.predict(row, 5)
        with mock.patch.object(Brain, "lesson", autospec=True, side_effect=Brain.lesson) as lesson:
            result = self.study.observe(-2.)
        self.assertEqual(result["prediction"], "still")
        self.assertFalse(result["correct"])
        self.assertFalse(result["rule_correct"])
        self.assertEqual(result["actual"], "right")
        self.assertEqual(lesson.call_count, 1)
        self.assertEqual(lesson.call_args.args[2].tolist(), [[OPEN, OPEN, OPEN, 2]])
        self.assertFalse(lesson.call_args.kwargs["record_demo"])
        reference = YawStudy(self.policy)
        reference.predict(ROW, -10)
        self.assertEqual(reference.observe(-2.), result)
        with self.assertRaises(RuntimeError):
            self.study.observe(-2.)
        self.study.predict(ROW, 0)
        self.study.discard()
        with self.assertRaises(RuntimeError):
            self.study.observe(0)

    def test_invalid_or_unsettled_cues_cannot_start_a_lesson(self):
        for row, goal in [(dict(ROW, left=float("nan")), 0), (dict(ROW, cm=None), 0),
                          (ROW, float("inf")), (ROW, True), (ROW, 181)]:
            self.assertFalse(self.study.predict(row, goal)["qualified"])
            with self.assertRaises(RuntimeError):
                self.study.observe(0)
        for brain in (self.study._brain, self.study._frozen):
            with mock.patch.object(brain, "predict", side_effect=RuntimeError("refused")):
                self.assertFalse(self.study.predict(ROW, 0)["qualified"])
                with self.assertRaises(RuntimeError):
                    self.study.observe(0)

    def test_invalid_measurement_consumes_prediction_without_training(self):
        for delta in [None, False, "0", float("inf"), -float("inf"), float("nan")]:
            prediction = self.study.predict(ROW, 10)
            self.assertIsNone(prediction["repeat"])
            result = self.study.observe(delta)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["after_sha256"], prediction["before_sha256"])
            self.assertEqual(result["changed_weights"], 0)
            json.dumps(result, allow_nan=False)
            with self.assertRaises(RuntimeError):
                self.study.observe(1)

    def test_refused_and_nonfinite_lessons_are_rolled_back(self):
        def corrupt(brain, *args, **kwargs):
            damaged = brain.brain.weights.copy()
            damaged[0] = np.nan
            brain.learner = mock.Mock(brain=mock.Mock(weights=damaged))
            return dict(accepted=1, qualified=1)

        for outcome in [RuntimeError("refused"), lambda *a, **kw: dict(accepted=1, qualified=0),
                        corrupt]:
            prediction = self.study.predict(ROW, 10)
            self.assertEqual(prediction["before_sha256"], prediction["frozen_sha256"])
            with mock.patch.object(Brain, "lesson", autospec=True, side_effect=outcome):
                result = self.study.observe(-.5)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["changed_weights"], 0)
            self.assertEqual(result["after_sha256"], prediction["before_sha256"])
        self.assertTrue(self.study.predict(ROW, 10)["qualified"])
        self.assertTrue(self.study.observe(-.5)["accepted"])
