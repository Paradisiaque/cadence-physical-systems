"""CPU-only checks of the transfer build, archived rejection and simulation limits."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import sim_transfer as sim
from steering_study import study
from verify_transfer import _match, _report, _state, fit_verified


class TransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.yaw = fit_verified()

    def test_model_ready_for_fresh_feedback(self):
        self.assertEqual(self.model.brain.learner.updates, 124)
        self.assertEqual(self.yaw._brain.learner.updates, 124 + 158)
        self.assertEqual(sim._digest(self.yaw._brain), sim._digest(self.yaw._frozen))
        self.assertIsNone(self.yaw._previous)
        self.assertIsNone(self.yaw._pending)
        self.assertAlmostEqual(self.model.brain.learner.config.eta, .003)
        self.assertAlmostEqual(self.model.brain.learner.config.eta_bias, .0003)

    def test_incompatible_checkpoints_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "other.npz"
            self.model.save(path)
            with self.assertRaisesRegex(ValueError, "Invalid yaw checkpoint"):
                sim.load_yaw(self.model, path)
            self.yaw.save(path)
            with self.assertRaisesRegex(ValueError, "Incompatible Cadence steering"):
                sim.Steering.load(path)

    def test_no_forecast_on_hold_and_no_learning_in_evaluation(self):
        before = _state(self.model, self.yaw)
        with mock.patch.object(self.yaw, "predict", wraps=self.yaw.predict) as forecasts, \
             mock.patch.object(self.yaw, "observe", side_effect=AssertionError("Unexpected lesson")):
            events = [e for seed in sim.TEST for e in sim.episode(seed, self.model, self.yaw)]
        self.assertEqual(forecasts.call_count, 75)
        self.assertEqual(sum(e["held"] for e in events), 69)
        for e in events:
            window = e["recent_cm"] + [e["final_cm"]]
            self.assertEqual(e["held"], min(window) < 50 or max(window) > 100
                             or max(window) - min(window) > 3)
            if e["held"]:
                self.assertTrue({"prediction", "actual", "delta_deg", "counts"}.isdisjoint(e))
            else:
                self.assertEqual(e["prediction"], e["actual"])
                self.assertEqual(e["actual"], e["choice"])
        self.assertEqual(before, _state(self.model, self.yaw))
        self.assertIsNone(self.yaw._pending)

    def test_direction_is_built_into_the_simulated_body(self):
        for seed in sim.TEST:
            self.assertEqual(sim.episode(seed), sim.episode(seed))
            for action, sign, index in (("left", -1, 1), ("right", 1, 0)):
                body = sim.Body(seed)
                counts = body.pulse(action)
                self.assertGreater(sign * body.heading, .25)
                self.assertGreater(counts[index], 0)
                self.assertEqual(counts[1-index], 0)

    def test_reproduce_rejected_grid_with_original_learning_rates(self):
        # Retain standard rates for the 24 extra batches. Use the original
        # evaluation seeds only in this regression test, never in fit_verified.
        with mock.patch.object(sim, "replace", lambda config, **kwargs: config), \
             mock.patch.object(sim, "TEST", tuple(range(800, 812))):
            model, yaw, training, count = sim.fit()
            stats, _ = sim.evaluate(model, yaw)
        stats.update(training_seeds=list(sim.TRAIN), demonstrations=sum(map(len, training)),
                     yaw_lessons=count, steering_updates=model.brain.learner.updates, simulated=True)
        self.assertEqual(stats, _report("rejected"))
        self.assertFalse(stats["passed"])
        misses = [r for r in study(model)[1] if r["actual"] != r["expected"]]
        self.assertEqual(len(misses), 10)
        self.assertEqual({(r["cm"], r["error_deg"], r["actual"], r["expected"]) for r in misses},
                         {(2, 0, "forward", "stop"), (19.6, 0, "forward", "stop")})
        self.assertEqual(len({(r["left"], r["right"]) for r in misses}), 5)

    def test_roundoff_allowed_but_discrete_and_material_changes_fail(self):
        _match([1.], [1. + 1e-9], "sample")
        for before, after in ((1., 1.1), (False, 0), ("right", "left"), (1, 1.0), ([], [1])):
            with self.subTest(before=before), self.assertRaisesRegex(ValueError, "sample"):
                _match(before, after, "sample")
