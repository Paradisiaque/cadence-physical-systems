"""Only synthetic rooms, measurements and wheel responses are used here."""
import json
import math
from unittest import TestCase
from unittest.mock import Mock

from explore_sim import CLEARANCE_CM, _advance, _ray, simulate
from steering import Steering
from survey_map import SurveyMap


def fixed_model(choice="forward", slots=(1, 1, 0), qualified=True):
    model = Mock()
    model.decide.return_value = dict(choice=choice, slots=list(slots), qualified=qualified)
    return model


class ExplorationTests(TestCase):
    def test_room_rays_and_differential_drive_geometry(self):
        for degrees, cm in [(0, 75), (90, 40), (180, 52), (270, 48), (45, 40*math.sqrt(2))]:
            self.assertAlmostEqual(_ray(4, 7, math.radians(degrees)), cm)
        x, y, angle = _advance(0, 0, 0, [585, 585])
        self.assertEqual((x, angle), (0, 0))
        self.assertAlmostEqual(y, 6*math.pi)
        x, y, angle = _advance(0, 0, 0, [0, 585])
        self.assertAlmostEqual(angle, -6*math.pi/15.5)
        self.assertAlmostEqual(x, 7.75 * (math.cos(angle)-1))
        self.assertAlmostEqual(y, -7.75 * math.sin(angle))

    def test_fitted_cadence_closes_loop_and_surveys_three_walls(self):
        model = Steering.fit()
        run = simulate(model)
        self.assertEqual(run, simulate(model))
        json.dumps(run, allow_nan=False)
        trace, packet, metrics = run["trace"], run["map"], run["metrics"]
        self.assertEqual(set(metrics["actions"]), {"left", "right", "forward", "stop"})
        self.assertEqual(metrics["qualified"], len(trace))
        self.assertEqual(trace[-1]["choice"], "stop")
        self.assertEqual({t["target_deg"] for t in trace}, {-40, 40, 0})
        self.assertLess(metrics["pose_error_cm"], .1)
        self.assertEqual(len(packet["points"]), len(trace))
        self.assertEqual(len(packet["path"]), len(trace))
        self.assertTrue(any(abs(x+44) < .4 for x, y in packet["points"]))
        self.assertTrue(any(abs(x-44) < .4 for x, y in packet["points"]))
        self.assertTrue(any(abs(y-82) < .4 for x, y in packet["points"]))
        replay = SurveyMap()
        for i, t in enumerate(trace):
            replay.observe(t["yaw"], t["cm"], t["counts"])
            self.assertAlmostEqual(t["error_deg"], t["target_deg"] + t["yaw"])
            self.assertLessEqual(t["residual"], t["tolerance"])
            self.assertEqual(t["action"], t["choice"])
            self.assertEqual(t["slots"][2], 0)
            if i:
                self.assertEqual([int(n > 0) for n in t["counts"]], trace[i-1]["slots"][:2])
        self.assertEqual(replay.packet()["path"], packet["path"])
        self.assertEqual(replay.packet()["points"], packet["points"])

    def test_unsafe_forward_vote_is_vetoed_by_raw_range(self):
        run = simulate(fixed_model())
        *earlier, final = run["trace"]
        self.assertTrue(all(t["cm"] > CLEARANCE_CM for t in earlier))
        self.assertLessEqual(final["cm"], CLEARANCE_CM)
        self.assertEqual(final["choice"], "forward")
        self.assertEqual((final["action"], final["reason"]), ("stop", "clearance"))

    def test_missed_echo_preserves_odometry_and_skips_inference(self):
        model = fixed_model()
        run = simulate(model, missed_echo_at=3)
        self.assertEqual(model.decide.call_count, 3)
        self.assertEqual(len(run["trace"]), 4)
        self.assertEqual(len(run["map"]["points"]), 3)
        self.assertEqual(len(run["map"]["path"]), 4)
        last = run["trace"][-1]
        self.assertIsNone(last["cm"])
        self.assertIsNone(last["choice"])
        self.assertEqual((last["action"], last["reason"]), ("stop", "missing_or_invalid_echo"))
        first = simulate(fixed_model(), missed_echo_at=0)
        self.assertEqual(first["map"]["path"], [[0., 0.]])
        self.assertEqual(first["map"]["points"], [])
        self.assertIsNone(first["metrics"]["min_cm"])
        json.dumps(first, allow_nan=False)

    def test_unqualified_arm_or_contradictory_slots_never_drive(self):
        for model in [fixed_model(qualified=False), fixed_model("signal", (0, 0, 1)),
                      fixed_model("left"), fixed_model("right", (1, 0, 1))]:
            run = simulate(model)
            self.assertEqual(run["metrics"]["stop_reason"], "invalid_decision")
            self.assertEqual(run["metrics"]["distance_cm"], 0)

    def test_step_limit_and_seeded_noise(self):
        model = fixed_model("left", (0, 1, 0))
        run = simulate(model, seed=7, max_steps=80)
        self.assertEqual(len(run["trace"]), 80)
        self.assertEqual(run["metrics"]["stop_reason"], "step_limit")
        self.assertGreater(run["trace"][-1]["yaw"], 360)
        self.assertTrue(all(-180 <= t["error_deg"] <= 180 for t in run["trace"]))
        self.assertEqual(run, simulate(model, seed=7, max_steps=80))
        self.assertNotEqual(run["trace"][0]["cm"], simulate(model, seed=8)["trace"][0]["cm"])
        for invalid in [0, -1, 1.25, True]:
            with self.assertRaises(ValueError):
                simulate(model, max_steps=invalid)
        with self.assertRaises(ValueError):
            simulate(model, missed_echo_at=-1)
