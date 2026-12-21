"""CPU-only regression and planner counterexamples for the virtual room."""
import json
import math
from unittest import TestCase, mock

import navigate as nav
from verify_transfer import _match, _state


class NavigationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.yaw = nav.fit_verified()
        cls.before = _state(cls.model, cls.yaw)
        cls.run_data = nav.simulate(cls.model)

    def test_transferred_policy_and_reference_trajectory(self):
        data = json.loads((nav.HERE / "trajectory.json").read_text(encoding="utf-8"))
        _match(data, nav._rounded(self.run_data), "trajectory")
        self.assertEqual(self.before, _state(self.model, self.yaw))
        rows = self.run_data["trace"]
        self.assertEqual(len(rows), 420)
        self.assertEqual(rows[-1]["reason"], "step_limit")
        self.assertEqual(rows[-1]["action"], "stop")
        self.assertEqual(rows[-1]["counts"], [0, 0])
        for row in rows:
            self.assertTrue(row["qualified"])
            self.assertEqual(row["slots"], nav.SLOTS[row["choice"]])
            self.assertLessEqual(row["residual"], .0003)
            if row["reason"] == "accepted":
                self.assertEqual(row["choice"], row["action"])
        self.assertGreater(self.run_data["summary"]["scans"], 3)
        self.assertGreater(self.run_data["summary"]["distance_cm"], 800)

    def test_sonar_hit_and_obstacle_clearance(self):
        self.assertEqual(nav._ray(170, 55, 0), (65., [170., 120.]))
        rows = self.run_data["trace"]
        for row in rows:
            origin = (row["x"], row["y"])
            self.assertAlmostEqual(nav._clearance(*row["hit"]), -nav.RADIUS)
            self.assertLessEqual(abs(math.dist(origin, row["hit"]) - row["cm"]), .15)
            self.assertGreater(row["clearance_cm"], 0)
        # Check the four sides of the central table without prescribing a route.
        for target in ((170, 58), (95, 147), (170, 234), (285, 155)):
            self.assertLess(min(math.dist((r["x"], r["y"]), target) for r in rows), 25)
        self.assertFalse(self.run_data["summary"]["collision"])

    def test_synthetic_sonar_alone_can_change_the_selected_direction(self):
        for gap in (90, 270):
            planner = nav.Planner()
            for bearing in range(0, 360, 15):
                cm = 190 if abs(gap-bearing) <= 15 else 60
                planner.cue(0, 0, bearing, cm)
            self.assertEqual(planner.goals, [gap])
        # Ground-truth clearance is for scoring only. Overriding it cannot steer.
        with mock.patch.object(nav, "_clearance", return_value=-1):
            trial = nav.simulate(self.model, max_steps=48)
        self.assertTrue(trial["summary"]["collision"])
        self.assertEqual([r["action"] for r in trial["trace"][:-1]],
                         [r["action"] for r in self.run_data["trace"][:47]])

    def test_independent_stops_and_budget(self):
        vote = dict(choice="forward", qualified=True, slots=[1, 1, 0])
        self.assertEqual(nav._gate(35, vote, False), ("stop", "clearance"))
        self.assertEqual(nav._gate(float("nan"), vote, False)[0], "stop")
        self.assertEqual(nav._gate(50, dict(vote, qualified=False), False)[0], "stop")
        self.assertEqual(nav._gate(50, dict(vote, slots=[1, 1, 1]), False)[0], "stop")
        for limit in (True, 0, 1.5, 421):
            with self.assertRaises(ValueError):
                nav.simulate(self.model, max_steps=limit)
