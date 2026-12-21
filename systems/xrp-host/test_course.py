"""Virtual course regressions. The demo uses neither the lab model nor USB."""

from collections import Counter
from math import cos, sin
from pathlib import Path
from unittest import TestCase, mock

import course
from pilot import DATA, Pilot, allowed, evaluate


class CourseTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain, cls.frames, cls.track = course.simulate()

    def test_all_labels_reproduced_by_cadence(self):
        for row in self.frames:
            result = evaluate(self.brain, row)
            self.assertTrue(row["simulated"])
            self.assertFalse(row["powered"])
            self.assertTrue(result["qualified"])
            self.assertEqual(row["choice"], result["choice"])
            self.assertTrue(allowed(row["choice"], row))
            self.assertEqual(row["signal"], row["choice"] == "signal")

    def test_follows_course_and_holds_position_at_goal(self):
        duration = sum(row["dt"] for row in self.frames)
        self.assertTrue(15 <= duration <= 25)
        actions = Counter(row["choice"] for row in self.frames)
        for label in ["forward", "left", "right"]:
            self.assertGreater(actions[label], 5)
        for row in self.frames[-6:]:
            self.assertTrue(row["signal"])
            self.assertEqual((row["wheel_left_cm"], row["wheel_right_cm"]), (0, 0))
            self.assertAlmostEqual(row["cm"], 20, delta=1.0)
            self.assertAlmostEqual(row["x"], course.BARRIER_X, delta=1.0)
            self.assertAlmostEqual(row["heading"], 0.0)
        for row in self.frames:
            near = min(self.track, key=lambda xy: abs(xy[1] - row["y"]))
            self.assertLess(abs(row["x"] - near[0]), course.TAPE_WIDTH / 2)

    def test_wheel_travel_explains_next_pose(self):
        for a, b in zip(self.frames, self.frames[1:]):
            left, right = a["wheel_left_cm"], a["wheel_right_cm"]
            change = b["heading"] - a["heading"]
            self.assertAlmostEqual(change * course.AXLE_WIDTH, left - right)
            if change:
                radius = (left + right) / (2 * change)
                dx = radius * (cos(a["heading"]) - cos(b["heading"]))
                dy = radius * (sin(b["heading"]) - sin(a["heading"]))
            else:
                dx, dy = left * sin(a["heading"]), left * cos(a["heading"])
            self.assertAlmostEqual(b["x"] - a["x"], dx)
            self.assertAlmostEqual(b["y"] - a["y"], dy)

    def test_repeatable_isolated_model(self):
        folders = []

        def isolated_pilot(folder):
            folders.append(Path(folder))
            self.assertNotEqual(DATA.resolve(), Path(folder).resolve())
            return Pilot(folder)

        with mock.patch.object(course, "Pilot", side_effect=isolated_pilot):
            brain, frames, track = course.simulate()
        self.assertIsNot(brain, self.brain)
        self.assertEqual(self.frames, frames)
        self.assertEqual(self.track, track)
        self.assertEqual(len(folders), 1)
        self.assertFalse(folders[0].exists())
