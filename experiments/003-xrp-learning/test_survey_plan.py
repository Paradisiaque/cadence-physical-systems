"""Synthetic map feedback, including an offline pass through the actual steering graph."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "002-xrp-steering"))

from steering import Steering
from survey_map import SurveyMap
from survey_plan import goal


ROW = dict(left=.51, right=.57, cm=45., powered=True, button=False)


def scan(*headings, cm=45.):
    survey = SurveyMap()
    survey.observe(330., cm)
    for heading in headings:
        survey.observe(330. - heading, cm)
    return survey.packet()


class SurveyPlanTests(TestCase):
    def test_identical_pose_selects_opposite_sides_from_different_observations(self):
        left, right = scan(-1.25, 0), scan(1.25, 0)
        self.assertEqual(left["bearing"], right["bearing"])
        frozen = deepcopy(left)
        self.assertGreaterEqual(goal(left, ROW)[0], 5)
        self.assertLessEqual(goal(right, ROW)[0], -5)
        self.assertEqual(left, frozen)

    def test_fewer_distinct_sectors_take_priority_over_duplicated_echoes(self):
        row = dict(ROW, cm=60.)
        a = scan(-1.5, -2.5, 1.5, 1.5, 1.5, 0., cm=60.)
        b = scan(1.5, 2.5, -1.5, -1.5, -1.5, 0., cm=60.)
        self.assertGreaterEqual(goal(a, row)[0], 5)
        self.assertLessEqual(goal(b, row)[0], -5)
        self.assertGreaterEqual(abs(goal(scan(-.4, .4, 0.), ROW)[0]), 5)

    def test_alignment_requires_both_sides_and_forward_range(self):
        for cm in (40., 43., 49.039):
            row = dict(ROW, cm=cm)
            for heading in (-2., -.35, 0., 2.):
                error, reason = goal(scan(-1.5, 1.5, heading, cm=cm), row)
                self.assertAlmostEqual(error, -heading)
                self.assertTrue(reason)
            self.assertGreaterEqual(abs(goal(scan(-1.5, 0., cm=cm), row)[0]), 5.)
        for cm in (49.04, 60., 100.):
            error, _ = goal(scan(-1.5, 1.5, 0., cm=cm), dict(ROW, cm=cm))
            self.assertGreaterEqual(abs(error), 5.)

    def test_cues_scoped_to_fan_and_leave_untrained_interval_unused(self):
        for quarter in range(-48, 49):
            heading = quarter / 4
            for cm in (44., 58.):
                row = dict(ROW, cm=cm)
                for packet in (scan(heading, cm=cm), scan(-2, 2, heading, cm=cm)):
                    error, reason = goal(packet, row)
                    self.assertTrue(reason)
                    self.assertTrue(abs(error) <= 2 or 5 <= abs(error) <= 20)
                    self.assertLessEqual(abs(heading + error), 12)
                    if abs(heading) > 3.4 or (cm == 44 and len(packet["points"]) == 4 and abs(heading) > 2):
                        self.assertLess(heading * error, 0.)
        for heading in (12.01, -12.01, 90, -170):
            self.assertIsNone(goal(scan(heading), ROW)[0])

    def test_floor_range_and_status_refusals(self):
        for key, value in (("cm", None), ("cm", float("nan")), ("cm", 39.99), ("cm", 100.01),
                           ("cm", 65535), ("left", .47580), ("left", .63578), ("right", .52195),
                           ("right", .68193), ("right", float("inf")), ("powered", False),
                           ("button", True), ("stand", True), ("connected", False), ("level", False),
                           ("age_ms", 500), ("yaw", float("nan"))):
            with self.subTest(key=key, value=value):
                packet = scan(cm=value if key == "cm" else 45.)
                self.assertIsNone(goal(packet, dict(ROW, **{key: value}))[0])
        self.assertIsNotNone(goal(scan(), dict(ROW, left=.47581, right=.68192))[0])
        self.assertIsNotNone(goal(scan(), dict(ROW, left=.63577, right=.52196))[0])
        self.assertIsNone(goal(scan(), {})[0])

    def test_missing_or_mismatched_echo_and_pose_refuse(self):
        for packet in (None, {}, SurveyMap().packet(), scan(cm=44.5), dict(scan(), points=None),
                       dict(scan(), points=[[float("nan"), 45]]), dict(scan(), bearing=2),
                       dict(scan(), bearing=False), dict(scan(), x=1), dict(scan(), path=[])):
            error, reason = goal(packet, ROW)
            self.assertIsNone(error)
            self.assertTrue(reason)

    def test_real_network_on_asymmetric_small_turns(self):
        model = Steering.fit()
        for cm in (40., 45., 49.039, 49.04, 56.5, 100.):
            row = dict(ROW, cm=cm)
            yaw = 132.
            survey = SurveyMap()
            survey.observe(yaw, cm)
            choices, bearings = [], []
            for _ in range(12):
                error, _ = goal(survey.packet(), row)
                decision = model.decide(row, error)
                self.assertTrue(decision["qualified"])
                action = decision["choice"]
                choices.append(action)
                if action == "forward":
                    self.assertLessEqual(cm, 49.039)
                    self.assertLessEqual(abs(error), 2.)
                    break
                self.assertIn(action, ("left", "right"))
                survey.observe(yaw, cm)
                yaw += 1.2647 if action == "left" else -1.47438
                survey.observe(yaw, cm, [0, 16] if action == "left" else [17, 0])
                bearings.append(132.-yaw)
                self.assertLessEqual(abs(bearings[-1]), 12.)
            self.assertIn("left", choices[:6])
            self.assertIn("right", choices[:6])
            if cm <= 49.039:
                self.assertIn("forward", choices[:6])
            else:
                self.assertEqual(len(choices), 12)
                self.assertLess(min(bearings), -2.)
                self.assertGreater(max(bearings), 2.)
                self.assertLessEqual(abs(bearings[-1]), 2.)
