"""Offline checks of simulated geometry, estimator, learned choices and stop conditions."""
import json
import math
from unittest import TestCase
from unittest.mock import Mock
from xml.etree import ElementTree

import irregular_room as room
from survey_map import SurveyMap


class RoomTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = room.Steering.fit()
        cls.course = room.simulate(cls.model)

    def test_geometry_and_off_axis_bin(self):
        self.assertAlmostEqual(room._echo(0, 0, 0)[0], 56.6)
        self.assertAlmostEqual(room._ray(20, 0, 0)[0], 92.6)
        self.assertAlmostEqual(room._ray(0, 30, 90)[0], 57)
        self.assertLess(room._echo(0, 0, 19)[0], room._ray(0, 0, 19)[0])

    def test_measured_inputs_reconstruct_map_without_truth(self):
        survey = SurveyMap()
        actions = {"left": [0, 1, 0], "right": [1, 0, 0], "forward": [1, 1, 0], "stop": [0, 0, 0]}
        trace = self.course["trace"]
        for i, frame in enumerate(trace):
            survey.observe(-frame["bearing"], frame["cm"], frame["counts"])
            self.assertTrue(frame["qualified"])
            self.assertEqual(frame["slots"], actions[frame["choice"]])
            self.assertEqual(frame["action"], frame["choice"])
            if i:
                for count, bit in zip(frame["counts"], trace[i-1]["slots"][:2]):
                    self.assertIn(count, (73, 74, 75) if bit else (0,))
            self.assertAlmostEqual(room._wall_error(frame["true_hit"]), 0)
        for key, value in survey.packet().items():
            self.assertEqual(value, self.course["map"][key])
        summary = self.course["summary"]
        self.assertEqual(summary["steps"], 122)
        self.assertEqual(summary["stop_reason"], "model_stop")
        self.assertEqual(summary["bearing_bins_of_36"], 36)
        self.assertAlmostEqual(summary["boundary_coverage"], .40411419)
        self.assertAlmostEqual(summary["final_pose_error_cm"],
                               math.dist(trace[-1]["true_xy"], survey.packet()["path"][-1]))
        self.assertGreater(summary["median_hit_to_surface_cm"], 0)
        self.assertGreater(summary["true_travel_cm"], 150)

    def test_seeded_artifacts_match(self):
        self.assertEqual(self.course, room.simulate(self.model))
        recorded = json.loads(room.JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(recorded, room._rounded(self.course))
        svg = room.render(recorded)
        ElementTree.fromstring(svg)
        self.assertIn("SIMULATION ONLY", svg)
        self.assertEqual(svg, room.SVG_PATH.read_text(encoding="utf-8"))

    def test_near_echo_beats_unsafe_vote_and_budget_is_enforced(self):
        vote = dict(choice="forward", slots=[1, 1, 0], qualified=True)
        model = Mock()
        model.decide.return_value = vote
        near = room.simulate(model)
        self.assertEqual(near["summary"]["stop_reason"], "clearance")
        self.assertLessEqual(near["trace"][-1]["cm"], room.STOP_CM)
        self.assertEqual(near["trace"][-1]["action"], "stop")
        self.assertEqual(room.simulate(model, max_steps=1)["summary"]["stop_reason"], "step_limit")
        self.assertEqual(room._gate(40, dict(vote, qualified=False), False)[0], "stop")
        for limit in (0, 151, True, 1.5):
            with self.assertRaises(ValueError):
                room.simulate(model, max_steps=limit)
