"""Survey geometry and standalone SVG tests using synthetic samples only."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

from survey_map import SurveyMap, write_svg


class SurveyTests(TestCase):
    def setUp(self):
        self.map = SurveyMap()

    def check_xy(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, places=9)

    def test_unbounded_yaw_and_in_place_turns_preserve_origin(self):
        for yaw in (1340, 1250, 1160, 1430):
            self.map.observe(yaw, 20, None if yaw == 1340 else [59, -59])
        p = self.map.packet()
        self.assertEqual(p["bearing"], 270)
        self.assertEqual(p["path"], [[0., 0.]])
        hits = [[0, 20], [20, 0], [0, -20], [-20, 0]]
        for hit, xy in zip(p["points"], hits, strict=True):
            self.check_xy(hit, xy)

    def test_old_echo_and_origin_fixed_after_forward_turn_and_return(self):
        self.map.observe(-72, 35)
        self.map.observe(-72, 16, [585, 585])
        self.map.observe(-162, None, [15, -15])
        self.map.observe(-162, 25, [300, 285])
        p = self.map.packet()
        self.check_xy(p["path"][-1], [3*math.pi, 6*math.pi])
        self.check_xy(p["points"][0], [0, 35])
        self.check_xy(p["points"][1], [0, 16+6*math.pi])
        self.check_xy(p["points"][2], [25+3*math.pi, 6*math.pi])
        self.map.observe(-162, None, [-300, -285])
        self.check_xy(self.map.packet()["path"][-1], [0, 6*math.pi])
        self.assertEqual(len(p["path"]), 3)
        p["points"][0][1] = 999
        self.assertEqual(self.map.packet()["points"][0], [0, 35])

    def test_wheel_mean_is_arc_length_and_yaw_change_has_direction(self):
        self.map.observe(5, None)
        self.map.observe(-85, 10, [780, 390])
        # 6π cm of arc over a clockwise quarter circle gives 12 cm radius.
        p = self.map.packet()
        self.check_xy([p["x"], p["y"]], [12, 12])
        self.check_xy(p["points"][-1], [22, 12])
        self.map.observe(-445, None, [780, 390])
        p = self.map.packet()
        self.check_xy([p["x"], p["y"]], [12, 12])
        self.assertEqual(p["bearing"], 90.)

    def test_bad_echo_never_becomes_a_hit_or_erases_odometry(self):
        self.map.observe(5, 2)
        invalid = [None, False, -3, 1.999, 400.01, 65535, math.nan, math.inf, "13"]
        for value in invalid:
            self.map.observe(5, value, [1, 1])
        self.map.observe(5, 400)
        p = self.map.packet()
        self.assertEqual(len(p["points"]), 2)
        self.assertAlmostEqual(p["y"], len(invalid) * 6*math.pi / 585)
        json.dumps(p, allow_nan=False)

    def test_bad_motion_cannot_mutate_pose_or_points(self):
        with self.assertRaises(ValueError):
            self.map.observe(90, 20, [1, 1])
        self.map.observe(0, 25)
        initial = self.map.packet()
        for yaw in (None, True, math.inf, math.nan, "25", 10**400):
            with self.assertRaises(ValueError):
                self.map.observe(yaw, 30, [5, 10])
        for counts in ([], [1], [1, 2, 3], [0., 0.], [False, 1], [0, 2**32], "11"):
            with self.assertRaises(ValueError):
                self.map.observe(90, 30, counts)
        self.assertEqual(self.map.packet(), initial)

    def test_svg_source_legend_scale_and_equal_axes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "survey.svg"
            self.map.observe(30, 40)
            self.map.observe(-60, 40)
            packet = self.map.packet()
            packet["source"] = "Simulation <offline> & test"
            write_svg(packet, path)
            root = ElementTree.parse(path).getroot()
            text = "".join(root.itertext())
            for label in ("Simulation <offline> & test", "Estimated route", "Sonar returns (2)",
                          "Blank space is unknown", "90.0°", "cm"):
                self.assertIn(label, text)
            first, second, start = root.findall(".//{*}circle[@cx]")[:3]
            self.assertEqual(first.get("cx"), start.get("cx"))
            self.assertEqual(second.get("cy"), start.get("cy"))
            up = float(start.get("cy")) - float(first.get("cy"))
            right = float(second.get("cx")) - float(start.get("cx"))
            self.assertGreater(up, 0.)
            self.assertAlmostEqual(up, right, delta=.02)
            self.assertIn("rotate(90.", root.find(".//{*}g[@transform]").get("transform"))
            write_svg(dict(SurveyMap().packet(), source="Measured XRP"), path)
            self.assertIn("Measured XRP", path.read_text())
            self.assertIn("Sonar returns (0)", path.read_text())
