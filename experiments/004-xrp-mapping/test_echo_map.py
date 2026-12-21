"""Synthetic geometry and offline checks against the public 003 recording."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

from echo_map import analyze, write_svg


def _row(yaw, cm, counts=(0, 0)):
    return dict(yaw=yaw, cm=cm, counts=list(counts))


def _example():
    rows = [dict(seq=0, reading=_row(100, 50)),
            dict(seq=1, reading=_row(101, 50.2)),
            dict(seq=2, reading=_row(104, 80.2, (0, 20)))]
    pulse = dict(seq=1, reading=rows[1]["reading"], before=_row(101.25, 80),
                 after=_row(103.25, 50, (0, 20)), counts=[0, 20], yaw_delta=2)
    return rows, [pulse]


class EchoMapTests(TestCase):
    def test_gating_changes_only_pose_and_keeps_all_distances(self):
        rows, pulses = _example()
        original = deepcopy((rows, pulses))
        data = analyze(rows, pulses)
        self.assertEqual(original, (rows, pulses))
        self.assertEqual(data["ranges_cm"], [50, 50.2, 80, 50, 80.2])
        self.assertEqual(data["yaw_change_outside_pulses_deg"], 2)
        self.assertEqual(data["uncorrected"]["final_bearing_deg"], -4)
        self.assertEqual(data["gated"]["final_bearing_deg"], -2)
        for variant in ("uncorrected", "gated"):
            packet = data[variant]["packet"]
            self.assertEqual(len(packet["points"]), 5)
            self.assertEqual(len(packet["path"]), 2)
            for index, (hit, cm) in enumerate(zip(packet["points"], data["ranges_cm"], strict=True)):
                self.assertAlmostEqual(math.dist(hit, packet["path"][int(index >= 3)]), cm)
        self.assertEqual([(b["bearing_deg"], b["near"], b["far"]) for b in data["gated"]["bins"]],
                         [(-2, 1, 1), (0, 2, 1)])
        self.assertAlmostEqual(data["gaps"][0]["width_cm"], 29.8)
        self.assertAlmostEqual(data["split_cm"], 65.1)
        json.dumps(data, allow_nan=False)

    def test_no_motion_no_gap_and_missing_return(self):
        rows = [dict(seq=i, reading=_row(12-i, cm)) for i, cm in enumerate([50., None, 52.])]
        pulse = dict(seq=2, reading=rows[2]["reading"], before=_row(10, 54.5),
                     after=_row(9, 51.), counts=[0, 0], yaw_delta=-1.)
        data = analyze(rows, [pulse])
        self.assertEqual(len(data["clusters"]), 1)
        self.assertIsNone(data["split_cm"])
        self.assertEqual(data["missed"], 1)
        self.assertEqual(data["echoes"], 4)
        self.assertEqual(data["gated"]["final_bearing_deg"], 0)
        self.assertEqual(data["uncorrected"]["final_bearing_deg"], 3)
        self.assertEqual(data["gated"]["packet"]["path"], [[0., 0.]])
        self.assertIsNone(data["gated"]["bins"][0]["near"])
        self.check_svg(data)

    def test_three_bands_largest_gap_and_half_open_angle_bins(self):
        rows = [dict(seq=i, reading=_row(yaw, cm)) for i, (yaw, cm) in
                enumerate([(0, 50), (.5, 55), (-.5, 65)])]
        data = analyze(rows, [])
        self.assertEqual([g["width_cm"] for g in data["gaps"]], [5, 10])
        self.assertEqual(data["split_cm"], 60)
        self.assertEqual((data["near"], data["far"]), (2, 1))
        self.assertEqual([b["count"] for b in data["uncorrected"]["bins"]], [2, 1])
        self.check_svg(data)

    def test_unmatched_pulse_invalid_range_and_inconsistent_motion(self):
        rows, pulses = _example()
        pulse = pulses[0]
        for altered in [[], pulses*2, [dict(pulse, seq=9)], [dict(pulse, yaw_delta=-2)],
                        [dict(pulse, counts=[20, 0])], [dict(pulse, reading=_row(0, 10))]]:
            with self.assertRaises(ValueError):
                analyze(rows, altered)
        for invalid in [None, 65535, math.inf, math.nan, True]:
            with self.assertRaises(ValueError):
                analyze([dict(seq=1, reading=_row(0, invalid))], [])

    def check_svg(self, data):
        with TemporaryDirectory() as folder:
            file = Path(folder)/"map.svg"
            write_svg(data, file)
            root = ElementTree.parse(file).getroot()
            self.assertEqual(len(root.findall(".//{*}circle")), 2*data["echoes"])
            labels = "".join(root.itertext())
            self.assertIn("cannot identify or locate objects", labels)
            self.assertIn("All IMU yaw changes", labels)
            self.assertIn("Yaw during encoder motion", labels)

    def test_public_baseline_matches_original_pose_and_both_range_bands(self):
        root = Path(__file__).resolve().parents[1]/"003-xrp-learning"
        rows = list(map(json.loads, (root/"raw/timeline.jsonl").read_text().splitlines()))
        events = json.loads((root/"raw/feedback.json").read_text())
        summary = json.loads((root/"summary.json").read_text())
        data = analyze(rows, events)
        raw = data["uncorrected"]["packet"]
        for key, value in summary["pose"].items():
            self.assertAlmostEqual(raw[key], value)
        self.assertEqual(data["echoes"], summary["echoes"])
        self.assertAlmostEqual(data["yaw_change_outside_pulses_deg"], summary["yaw_change_outside_pulses_deg"])
        self.assertAlmostEqual(data["gated"]["final_bearing_deg"], -2.6240374)
        self.assertEqual((data["near"], data["far"]), (584, 52))
        self.assertAlmostEqual(data["gaps"][0]["width_cm"], 34.84536)
        self.assertEqual([b["count"] for b in data["gated"]["bins"]], [504, 77, 55])
        self.assertTrue(all(b["near"] and b["far"] for b in data["gated"]["bins"]))
        self.check_svg(data)
