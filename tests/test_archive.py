"""Regression checks on published data. No hardware or network required."""

import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from inspect_data import EXPERIMENT, load_runs, summarize


class ArchiveTests(unittest.TestCase):
    def test_report(self):
        runs = load_runs()
        self.assertEqual([len(r) for r in runs], [60, 60, 60])
        report = summarize(runs)
        self.assertEqual(report, json.loads((EXPERIMENT / "summary.json").read_text()))
        self.assertEqual(report["qualified_navigation_frames"], 180)
        self.assertEqual(report["same_position_checks_with_seen_range"], 54)
        self.assertEqual(report["recorded_fresh_near"], 60)
        self.assertTrue(all("proximity" not in row for run in runs[:2] for row in run))

    def test_holdout_does_not_define_baseline(self):
        runs = load_runs()
        original = summarize(runs)
        for run, start in zip(runs, [30, 30, 0]):
            for row in run[start:]:
                row["cm"] = "50"
        changed = summarize(runs)
        self.assertEqual(original["threshold_cm"], changed["threshold_cm"])
        self.assertEqual(changed["threshold_same_position_correct"], 30)
        self.assertEqual(changed["threshold_fresh_near"], 0)

    def test_rejects_altered_recordings(self):
        with TemporaryDirectory() as tmp:
            archive = copytree(EXPERIMENT, Path(tmp) / "archive")
            path = next((archive / "raw").glob("*.csv"))
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_runs(archive)
