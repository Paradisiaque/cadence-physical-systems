"""Offline checks for the synthetic steering experiment."""
from collections import Counter
import json
from unittest import TestCase
from unittest.mock import Mock

from cadence_xrp.network import OUTPUTS
from steering import Steering
from steering_study import study, training_rows


class StudyTests(TestCase):
    def test_training_rows_include_inverse_class_weights(self):
        rows = training_rows()
        self.assertEqual(len(rows), 28)
        counts = Counter(row["label"] for row in rows)
        self.assertEqual(counts, dict(stop=14, left=4, right=4, forward=6))
        self.assertEqual({(r["left"], r["right"]) for r in rows}, {(.55, .6)})
        self.assertEqual(len({(r["cm"], r["error_deg"]) for r in rows}), 28)
        for row in rows:
            self.assertEqual(row["slots"], list(OUTPUTS[row["label"]]))
            self.assertEqual(row["weight"], 7/counts[row["label"]])
        json.dumps(rows, allow_nan=False)

    def test_real_steering_grid_order_confusion_and_baselines(self):
        summary, rows = study(Steering.fit())
        self.assertEqual(len(rows), 650)
        cues = [(r["left"], r["right"], r["cm"], r["error_deg"]) for r in rows]
        self.assertEqual(len(set(cues)), 650)
        self.assertEqual(cues[0], (.47581, .68192, 99.7, -180))
        self.assertEqual(cues[325], (.63577, .68192, 34.8, 180))
        self.assertEqual(cues[-1], (.63577, .52196, 99.7, 5))
        self.assertTrue(all((l, r) != (.55, .60) and not 35 < cm < 40 and not 2 < abs(a) < 5
                            for l, r, cm, a in cues))
        for row in rows:
            self.assertNotIn("settle_ms", row)
            self.assertTrue(row["qualified"])
            self.assertEqual(row["actual"], row["expected"])
            self.assertEqual(row["slots"], list(OUTPUTS[row["actual"]]))
            self.assertGreater(row["steps"], 0)
            self.assertLessEqual(row["residual"], row["tolerance"])
        for key in ("total", "qualified", "correct"):
            self.assertEqual(summary[key], 650)
        self.assertEqual(summary["accuracy"], 1)
        self.assertEqual(summary["balanced_accuracy"], 1)
        for label, count in dict(stop=260, left=150, right=150, forward=90).items():
            matrix_row = summary["confusion"][label]
            self.assertEqual(matrix_row[label], count)
            self.assertEqual(sum(matrix_row.values()), count)
        self.assertEqual(summary["baselines"]["constant"],
                         dict(choice="stop", correct=260, accuracy=.4, balanced_accuracy=.25))
        self.assertEqual(summary["baselines"]["label_rule"]["accuracy"], 1)
        json.dumps((summary, rows), allow_nan=False)

    def test_qualified_errors_and_refusals_are_recorded_without_label_substitution(self):
        model = Mock()
        model.decide.side_effect = lambda row, angle: dict(
            choice="left", qualified=row["cm"] > 35, settle_ms=42
        )
        summary, rows = study(model)
        self.assertEqual(model.decide.call_count, 650)
        self.assertTrue(all(set(call.args[0]) == {"left", "right", "cm"}
                            for call in model.decide.call_args_list))
        self.assertEqual(summary["qualified"], 390)
        self.assertEqual(summary["correct"], 150)
        self.assertEqual(summary["accuracy"], 150/650)
        self.assertEqual(summary["balanced_accuracy"], .25)
        self.assertEqual(summary["confusion"]["right"]["left"], 150)
        self.assertEqual(summary["confusion"]["stop"]["unqualified"], 260)
        self.assertTrue(all(r["actual"] == "left" for r in rows))
        self.assertNotIn("settle_ms", json.dumps(rows))
