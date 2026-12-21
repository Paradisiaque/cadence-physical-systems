"""Consistency checks for the published Bluetooth evidence and the hold analysis."""
from copy import deepcopy
import unittest

import reproduce_study as study


class Evidence(unittest.TestCase):
    def test_dispatch_precedes_measurement(self):
        dispatch = study.read("dispatch")
        returned = study.read("feedback") + study.read("incomplete")
        study.verify_link(dispatch, returned)
        for key in ("decision", "prediction"):
            altered = deepcopy(dispatch)
            altered[0][key] = {}
            with self.assertRaises(ValueError):
                study.verify_link(altered,returned)

    def test_anchor_disagreement_and_scattered_echoes_are_distinct(self):
        rows = [dict(reading=dict(cm=v)) for v in [60]*14+[90]]
        feedback = [dict(seq=1,after=dict(cm=91))]
        holds = [dict(reason="Unstable range",seq=i,elapsed_ms=i*400) for i in (10,14)]
        analysis = study.diagnose(rows,feedback,holds)
        self.assertEqual(analysis["consistent_windows_disagreeing_with_anchor"],1)
        self.assertEqual(analysis["windows_with_spread_above_3cm"],1)
        self.assertEqual(analysis["next_seven_median_cm"],60)
