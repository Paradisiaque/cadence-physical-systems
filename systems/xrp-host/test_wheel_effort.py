"""No USB. Probe the full model under opposed simulated feedback."""
from unittest import TestCase, skipUnless
import numpy as np

from balance import target
from cadence_xrp import XRPBrain
from cadence_xrp.wheel_effort import teach_effort, readout, decode_trim
from pilot import DATA

BASE = DATA / "full" / "offline" / "stand" / "brain.npz"


@skipUnless(BASE.exists(), "Need the recorded full stand model")
class EffortTests(TestCase):
    def setUp(self):
        self.model = XRPBrain.load(BASE)
        self.row = dict(left=.95, right=.96, cm=43., previous="forward",
                        delta_encoder_counts=[36,47])
        teach_effort(self.model,self.row,1)
        teach_effort(self.model,dict(self.row,delta_encoder_counts=[34,38]),1)

    def test_count_direction_changes_the_actual_full_drive_pairs(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as d:
            parent = Path(d)/"model.npz"
            self.model.save(parent)
            for counts,desired in (([32,40],2),([37,38],1),([40,32],0)):
                with self.subTest(counts=counts):
                    model = XRPBrain.load(parent)
                    weights = model.brain.brain.weights.copy()
                    cue = dict(self.row,delta_encoder_counts=counts)
                    report = teach_effort(model,cue,target(counts,1))
                    result = readout(model,cue)
                    self.assertEqual(result["slots"],[1,1,0])
                    self.assertEqual(result["trim"], desired)
                    self.assertEqual(result["margins"], report["after"]["margins"])
                    self.assertEqual(len(weights),8176)
                    self.assertGreater(np.count_nonzero(model.brain.brain.weights!=weights),0)
                    self.assertEqual(model.brain.connectome.n,278)

    def test_missing_bad_reversed_or_zero_count_does_not_update(self):
        old = self.model.brain.brain.weights.copy()
        for counts in ([0,39],[120,121],[-20,20],[20,True],[40,31.5],None):
            with self.assertRaises(ValueError):
                teach_effort(self.model,dict(self.row,delta_encoder_counts=counts),0)
        with self.assertRaises(ValueError):
            teach_effort(self.model,dict(self.row,previous="signal"),0)
        np.testing.assert_array_equal(old,self.model.brain.brain.weights)

    def test_no_silent_clamp(self):
        self.assertEqual(decode_trim([1,0,0]),5)
        with self.assertRaises(ValueError):
            decode_trim([np.nan,0,0])
        for trim in (True,3,-3,1.0):
            with self.assertRaises(ValueError):
                teach_effort(self.model,self.row,trim)
