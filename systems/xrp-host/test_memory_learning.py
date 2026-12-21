"""The policy examples in this file are synthetic and cannot authorize movement."""
from unittest import TestCase, skipUnless
from memory_learning import summary, memory_cue, window, DATA
from cadence_xrp import XRPBrain
from cadence_xrp.wheel_effort import teach_effort
from balance import effort


def examples(gaps, trims=None):
    if trims is None:
        trims = [0]*len(gaps)
    return [dict(session=str(i), trim=t, delta_encoder_counts=[40+g,40])
            for i,(g,t) in enumerate(zip(gaps,trims))]


class MemoryRules(TestCase):
    def test_tolerance_and_outliers(self):
        for gaps in ([2,-2,2,2,2], [2,-2,0,0,40], [3,-3,3,-3,0]):
            info = summary(examples(gaps))
            self.assertEqual(info["target"],0)
            self.assertFalse(info["limited"])

    def test_persistent_lead_changes_only_one_point(self):
        for sign, proposal in ((1,[27,28]),(-1,[28,27])):
            rows = examples([sign*5,0,sign*3,-sign*2,sign*4])
            self.assertEqual(effort(summary(rows)["target"]),proposal)
            for m in rows:
                m["trim"] = sign
            self.assertEqual(summary(rows)["target"],0)

    def test_new_effort_does_not_inherit_votes_or_encoder_mean(self):
        rows = examples([10,10,10,10,1],[0,0,0,0,-1])
        s = summary(rows)
        self.assertEqual((s["target"],s["comparable"],s["left_ahead"]),(-1,1,0))
        self.assertEqual(memory_cue(rows,{})["delta_encoder_counts"],[41,40])
        self.assertEqual(summary(examples([1,2,0,1,2],[0,1,0,0,0]))["cue_counts"],[41,40])

    def test_limit_blocks_outward_correction(self):
        for sign in (-1,1):
            s = summary(examples([sign*4]*5,[-2*sign]*5))
            self.assertTrue(s["limited"])
            self.assertEqual(s["target"],-2*sign)

    def test_oldest_expires(self):
        rows = examples([7,7,7,-2,1,0])
        self.assertEqual(summary(window(rows[:5]))["target"],-1)
        self.assertEqual(summary(window(rows))["target"],0)

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            summary(examples([2]*4))
        for g in (-40,90,0.5):
            with self.assertRaises(ValueError):
                summary(examples([1,1,g,1,1]))
        items = examples([1]*5)
        items[2]["session"] = items[1]["session"]
        with self.assertRaises(ValueError):
            window(items)

    @skipUnless((DATA/"stand/memory-review.json").exists(),"Needs local reviewed model")
    def test_real_graph_learns_both_synthetic_directions(self):
        for sign in (-1,1):
            model = XRPBrain.load(DATA/"stand/full-learning/run-000007/candidate.npz")
            rows = examples([sign*6,0,sign*4,1,sign*3])
            cue = memory_cue(rows,dict(left=.956,right=.963,cm=43.,button=False,powered=True))
            result = teach_effort(model, cue, summary(rows)["target"])
            self.assertEqual(result["after"]["slots"], [1,1,0])
            self.assertEqual(result["after"]["trim"], -sign)
