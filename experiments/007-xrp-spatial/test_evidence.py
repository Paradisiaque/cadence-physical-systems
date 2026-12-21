"""Check the published simulation, memory comparison and offline evaluation."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from cadence_xrp.spatial import SpatialBrain
from spatial_experiment import check_tree, summarize
from spatial_nursery import simulate
from spatial_view import render

ROOT = Path(__file__).resolve().parent


class Evidence(TestCase):
    def test_published_controller_and_map(self):
        check_tree(ROOT)
        host = ROOT.parents[1]/"systems/xrp-host/cadence_xrp/spatial.py"
        self.assertEqual(host.read_bytes(),(ROOT/"cadence_xrp/spatial.py").read_bytes())
        trace = json.loads((ROOT/"trajectory.json").read_text())
        self.assertEqual(render(trace),(ROOT/"replay.html").read_text())
        self.assertEqual(trace["seed"],8100)
        self.assertEqual(trace["frames"][114]["action"],"right")
        self.assertLess(trace["frames"][114]["cm"],40)

    def test_same_layout_seeds(self):
        data = json.loads((ROOT/"report.json").read_text())
        for name,rows in data["rooms"].items():
            self.assertEqual(summarize(rows),data["summary"][name])
            seeds = range(8200,8208) if name=="one_pulse" else range(8100,8116)
            self.assertEqual([r["seed"] for r in rows],list(seeds))
        self.assertEqual(data["recall"],{"memorized":96,"cleared":48,"tests":96})
        self.assertEqual(data["stop_cases"],{"stop":94,"right":2})

    def test_teacher_absent_during_evaluation(self):
        with patch("spatial_nursery.teacher",side_effect=AssertionError("unexpected label")):
            stats,_ = simulate(SpatialBrain(),8111,horizon=3)
        self.assertGreater(stats["decisions"],0)

    def test_shadow_replay_does_not_claim_a_live_outcome(self):
        shadow = json.loads((ROOT/"shadow.json").read_text())
        self.assertTrue(shadow["offline"])
        self.assertEqual((shadow["observations"],len(shadow["comparisons"])),(142,18))
        self.assertEqual(shadow["choice_differences"],0)
