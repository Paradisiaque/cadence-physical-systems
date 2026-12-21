"""Read-only pose checks and disposable floor journals. No robot interaction."""
import json
from pathlib import Path
from shutil import copytree,ignore_patterns
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from floor_history import initialize, status, baseline
from floor_rehearsal import assess,check_frame
from pilot import DATA


class FrameTests(TestCase):
    def test_motion_stale_and_raised_frames_refused(self):
        sample=dict(stand=False,connected=True,powered=False,button=False,age_ms=1)
        check_frame(sample)
        for k,v in dict(stand=True,powered=True,button=True,connected=False,age_ms=500).items():
            with self.subTest(field=k),self.assertRaises(ValueError):
                check_frame(dict(sample,**{k:v}))


@skipUnless((DATA/'full/offline/floor/brain.npz').exists(),"Needs original floor models")
class HistoryTests(TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))/'copy'
        copytree(DATA,self.root,ignore=ignore_patterns("stand","memory-learning","*.lock"))
        # Discard the copied session only. The original floor checkpoint is still needed.
        if (self.root/'floor').exists():
            (self.root/'floor').rename(self.root/'prior-floor')
        self.floor=self.root/'floor'
        self.info=initialize(self.root)
        self.pilot=baseline(self.root)["pilot"]

    def append(self,name,row):
        with (self.floor/name).open('a') as out:
            print(json.dumps(row),file=out)

    def add(self,n):
        common=dict(session=str(n),duration_ms=100,coast_ms=160,effort_pct=[28,28],
                    wheel_ports=dict(left=3,right=2))
        s=dict(common,stand=False,profile="floor",time=str(n),approved="forward",
               decision=dict(qualified=True,choice="forward"),delta_encoder_counts=[30+n,31+n],
               outcome="Command finished")
        self.append("steps.jsonl",s)
        self.append("approvals.jsonl",dict(common,mode="floor",requested="forward"))
        self.append("movements.jsonl",dict(session=str(n),profile="floor",issued_at=str(n),
                    pilot=self.pilot,confirmed_forward=True,power_off_confirmed=True,
                    delta_encoder_counts=s["delta_encoder_counts"],effort_pct=[28,28]))

    def test_does_not_inherit_the_existing_command_log(self):
        self.assertEqual(self.info["memory"],[])
        self.assertEqual(self.info["attempts"],0)
        self.add(1)
        self.assertEqual(initialize(self.root)["reviewed_movements"],1)

    def test_memory_expires_oldest_only(self):
        for n in range(7):
            self.add(n)
        state=status(self.root)
        self.assertEqual(state["reviewed_movements"],7)
        self.assertEqual([e["session"] for e in state["memory"]],list("23456"))

    def test_reject_stand_and_duplicate(self):
        self.add(1)
        self.add(1)
        with self.assertRaises(ValueError):
            status(self.root)
        self.append("steps.jsonl",dict(stand=True))
        with self.assertRaisesRegex(ValueError,"Non-floor"):
            status(self.root)

    def test_unconfirmed_does_not_count(self):
        self.append("steps.jsonl",dict(stand=False,profile="floor",outcome="Unconfirmed"))
        self.assertEqual(status(self.root)["memory"],[])

    def test_observations_have_no_learning_side_effect(self):
        prior=self.root/'prior-floor'
        if not (prior/'surface-01/calibration.json').exists():
            self.skipTest("Requires a local recorded batch")
        refs=json.loads((prior/'surface-01/calibration.json').read_text())['references']
        for ref in refs.values():
            batch=json.loads((prior/'rehearsals'/ref["file"]).read_text())
            self.assertEqual(assess(self.root,batch)["frames"],20)
            batch["readings"][1]["time"]=batch["readings"][0]["time"]
            with self.assertRaisesRegex(ValueError,"timing"):
                assess(self.root,batch)
        self.assertEqual(status(self.root),self.info)

    def test_reference_frames_cannot_count_as_validation(self):
        prior=self.root/'prior-floor'
        surface=prior/'surface-01'
        if not surface.exists():
            self.skipTest("Requires a local calibration")
        refs=json.loads((surface/'calibration.json').read_text())['references']
        for ref in refs.values():
            batch=json.loads((prior/'rehearsals'/ref['file']).read_text())
            with self.assertRaisesRegex(ValueError,"fresh readings"):
                assess(self.root,batch,surface)

    def test_old_weights_cannot_be_substituted(self):
        (self.floor/'baseline/full.npz').write_bytes(b'other')
        with self.assertRaises(ValueError):
            status(self.root)
