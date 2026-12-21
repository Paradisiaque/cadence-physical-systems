"""Exercise the preflight checks with synthetic poses and disposable checkpoints only."""
from datetime import datetime, timedelta, timezone
import json
from tempfile import TemporaryDirectory
from unittest import TestCase

from pilot import Pilot, evaluate
import preflight as prep


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
EMPTY = {"stop": False, "forward": False}


def sample(cm, frame):
    return dict(left=.756, right=.784, cm=cm, powered=False, button=False,
                frame=frame, time=(START+timedelta(seconds=frame*.2)).isoformat())


class PreflightTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pilot = Pilot(tmp.name)
        self.pilot.teach(sample(18., 1), "stop")
        self.pilot.teach(sample(45., 2), "forward")
        # Independent samples on the same surface. Shift the target after teaching.
        self.rows = {}
        for action, first, cm in (("stop", 10, 19.), ("forward", 30, 44.)):
            rows = []
            for i in range(prep.NEEDED):
                row = sample(cm + (i % 2) * .02, first + i)
                row.update(evaluate(self.pilot.brain, row))
                self.assertTrue(row["qualified"])
                self.assertEqual(row["choice"], action)
                rows.append(row)
            self.rows[action] = rows

    def test_stale_disconnected_or_invalid_cannot_show_a_streak(self):
        rows = self.rows["forward"]
        current = dict(rows[-1], connected=True, age_ms=25)
        self.assertEqual(prep.summary(self.pilot, rows, current)["streak"]["forward"], 10)
        for change in ({"age_ms":750}, {"age_ms":9999}, {"connected":False},
                       {"cm":None}, {"left":float("nan")}, {"right":1.1}):
            with self.subTest(change=change):
                result = prep.summary(self.pilot, rows, dict(current, **change))
                self.assertEqual(result["streak"], {"forward":0, "stop":0})
                self.assertFalse(result["checked"])
        self.assertTrue(prep.raw_gate(dict(current, cm=7.37, proximity="Far")).startswith("Blocked"))
        self.assertTrue(prep.raw_gate(dict(current, cm=30)).startswith("Blocked"))
        self.assertTrue(prep.raw_gate(dict(current, qualified=False)).startswith("Blocked"))

    def test_power_button_unsettled_and_out_of_pose_rejected(self):
        for action, rows in self.rows.items():
            for change in ({"powered":True}, {"button":True}, {"button":None},
                           {"qualified":False}, {"choice":"left"}, {"cm":None},
                           {"cm":10 if action=="stop" else 35}, {"left":.55},
                           {"right":.95}, {"residual":.01, "tolerance":.001},
                           {"settle_ms":0}, {"settle_ms":float("inf")},
                           {"frame":True}, {"time":"bad timestamp"},
                           {"time":START.replace(tzinfo=None).isoformat()}):
                with self.subTest(action=action, change=change):
                    bad = rows[:-1]+[dict(rows[-1], **change)]
                    self.assertEqual(prep.tail(self.pilot, bad, action), [])
                    with self.assertRaises(ValueError):
                        prep.save(self.pilot, bad, action)
                    self.assertFalse(prep.path(self.pilot, action).exists())

    def test_interruption_breaks_the_consecutive_sequence(self):
        rows = self.rows["forward"]
        previous = datetime.fromisoformat(rows[-2]["time"])
        for change in ({"frame":rows[-2]["frame"]}, {"frame":rows[-1]["frame"]+1},
                       {"time":previous.isoformat()},
                       {"time":(previous+timedelta(seconds=.01)).isoformat()},
                       {"time":(previous+timedelta(seconds=.81)).isoformat()}):
            with self.subTest(change=change):
                interrupted = rows[:-1]+[dict(rows[-1], **change)]
                self.assertEqual(prep.tail(self.pilot, interrupted, "forward"), interrupted[-1:])
                with self.assertRaises(ValueError):
                    prep.validate(self.pilot, interrupted, "forward")
        changed = rows[:4]+[dict(rows[4], powered=True)]+rows[5:]
        self.assertEqual(prep.tail(self.pilot, changed, "forward"), rows[5:])
        with self.assertRaises(ValueError):
            prep.save(self.pilot, rows[1:], "forward")

    def test_teaching_frame_cannot_be_reused(self):
        rows = [dict(row, time=sample(18, i+1)["time"]) for i,row in enumerate(self.rows["stop"])]
        with self.assertRaisesRegex(ValueError, "teaching frame"):
            prep.save(self.pilot, rows, "stop")

    def test_save_both_reload_and_revalidate(self):
        self.assertEqual(prep.verified(self.pilot, strict=True), EMPTY)
        for action in ("forward","stop"):
            report = prep.save(self.pilot, self.rows[action], action)
            self.assertEqual(report["frames"], 10)
            self.assertAlmostEqual(report["median_cm"], 44.01 if action=="forward" else 19.01)
            self.assertEqual(set(report["readings"][0]), set(prep.FIELDS))
            self.assertEqual(json.loads(prep.path(self.pilot, action).read_text()), report)
            self.assertEqual(prep.verified(self.pilot, strict=True),
                             {"forward":True, "stop":action=="stop"})
        restored = Pilot(self.pilot.folder)
        self.assertTrue(prep.profile(restored))
        self.assertTrue(all(prep.verified(restored, strict=True).values()))
        rows = self.rows["forward"]
        self.assertTrue(prep.summary(restored, rows, dict(rows[-1], connected=True, age_ms=5))["checked"])

    def test_strict_replay_rejects_altered_reports(self):
        action = "stop"
        original = prep.save(self.pilot, self.rows[action], action)
        path = prep.path(self.pilot, action)
        for change in ({"residual":.0001}, {"powered":True}, {"button":True},
                       {"frame":-7}, {"choice":"forward"}):
            with self.subTest(change=change):
                altered = [dict(row) for row in original["readings"]]
                altered[3].update(change)
                path.write_text(json.dumps(dict(original, readings=altered)))
                self.assertEqual(prep.verified(self.pilot, strict=True), EMPTY)
        for body in ("{", "{}", json.dumps(dict(original, action="forward")),
                     json.dumps(dict(original, frames=999)), json.dumps(dict(original, checkpoint="stale"))):
            with self.subTest(body=body[:16]):
                path.write_text(body)
                self.assertEqual(prep.verified(self.pilot, strict=True), EMPTY)

    def test_new_lesson_invalidates_both_checks(self):
        for action, rows in self.rows.items():
            prep.save(self.pilot, rows, action)
        old_id = prep.identity(self.pilot)
        self.pilot.teach(sample(46, 71), "forward")
        self.assertNotEqual(old_id, prep.identity(self.pilot))
        self.assertEqual(prep.verified(self.pilot), EMPTY)
        self.assertEqual(prep.verified(Pilot(self.pilot.folder), strict=True), EMPTY)
