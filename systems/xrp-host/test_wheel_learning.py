"""Offline wheel-feedback tests. Synthetic readings and disposable profiles only."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import time_ns
from unittest import TestCase, mock

import preflight
import replay_wheels
import supervised
from pilot import Pilot, evaluate
from wheel_learning import WheelLearning, score


PORTS = {"left": 3, "right": 2}
REJECTED = (ValueError, RuntimeError)
N_CHECKS = 20


def sensor(cm, powered=False):
    return dict(left=.92, right=.94, cm=cm, powered=powered, button=False)


def seed_profile(folder):
    pilot = Pilot(folder)
    start = datetime.now(timezone.utc) - timedelta(seconds=30)

    def reading(frame, cm):
        return dict(sensor(cm), frame=frame, time=(start + timedelta(seconds=frame*.2)).isoformat())

    pilot.teach(reading(1, 16.5), "stop")
    pilot.teach(reading(2, 43.), "forward")
    for label, first, distance in (("stop", 10, 17.), ("forward", 40, 43.2)):
        rows = []
        for i in range(N_CHECKS):
            row = reading(first + i, distance + .02 * (i % 3))
            row.update(evaluate(pilot.brain, row))
            rows.append(row)
        preflight.save(pilot, rows, label)


class ScoreTests(TestCase):
    def test_reward_is_symmetric_and_includes_limits(self):
        for counts, expected in (([5, 5], 1.), ([120, 120], 1.), ([120, 5], 5/120),
                                 ([36, 47], 36/47), ([47, 36], 36/47)):
            with self.subTest(counts=counts):
                self.assertAlmostEqual(score(counts), expected)

    def test_rejects_unusable_measurements(self):
        bad = [None, [], [30], [30, 30, 30], (30, 30), "35", {"left": 21, "right": 24}]
        for v in (None, True, "31", 42., float("nan"), float("inf"), -5, 0, 4, 121):
            bad.extend(([v, 36], [36, v]))
        for counts in bad:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                score(counts)


class WheelLearningTests(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.seed = Path(tmp.name) / "stand"
        seed_profile(cls.seed)

    def fresh(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = copytree(self.seed, Path(tmp.name) / "stand")
        return Pilot(folder), str(time_ns())

    def start(self, pilot, session):
        study = WheelLearning(pilot)
        study.begin(session, sensor(43., True), "forward", PORTS.copy())
        row = sensor(43.1, True)
        decision = evaluate(pilot.brain, row)
        self.assertTrue(decision["qualified"])
        self.assertEqual(decision["choice"], "forward")
        entry = dict(session=session, time=datetime.now(timezone.utc).isoformat(),
                     stand=True, approved="forward", row=row, decision=decision,
                     wheel_ports=PORTS.copy(), servo_port=0, degrees=0,
                     outcome="Command finished", before=sensor(43.12, True),
                     after=sensor(43.14, True), delta_encoder_counts=[36, 47])
        return study, entry

    def test_update_rechecks_both_poses_and_leaves_drive_model_untouched(self):
        pilot, session = self.fresh()
        baseline = preflight.identity(pilot)
        files = [p for p in pilot.folder.rglob("*") if p.is_file()]
        original = {p: p.read_bytes() for p in files}
        study, entry = self.start(pilot, session)
        result = study.finish(entry)
        self.assertAlmostEqual(result["reward"], 36/47)
        changes = result["changes"]["efficacy"]["changed"]
        self.assertIs(type(changes), int)
        self.assertGreater(changes, 0)
        for action in ("stop", "forward"):
            check = result["checks"][action]
            self.assertEqual(check["total"], N_CHECKS)
            self.assertEqual(check["passed"], N_CHECKS)
        self.assertEqual(original, {p: p.read_bytes() for p in files})
        self.assertEqual(baseline, preflight.identity(Pilot(pilot.folder)))
        self.assertTrue(all(preflight.verified(pilot, strict=True).values()))
        with self.assertRaises(REJECTED):
            study.finish(entry)
        with self.assertRaises(REJECTED):
            reopened, copy = self.start(Pilot(pilot.folder), session)
            reopened.finish(copy)

    def test_begin_refuses_wrong_action_port_or_pose(self):
        for action, ports, preview in (
            ("left", PORTS, sensor(43., True)),
            ("forward", {"left": 1, "right": 2}, sensor(43., True)),
            ("forward", PORTS, sensor(17., True)),
            ("forward", PORTS, sensor(43., False)),
            ("forward", PORTS, dict(sensor(43., True), button=True)),
        ):
            pilot, session = self.fresh()
            with self.subTest(action=action, ports=ports, preview=preview), self.assertRaises(REJECTED):
                WheelLearning(pilot).begin(session, preview, action, ports.copy())

    def test_wrong_checkpoint_cannot_authorize_feedback(self):
        pilot, session = self.fresh()
        path = preflight.path(pilot, "stop")
        data = json.loads(path.read_text())
        path.write_text(json.dumps(dict(data, checkpoint="old")))
        with self.assertRaises(REJECTED):
            study, entry = self.start(pilot, session)
            study.finish(entry)

    def test_finish_rejects_missing_or_contradictory_evidence(self):
        for key, value in (
            ("session", "unrelated"),
            ("time", "2000-01-01T00:00:00+00:00"),
            ("stand", False),
            ("outcome", "Unconfirmed"),
            ("approved", "signal"),
            ("wheel_ports", {"left": 2, "right": 3}),
            ("delta_encoder_counts", [0, 35]),
            ("row", {"powered": False}),
            ("before", {"button": True}),
            ("after", {"cm": None}),
            ("decision", {"qualified": False}),
            ("decision", {"choice": "stop"}),
        ):
            with self.subTest(key=key, value=value):
                pilot, session = self.fresh()
                study, entry = self.start(pilot, session)
                if key in ("row", "before", "after", "decision"):
                    entry[key].update(value)
                else:
                    entry[key] = value
                with self.assertRaises(REJECTED):
                    study.finish(entry)

    def test_study_continues_from_copy_without_repaying_same_action(self):
        pilot, session = self.fresh()
        first, step = self.start(pilot, session)
        report = first.finish(step)
        self.assertGreater(report["value_after"], report["value_before"])
        next_study = WheelLearning(pilot)
        self.assertEqual(report["candidate_sha256"], next_study.parent)
        self.assertFalse(next_study.brain.pending_feedback)

    def test_disagreeing_sample_cancels_before_approval(self):
        pilot, session = self.fresh()
        study = WheelLearning(pilot)
        board = mock.Mock()
        board.sample.return_value = sensor(43., True)
        with mock.patch.object(supervised, "DATA", pilot.folder.parent), \
             mock.patch.object(study.brain, "act", return_value=[0]) as act, \
             mock.patch("builtins.print"), mock.patch("builtins.input") as prompt:
            with self.assertRaisesRegex(RuntimeError, "settle on Forward"):
                supervised.run(pilot, board, first_wheel=True, learning=study)
        act.assert_called_once()
        prompt.assert_not_called()
        board.execute.assert_not_called()
        self.assertFalse(study.destination.exists())

    def test_launcher_credits_one_confirmed_reply_only_after_closing_usb(self):
        pilot, _ = self.fresh()
        off, on = mock.MagicMock(), mock.MagicMock()
        off.__enter__.return_value = off
        on.__enter__.return_value = on
        off.sample.return_value = sensor(43.)
        on.sample.return_value = sensor(43., True)
        off.execute.return_value = "wheels at zero"
        frame = [.92, .94, 43., True, False]
        on.execute.side_effect = ["", json.dumps(frame), json.dumps([frame,frame,[33,44]])]
        study = WheelLearning(pilot)
        original = study.finish
        def observe(step):
            on.__exit__.assert_called_once()
            self.assertEqual(json.loads((pilot.folder.parent/"steps.jsonl").read_text()), step)
            return original(step)
        with mock.patch.object(supervised, "DATA", pilot.folder.parent), \
             mock.patch.object(supervised, "XRP", side_effect=[off,on]), \
             mock.patch.object(supervised, "controller_identity", return_value="fake"), \
             mock.patch("supervised.time.sleep"), mock.patch("sys.stdout"), \
             mock.patch("supervised.sys.argv", ["supervised.py","--stand","--learn"]), \
             mock.patch("supervised.sys.stdin.isatty", return_value=True), \
             mock.patch("builtins.input", side_effect=["WHEELS CLEAR","","FORWARD"]), \
             mock.patch("wheel_learning.WheelLearning", return_value=study), \
             mock.patch.object(study, "finish", side_effect=observe) as finish:
            supervised.main()
        finish.assert_called_once()
        self.assertEqual(on.execute.call_count, 3)
        result = json.loads((study.destination/"feedback.json").read_text())
        approval = json.loads((pilot.folder/"approvals.jsonl").read_text())
        self.assertEqual(result["session"], approval["session"])
        self.assertEqual(result["preview"], approval["preview"])
        self.assertEqual(result["reward"], .75)
        self.assertLessEqual(result["sampled_at"], result["step"]["time"])
        self.assertLessEqual(result["step"]["returned_at"], result["learned_at"])
        self.assertEqual(replay_wheels.replay(pilot), result)
        # A mismatched log cannot serve as evidence even if its counts look plausible.
        altered = dict(result["step"], delta_encoder_counts=[39, 39])
        (pilot.folder.parent/"steps.jsonl").write_text(json.dumps(altered)+"\n")
        with self.assertRaisesRegex(ValueError, "command log"):
            replay_wheels.replay(pilot)
