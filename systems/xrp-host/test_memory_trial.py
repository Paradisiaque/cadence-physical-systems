"""Exercise the attended five-movement study against disposable files and USBRig."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock

import full_learning
import memory_learning
from pilot import DATA, Pilot
import supervised
from test_full_rig import USBRig


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def window(steps):
    return [{key: step[key] for key in ("session", "delta_encoder_counts", "trim")}
            for step in steps[-5:]]


class MemoryTrialTests(TestCase):
    @classmethod
    def setUpClass(cls):
        if not all((DATA / "stand" / path).is_file()
                   for path in ("trial-011.json", "memory-review.json")):
            raise SkipTest("Requires the local reviewed XRP baseline through trial 011.")
        # Never use the live files as a writable fixture. Later runs must not
        # change the five measurements available at the start of this test.
        root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.seeded = copytree(DATA, root / "data", ignore=ignore_patterns(
            "memory-learning", "action-view.json", "motion.lock", "launcher-status.txt"))
        stand = cls.seeded / "stand"
        for path in stand.glob("trial-[0-9]*.json"):
            if int(path.stem.split("-")[1]) >= 12:
                path.unlink()
        for path, count in ((cls.seeded / "steps.jsonl", 12), (stand / "approvals.jsonl", 13)):
            path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:count]))
        cls.seed = memory_learning.seed(Pilot(stand))

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.data = copytree(self.seeded, root / "data")
        self.stand = self.data / "stand"
        self.log = self.data / "steps.jsonl"
        self.approvals = self.stand / "approvals.jsonl"
        self.prior = rows(self.log)
        self.memory = self.stand / "memory-learning"
        self.first = self.memory / "run-000001"
        self.second = self.memory / "run-000002"
        self.pilot = Pilot(self.stand)
        self.rig = self.enterContext(USBRig(left=.956, right=.963, cm=43.))
        self.rig.increments = [44, 38]
        self.enterContext(mock.patch.object(supervised, "DATA", self.data))
        self.usb = self.enterContext(mock.patch.object(supervised, "XRP", side_effect=self.rig.open))
        self.enterContext(mock.patch.object(supervised, "controller_identity", return_value="mock"))
        self.enterContext(mock.patch.object(supervised.time, "sleep"))
        self.enterContext(mock.patch("sys.stdin.isatty", return_value=True))
        self.enterContext(mock.patch("sys.argv", ["supervised.py", "--stand", "--memory-learning"]))
        self.enterContext(mock.patch("builtins.input", side_effect=self.answer))
        self.enterContext(redirect_stdout(StringIO()))

    def answer(self, prompt):
        if "WHEELS CLEAR" in prompt:
            self.assertFalse(self.rig.powered)
            return "WHEELS CLEAR"
        if "Press RETURN" in prompt:
            self.assertNotIn("_pai_xrp", self.rig.globals)
            self.rig.powered = True
            return ""
        if "FORWARD" in prompt:
            self.assertTrue(self.rig.powered)
            return "FORWARD"
        self.fail(f"Unexpected prompt {prompt!r}")

    def assert_motion(self, *, attempted, moved):
        self.assertNotIn("_pai_xrp", self.rig.globals)
        self.assertEqual(self.usb.call_count, 2)
        self.assertEqual(sum("['arm_once']" in cmd for cmd in self.rig.commands), 1)
        self.assertEqual(sum("['run_once']" in cmd for cmd in self.rig.commands), int(attempted))
        expected = [mock.call(0)]
        if moved:
            expected.extend([mock.call(.28), mock.call(0)])
        for port in (3, 2):
            self.assertEqual(self.rig.by_port[port].set_effort.call_args_list, expected)
        self.rig.servo.set_angle.assert_not_called()

    def assert_no_update(self):
        self.assertEqual(list(self.memory.glob("run-*")), [self.first])
        self.assertEqual(digest(self.first / "candidate.npz"), self.seed["sha256"])

    def test_review_seeds_only_the_five_most_recent_commands(self):
        self.assertEqual(self.seed["memory"], window(self.prior))
        self.assertEqual(self.seed["next"], [28, 28])
        self.assertEqual(json.loads((self.first / "update.json").read_text()), self.seed)
        self.assertEqual(memory_learning.MemoryStudy(self.pilot).effort, [28, 28])
        # Explicit memory review does not silently resume the old study.
        with self.assertRaisesRegex(ValueError, "intervening"):
            full_learning.FullWheelStudy(self.pilot)
        self.assert_no_update()
        self.usb.assert_not_called()

    def test_one_simulated_pulse_shifts_window_once_after_closing_usb(self):
        finish = memory_learning.MemoryStudy.finish

        def closed(study, entry):
            self.assertNotIn("_pai_xrp", self.rig.globals)
            self.assertEqual(rows(self.log), self.prior + [entry])
            return finish(study, entry)

        with mock.patch.object(memory_learning.MemoryStudy, "finish", closed):
            supervised.main()
        self.assert_motion(attempted=True, moved=True)
        steps = rows(self.log)
        self.assertEqual(steps[:-1], self.prior)
        step = steps[-1]
        self.assertEqual(step["delta_encoder_counts"], self.rig.increments)
        self.assertEqual(step["outcome"], "Command finished")
        self.assertLessEqual(step["time"], step["returned_at"])
        approval = rows(self.approvals)[-1]
        for row in (approval, step):
            self.assertIs(row["memory_mode"], True)
            self.assertEqual(row["session"], step["session"])
            self.assertEqual(row["full_run"], "run-000001")
            self.assertEqual(row["effort_pct"], [28, 28])
            self.assertEqual(row["trim"], 0)
            self.assertEqual(row["wheel_ports"], {"left": 3, "right": 2})
            self.assertEqual((row["duration_ms"], row["coast_ms"]), (100, 160))
        report = json.loads((self.second / "update.json").read_text())
        self.assertEqual(report["step"], step)
        self.assertEqual(report["memory"], window(steps))
        self.assertEqual(report["next"], [28, 28])  # One new left lead is insufficient.
        self.assertEqual(report["parent_sha256"], digest(self.first / "candidate.npz"))
        self.assertEqual(report["sha256"], digest(self.second / "candidate.npz"))
        self.assertGreater(report["changed"], 0)
        self.assertEqual(memory_learning.replay(self.pilot), [self.seed, report])
        for check in ("stop", "forward"):
            self.assertEqual(report["checks"][check], {"passed": 20, "total": 20})
        plan = json.loads((self.stand / "fixed-28-plan.json").read_text())
        for path, expected in plan["model_files"].items():
            self.assertEqual(digest(self.data / path), expected)
        # No second session before the operator observation and power-off review.
        self.assertFalse((self.stand / "trial-012.json").exists())
        with self.assertRaises((ValueError, FileNotFoundError)):
            memory_learning.MemoryStudy(self.pilot)

    def test_unreviewed_intervening_command_prevents_usb_access(self):
        with self.log.open("a") as log:
            print(json.dumps(dict(self.prior[-1], outcome="Unconfirmed")), file=log)
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_baseline_observation_must_still_be_verified(self):
        path = self.stand / "trial-010.json"
        trial = json.loads(path.read_text())
        trial["operator_observation"] = "No movement"
        path.write_text(json.dumps(trial))
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_changed_baseline_approval_prevents_usb_access(self):
        approvals = rows(self.approvals)
        approvals[-2]["effort_pct"] = [28, 27]
        self.approvals.write_text("".join(json.dumps(a) + "\n" for a in approvals))
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_extra_approval_without_command_prevents_usb_access(self):
        extra = dict(rows(self.approvals)[-1], session="unreviewed")
        with self.approvals.open("a") as approvals:
            print(json.dumps(extra), file=approvals)
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_memory_mode_is_restricted_to_stand(self):
        with mock.patch("sys.argv", ["supervised.py", "--memory-learning"]):
            with self.assertRaisesRegex(RuntimeError, "stand"):
                supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_reordered_window_prevents_usb_access(self):
        path = self.first / "update.json"
        report = json.loads(path.read_text())
        report["memory"].reverse()
        path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assert_no_update()

    def test_changed_checkpoint_prevents_usb_access(self):
        with (self.first / "candidate.npz").open("ab") as file:
            file.write(b"modified fixture")
        with self.assertRaises(ValueError):
            supervised.main()
        self.usb.assert_not_called()
        self.assertFalse(self.second.exists())

    def test_missed_user_press_never_dispatches_or_learns(self):
        self.rig.auto_user = False
        with self.assertRaisesRegex(RuntimeError, "No fresh USER"):
            supervised.main()
        self.assert_motion(attempted=False, moved=False)
        self.assertEqual(rows(self.log), self.prior)
        self.assert_no_update()

    def test_changed_armed_trim_never_dispatches_or_learns(self):
        verify = memory_learning.MemoryStudy.verify_armed

        def changed(study, row):
            return dict(verify(study, row), trim=1)

        with mock.patch.object(memory_learning.MemoryStudy, "verify_armed", changed):
            with self.assertRaisesRegex(RuntimeError, "trim"):
                supervised.main()
        self.assert_motion(attempted=False, moved=False)
        self.assertEqual(rows(self.log), self.prior)
        self.assert_no_update()

    def test_disconnect_after_pulse_never_retries_or_learns(self):
        def disconnect(code, reply):
            if "['run_once']" in code:
                raise ConnectionError("Lost simulated reply")
            return reply

        self.rig.reply = disconnect
        with self.assertRaisesRegex(ConnectionError, "Lost simulated reply"):
            supervised.main()
        self.assert_motion(attempted=True, moved=True)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")
        self.assert_no_update()

    def test_stale_decision_never_moves_or_learns(self):
        def delay(code, reply):
            if "['arm_once']" in code:
                self.rig.time.sleep_ms(400)
            return reply

        self.rig.reply = delay
        with self.assertRaisesRegex(RuntimeError, "Stale decision"):
            supervised.main()
        self.assert_motion(attempted=True, moved=False)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")
        self.assert_no_update()

    def test_changed_approval_after_dispatch_blocks_learning(self):
        def alter_copy(code, reply):
            if "['run_once']" in code:
                lines = self.approvals.read_text().splitlines(keepends=True)
                updated = dict(json.loads(lines[-1]), session="different")
                self.approvals.write_text("".join(lines[:-1]) + json.dumps(updated) + "\n")
            return reply

        self.rig.reply = alter_copy
        with self.assertRaises(ValueError):
            supervised.main()
        self.assert_motion(attempted=True, moved=True)
        self.assert_no_update()

    def test_silent_left_encoder_blocks_update_and_next_session(self):
        self.rig.increments = [0, 41]
        with self.assertRaises(ValueError):
            supervised.main()
        self.assert_motion(attempted=True, moved=True)
        self.assertEqual(rows(self.log)[-1]["delta_encoder_counts"], [0, 41])
        self.assert_no_update()
        with self.assertRaises(ValueError):
            memory_learning.MemoryStudy(self.pilot)
