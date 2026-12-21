"""Attended full-network trial in disposable storage with simulated USB and drivers."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile, copytree
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock

import full_learning
from pilot import DATA, Pilot
import supervised
from test_full_rig import USBRig


class IntegratedTrialTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Seed exactly through the second confirmed pulse, even after later trials.
        files = (
            "stand/trial-002.json", "stand/trial-003.json", "stand/first-trial.json",
            "stand/brain-2.npz", "stand/lessons.json", "stand/motion-prep/verified-stop.json",
            "stand/motion-prep/verified-forward.json", "full/offline/stand/brain.npz",
        )
        if not all((DATA / rel).is_file() for rel in (*files, "steps.jsonl")):
            raise SkipTest("Private raised-wheel recordings and full stand model required.")
        cls.seeded = Path(cls.enterClassContext(TemporaryDirectory())) / "data"
        for rel in files:
            dest = cls.seeded / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(DATA / rel, dest)
        last = json.loads((cls.seeded / "stand/trial-003.json").read_text())["completed_attempt"]
        with (DATA / "steps.jsonl").open() as src, (cls.seeded / "steps.jsonl").open("w") as dst:
            for line in src:
                dst.write(line.rstrip("\n") + "\n")
                if json.loads(line) == last:
                    break
            else:
                raise SkipTest("Missing archived command for trial 003.")
        full_learning.seed(Pilot(cls.seeded / "stand"))

    def setUp(self):
        self.data = copytree(self.seeded, Path(self.enterContext(TemporaryDirectory())) / "data")
        self.stand = self.data / "stand"
        self.log = self.data / "steps.jsonl"
        self.prior = self.log.read_text()
        self.destination = self.stand / "full-learning/run-000003"
        self.study = full_learning.FullWheelStudy(Pilot(self.stand))
        self.assertEqual(self.study.trim, 1)
        self.assertEqual(self.study.effort, [28, 27])
        self.assertFalse(self.destination.exists())
        self.rig = self.enterContext(USBRig(left=.92, right=.94, cm=43.))
        self.rig.increments = [37, 39]
        self.enterContext(mock.patch.object(supervised, "DATA", self.data))
        self.usb = self.enterContext(mock.patch.object(supervised, "XRP", side_effect=self.rig.open))
        self.enterContext(mock.patch.object(supervised, "controller_identity", return_value="test"))
        self.enterContext(mock.patch.object(supervised.time, "sleep"))
        self.enterContext(mock.patch("sys.stdin.isatty", return_value=True))
        self.enterContext(mock.patch("sys.argv", ["supervised.py", "--stand", "--full-learning"]))
        self.enterContext(mock.patch("builtins.input", side_effect=self.answer))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(mock.patch.object(full_learning, "FullWheelStudy", return_value=self.study))
        self.begin = self.enterContext(mock.patch.object(self.study, "begin", wraps=self.study.begin))
        self.verify = self.enterContext(mock.patch.object(self.study, "verify_armed",
                                                         wraps=self.study.verify_armed))
        finish = self.study.finish

        def after_close(entry):
            self.assertNotIn("_pai_xrp", self.rig.globals)
            self.assertEqual(self.entries(), [json.loads(json.dumps(entry, allow_nan=False))])
            return finish(entry)

        self.finish = self.enterContext(mock.patch.object(self.study, "finish", side_effect=after_close))

    def answer(self, prompt):
        if "WHEELS CLEAR" in prompt:
            self.assertFalse(self.rig.powered)
            return "WHEELS CLEAR"
        if "Press RETURN" in prompt:
            self.assertNotIn("_pai_xrp", self.rig.globals)
            self.rig.powered = True
            return ""
        if "FORWARD" in prompt:
            self.begin.assert_called_once()
            self.verify.assert_not_called()
            return "FORWARD"
        self.fail(f"Unexpected prompt {prompt!r}")

    def entries(self):
        text = self.log.read_text()
        self.assertTrue(text.startswith(self.prior))
        return [json.loads(line) for line in text[len(self.prior):].splitlines()]

    def assert_dispatch(self, *, attempts, moved):
        self.assertNotIn("_pai_xrp", self.rig.globals)
        self.assertEqual(self.usb.call_count, 2)
        self.assertEqual(sum("['run_once']" in cmd for cmd in self.rig.commands), attempts)
        self.assertEqual(sum("['arm_once']" in cmd for cmd in self.rig.commands), 1)
        for port, effort in ((3, .28), (2, .27)):
            calls = self.rig.by_port[port].set_effort.call_args_list
            # Off-session zero, then at most one approved drive and cleanup.
            expected = [mock.call(0)]
            if moved:
                expected.extend([mock.call(effort), mock.call(0)])
            self.assertEqual(calls, expected)
        self.rig.servo.set_angle.assert_not_called()

    def assert_no_update(self):
        self.finish.assert_not_called()
        self.assertFalse(self.destination.exists())
        self.assertEqual(sorted(p.name for p in self.destination.parent.glob("run-*")),
                         ["run-000001", "run-000002"])

    def test_plain_stand_records_fixed_effort_without_applying_pending_trim(self):
        # The seeded full model would request 28/27. Plain stand ignores it.
        with mock.patch("sys.argv", ["supervised.py", "--stand"]), \
             mock.patch("builtins.input", side_effect=lambda prompt:
                        "FORWARD" if "FORWARD" in prompt else self.answer(prompt)):
            supervised.main()
        self.begin.assert_not_called()
        self.verify.assert_not_called()
        self.assert_no_update()
        self.assertEqual(sum("['run_once']" in cmd for cmd in self.rig.commands), 1)
        for port in (3, 2):
            self.assertEqual(self.rig.by_port[port].set_effort.call_args_list,
                             [mock.call(0), mock.call(.28), mock.call(0)])
        self.rig.servo.set_angle.assert_not_called()
        entry, = self.entries()
        self.assertEqual(entry["delta_encoder_counts"], [37, 39])
        self.assertLessEqual(entry["time"], entry["returned_at"])
        approval = json.loads((self.stand / "approvals.jsonl").read_text())
        for record in (approval, entry):
            self.assertTrue(record["fixed_baseline"])
            self.assertEqual(record["session"], entry["session"])
            self.assertEqual(record["trim"], 0)
            self.assertEqual(record["effort_pct"], [28, 28])
            self.assertEqual(record["duration_ms"], 100)
            self.assertEqual(record["coast_ms"], 160)
            self.assertNotIn("full_run", record)

    def test_first_adjustment_and_one_update_after_usb_closes(self):
        supervised.main()
        self.assert_dispatch(attempts=1, moved=True)
        self.begin.assert_called_once()
        self.verify.assert_called_once()
        self.finish.assert_called_once()
        entry, = self.entries()
        self.assertEqual(self.verify.call_args.args[0], entry["row"])
        self.assertEqual(entry["outcome"], "Command finished")
        self.assertEqual(entry["delta_encoder_counts"], [37, 39])
        self.assertLessEqual(entry["time"], entry["returned_at"])
        approval = json.loads((self.stand / "approvals.jsonl").read_text())
        self.assertTrue(entry["session"])
        for record in (approval, entry):
            self.assertEqual(record["session"], entry["session"])
            self.assertEqual(record["full_run"], "run-000002")
            self.assertEqual(record["wheel_ports"], {"left": 3, "right": 2})
            self.assertEqual(record["trim"], 1)
            self.assertEqual(record["effort_pct"], [28, 27])
            self.assertEqual(record["duration_ms"], 100)
            self.assertEqual(record["coast_ms"], 160)
        self.assertTrue((self.destination / "candidate.npz").is_file())
        report = json.loads((self.destination / "update.json").read_text())
        self.assertEqual(report["id"], "run-000003")
        self.assertEqual(report["step"], entry)

    def test_refused_fresh_full_decision_never_dispatches(self):
        self.verify.side_effect = RuntimeError("Full model declined fresh Forward")
        with self.assertRaisesRegex(RuntimeError, "declined fresh Forward"):
            supervised.main()
        self.verify.assert_called_once()
        self.assert_dispatch(attempts=0, moved=False)
        self.assertEqual(self.entries(), [])
        self.assert_no_update()

    def test_stale_armed_decision_never_drives_or_learns(self):
        def delay(code, response):
            if "['arm_once']" in code:
                self.rig.time.sleep_ms(400)
            return response

        self.rig.reply = delay
        with self.assertRaisesRegex(RuntimeError, "Stale decision"):
            supervised.main()
        self.verify.assert_called_once()
        self.assert_dispatch(attempts=1, moved=False)
        entry, = self.entries()
        self.assertEqual(entry["outcome"], "Unconfirmed")
        self.assert_no_update()

    def test_disconnect_after_pulse_never_retries_or_learns(self):
        def disconnect(code, response):
            if "['run_once']" in code:
                raise ConnectionError("Lost board reply")
            return response

        self.rig.reply = disconnect
        with self.assertRaisesRegex(ConnectionError, "Lost board reply"):
            supervised.main()
        self.verify.assert_called_once()
        self.assert_dispatch(attempts=1, moved=True)
        entry, = self.entries()
        self.assertEqual(entry["outcome"], "Unconfirmed")
        self.assertNotIn("delta_encoder_counts", entry)
        self.assert_no_update()
