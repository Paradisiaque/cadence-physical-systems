"""Exercise a single calibrated floor pulse with fake USB, motors and board clock."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock

import preflight
import supervised
from pilot import DATA, Pilot
from test_full_rig import USBRig


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class FloorTrialTests(TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA/"floor/surface-01/calibration.json").exists():
            raise SkipTest("The local floor surface calibration is unavailable.")
        # Never write to the original. Later floor attempts must not make this
        # simulated first pulse dependent on the state of the physical robot.
        root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.base = copytree(DATA, root/"fixture", ignore=ignore_patterns(
            "action-view.json", "motion.lock", "launcher-status.txt"))
        for name in ("steps", "approvals", "movements"):
            (cls.base/"floor"/f"{name}.jsonl").write_text("")

    def setUp(self):
        self.data = copytree(self.base, Path(self.enterContext(TemporaryDirectory()))/"data")
        self.floor = self.data/"floor"
        self.surface = self.floor/"surface-01"
        self.approvals = self.floor/"approvals.jsonl"
        self.log = self.floor/"steps.jsonl"
        self.rig = self.enterContext(USBRig(left=.511, right=.691, cm=43.))
        self.rig.increments = [28, 31]
        self.enterContext(mock.patch.object(supervised, "DATA", self.data))
        self.usb = self.enterContext(mock.patch.object(supervised, "XRP", side_effect=self.rig.open))
        self.identity = self.enterContext(mock.patch.object(supervised, "controller_identity", return_value="mock"))
        self.enterContext(mock.patch.object(supervised.time, "sleep"))
        self.enterContext(mock.patch("sys.stdin.isatty", return_value=True))
        self.enterContext(mock.patch("sys.argv", ["supervised.py", "--floor-first"]))
        self.operator = self.enterContext(mock.patch("builtins.input", side_effect=self.answer))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def answer(self, prompt):
        if "FLOOR CLEAR" in prompt:
            self.assertFalse(self.rig.powered)
            return "FLOOR CLEAR"
        if "Press RETURN" in prompt:
            self.assertNotIn("_pai_xrp", self.rig.globals)
            for motor in self.rig.motors:
                motor.set_effort.assert_called_once_with(0)
                motor.set_speed.assert_called_once_with(0)
            self.rig.powered = True
            return ""
        if "FORWARD" in prompt:
            self.assertTrue(self.rig.powered)
            self.assertEqual(self.identity.call_count, 2)
            return "FORWARD"
        self.fail(f"Unexpected prompt {prompt!r}")

    def assert_unmoved(self):
        self.rig.servo.set_angle.assert_not_called()
        for motor in self.rig.motors:
            self.assertTrue(all(c == mock.call(0) for c in motor.set_effort.call_args_list))

    def assert_one_pulse(self):
        self.assertEqual(self.usb.call_count, 2)
        self.assertNotIn("_pai_xrp", self.rig.globals)
        for fn in ("arm_once", "run_once"):
            self.assertEqual(sum(f"['{fn}']" in code for code in self.rig.commands), 1)
        for port in (3, 2):
            calls = self.rig.by_port[port].set_effort.call_args_list
            self.assertEqual(calls, [mock.call(0), mock.call(.28), mock.call(0)])
        self.rig.servo.set_angle.assert_not_called()

    def test_real_surface_guard_and_one_timed_pulse_on_fake_board(self):
        # The new right reflectance is outside the original Forward box.
        with self.assertRaises(RuntimeError):
            supervised.bounds_for(Pilot(self.data).examples, self.rig.sample(), "forward")
        timing = []
        for port in (3, 2):
            motor = self.rig.by_port[port]
            def track(value, previous=motor.set_effort.side_effect, port=port):
                timing.append((port, value, self.rig.time.now))
                previous(value)
            motor.set_effort.side_effect = track
        supervised.main()
        self.assert_one_pulse()
        start, end = timing[2][2], timing[-1][2]
        self.assertTrue(100 <= end-start < 103)
        self.assertEqual(self.rig.time.now-end, 160)
        self.assertEqual(timing[2:], [(3,.28,start), (2,.28,start), (3,0,end), (2,0,end)])
        step, = rows(self.log)
        approval, = rows(self.approvals)
        self.assertEqual(step["outcome"], "Command finished")
        self.assertFalse(step["stand"])
        self.assertEqual(step["approved"], "forward")
        self.assertEqual(step["delta_encoder_counts"], self.rig.increments)
        self.assertEqual(step["full_preview"], approval["full_preview"])
        for vote in (step["full_preview"], step["full_decision"]):
            self.assertTrue(vote["qualified"])
            self.assertEqual(vote["choice"], "forward")
            self.assertEqual(vote["slots"], [1,1,0])
        for doc in (step,approval):
            self.assertEqual(doc["session"],step["session"])
            self.assertEqual(doc["profile"],"floor")
            self.assertEqual(doc["surface"],"surface-01")
            self.assertEqual(doc["surface_checkpoint"],preflight.identity(Pilot(self.surface)))
            self.assertEqual(doc["pilot"],preflight.identity(Pilot(self.data)))
            self.assertEqual(doc["wheel_ports"],{"left":3,"right":2})
            self.assertEqual(doc["effort_pct"],[28,28])
            self.assertEqual((doc["duration_ms"],doc["coast_ms"]),(100,160))
        self.assertFalse(rows(self.floor/"movements.jsonl"))
        for path in ("steps.jsonl","stand/approvals.jsonl","floor/surface-01/full.npz"):
            self.assertEqual((self.data/path).read_bytes(),(self.base/path).read_bytes())
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.assert_one_pulse()

    def test_mode_collisions_prevent_usb(self):
        for extra in ("--stand", "--multi-action", "--learn", "--balance", "--full-learning", "--memory-learning"):
            with self.subTest(option=extra), mock.patch("sys.argv",["supervised.py","--floor-first",extra]):
                with self.assertRaises((RuntimeError,ValueError,SystemExit)):
                    supervised.main()
                self.usb.assert_not_called()

    def test_previous_unconfirmed_step_blocks_start(self):
        self.log.write_text(json.dumps(dict(stand=False,profile="floor",outcome="Unconfirmed"))+"\n")
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_abandoned_approval_blocks_start(self):
        self.approvals.write_text(json.dumps(dict(mode="floor",session="old"))+"\n")
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_altered_calibration_blocks_start(self):
        path = self.surface/"calibration.json"
        ref = json.loads(path.read_text())
        ref["tolerances"] = [.15,.15,10]
        path.write_text(json.dumps(ref))
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_altered_model_blocks_start(self):
        with (self.surface/"full.npz").open("ab") as f:
            f.write(b"fixture changed")
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_invalid_stop_check_blocks_start(self):
        path = self.surface/"motion-prep/verified-stop.json"
        report = json.loads(path.read_text())
        report["readings"][0]["powered"] = True
        path.write_text(json.dumps(report))
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_cancelled_floor_prompt(self):
        self.operator.side_effect = ["WHEELS CLEAR"]
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.assertFalse(self.rig.powered)
        self.assert_unmoved()
        self.assertEqual(rows(self.approvals),[])

    def test_stop_pose_refused_before_power_transition(self):
        self.rig.cm = 18.9
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.assertFalse(self.rig.powered)
        self.assert_unmoved()
        self.assertFalse(rows(self.log))

    def test_new_controller_refused(self):
        self.identity.side_effect=["one","two"]
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.assert_unmoved()
        self.assertFalse(rows(self.approvals))

    def test_stop_after_user_never_dispatched(self):
        def stop(code,reply):
            if "['arm_once']" in code:
                self.rig.cm = 18.9
                return json.dumps(self.rig._packet())
            return reply
        self.rig.reply = stop
        with self.assertRaises((ValueError,RuntimeError)):
            supervised.main()
        self.assert_unmoved()
        self.assertFalse(rows(self.log))
        self.assertFalse(any("['run_once']" in c for c in self.rig.commands))

    def test_changed_direction_after_user_never_dispatched(self):
        evaluate = supervised.evaluate
        def changed(brain,row):
            decision = evaluate(brain,row)
            if self.rig.user_at is not None:
                return dict(decision,choice="left")
            return decision
        with mock.patch.object(supervised,"evaluate",side_effect=changed):
            with self.assertRaises((ValueError,RuntimeError)):
                supervised.main()
        self.assert_unmoved()
        self.assertFalse(rows(self.log))
        self.assertIsNotNone(self.rig.user_at)

    def test_missed_user_never_dispatches(self):
        self.rig.auto_user = False
        with self.assertRaisesRegex(RuntimeError,"No fresh USER"):
            supervised.main()
        self.assert_unmoved()
        self.assertFalse(rows(self.log))

    def test_expired_permission_stops_on_board(self):
        def delay(code, reply):
            if "['arm_once']" in code:
                self.rig.time.sleep_ms(400)
            return reply
        self.rig.reply = delay
        with self.assertRaisesRegex(RuntimeError,"Stale decision"):
            supervised.main()
        self.assert_unmoved()
        self.assertEqual(rows(self.log)[0]["outcome"],"Unconfirmed")

    def test_lost_reply_no_retry_or_memory_write(self):
        def lost(code, reply):
            if "['run_once']" in code:
                raise ConnectionError("Simulated timeout")
            return reply
        self.rig.reply = lost
        with self.assertRaisesRegex(ConnectionError,"Simulated timeout"):
            supervised.main()
        self.assert_one_pulse()
        self.assertEqual(rows(self.log)[0]["outcome"],"Unconfirmed")
        self.assertFalse(rows(self.floor/"movements.jsonl"))
