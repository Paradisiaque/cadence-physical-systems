"""The full Cadence policy and the actual board routines, with USB and XRPLib simulated."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

from cadence_xrp import OUTPUTS, XRPBrain, hardware, trial
from test_full_rig import USBRig


POSES = {"stop": (.1, .1, 40), "forward": (.85, .85, 40), "left": (.85, .1, 40),
         "right": (.1, .85, 40), "signal": (.85, .85, 20)}
ROWS = [dict(left=x, right=y, cm=z, action=a, imu=[0, 0, 1, 0, 0, 0],
             delta_encoder_counts=[0, 0], powered=False, button=False, source="xrp-usb")
        for a, (x, y, z) in POSES.items()]


class FullTrialTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = XRPBrain.fit(ROWS)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.profile = self.root / "full" / "demonstrations.json"
        self.profile.parent.mkdir()
        self.profile.write_text(json.dumps(ROWS))
        self.log = self.profile.with_name("steps.jsonl")
        self.model.reset()
        self.fit = self.enterContext(patch.object(XRPBrain, "fit", return_value=self.model))
        self.rig = self.enterContext(USBRig())
        self.enterContext(patch.object(trial, "XRP", self.rig.open))
        self.enterContext(patch.object(hardware, "XRP", self.rig.open))
        self.identity = self.enterContext(patch.object(trial, "controller_identity", return_value="A"))
        self.enterContext(patch("time.sleep"))
        self.enterContext(patch("sys.stdin.isatty", return_value=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch("builtins.input", side_effect=self.answer))
        self.manual = [140, -140]
        self.action = "forward"

    def answer(self, prompt):
        if "WHEELS CLEAR" in prompt:
            return "WHEELS CLEAR"
        if "turn only" in prompt:
            i = 0 if "left" in prompt else 1
            self.rig.counts[i] += self.manual[i]
        elif "Show" in prompt:
            pose = "stop" if "Stop" in prompt else self.action
            self.rig.left, self.rig.right, self.rig.cm = POSES[pose]
        elif "Wait two seconds" in prompt:
            self.assertNotIn("_pai_xrp", self.rig.globals)
            self.rig.powered = True
        elif "socket" in prompt:
            return "2"
        elif "angle" in prompt:
            return "91"
        elif "single action" in prompt:
            self.assertIn(self.action.upper(), prompt)
            return self.action.upper()
        else:
            self.fail(f"Unknown operator prompt {prompt!r}")
        return ""

    def assert_idle(self):
        for motor in self.rig.motors:
            self.assertTrue(all(c == call(0) for c in motor.set_effort.call_args_list))
        self.rig.servo.set_angle.assert_not_called()
        self.assertFalse(self.log.exists() and self.log.read_text())

    def check_action(self, action, expected):
        self.action = action
        with patch.object(self.model, "observe", wraps=self.model.observe) as observe:
            result = trial.trial(self.root)
        self.fit.assert_called_once_with(ROWS)
        self.assertEqual(observe.call_args, call(result["after"]))
        self.assertEqual(result["decision"]["slots"], OUTPUTS[action])
        self.assertTrue(result["feedback_decision"]["qualified"])
        self.assertEqual(result["after"]["previous"], action)
        self.assertEqual(result["after"]["delta_encoder_counts"], expected)
        self.assertEqual(result["after"]["imu"], ROWS[0]["imu"])
        entry = json.loads(self.log.read_text())
        self.assertEqual(entry["outcome"], "Command finished")
        self.assertEqual(entry["wheel_ports"], {"left": 3, "right": 2})
        self.assertNotIn("warning", result)
        for motor, count in zip(self.rig.motors, expected, strict=True):
            pulses = [c for c in motor.set_effort.call_args_list if c != call(0)]
            self.assertEqual(pulses, [call(.28)] if count else [])
            motor.set_effort.assert_called_with(0)
        if action != "signal":
            self.rig.servo.set_angle.assert_not_called()
        return result

    def test_forward(self):
        self.check_action("forward", [30, 30])

    def test_forward_logs_left_then_right_from_distinct_channels(self):
        self.rig.increments = [19, 31]
        result = self.check_action("forward", [19, 31])
        self.assertEqual(result["row"]["encoder_counts"], [140, -140])
        self.assertEqual(result["after"]["encoder_counts"], [159, -109])
        self.assertEqual(json.loads(self.log.read_text())["after"]["delta_encoder_counts"], [19, 31])

    def test_power_off_telemetry_uses_motor_3_then_motor_R(self):
        self.rig.counts = [42, -35]
        with hardware.power_off(self.root) as sample:
            # Preparing the session zeroes both wheels and reads a baseline.
            pair = [call(3), call(2)]
            self.assertEqual(self.rig.get_motor.call_args_list, pair * 2)
            self.rig.get_motor.reset_mock()
            self.rig.counts = [31, 4]
            row = sample()
            self.assertEqual(self.rig.get_motor.call_args_list, pair)
            self.assertEqual(row["encoder_counts"], [31, 4])
            self.assertEqual(row["delta_encoder_counts"], [-11, 39])
        self.assert_idle()

    def test_left(self):
        self.check_action("left", [0, 30])

    def test_right(self):
        self.check_action("right", [30, 0])

    def test_arm_only(self):
        result = self.check_action("signal", [0, 0])
        self.assertEqual(result["servo_port"], 2)
        self.assertEqual(result["after"]["commanded_degrees"], 91)
        self.rig.servo.set_angle.assert_called_once_with(91)
        self.rig.servo.free.assert_called_once_with()

    def test_stop_stays_unpowered(self):
        self.action = "stop"
        with self.assertRaisesRegex(RuntimeError, "chose Stop"):
            trial.trial(self.root)
        self.assertFalse(self.rig.powered)
        self.assert_idle()

    def test_silent_left_encoder_blocks_power_transition(self):
        self.manual[0] = 0
        with self.assertRaisesRegex(RuntimeError, "left wheel"):
            trial.trial(self.root)
        self.assertFalse(self.rig.powered)
        self.assert_idle()

    def test_identity_change(self):
        self.identity.side_effect = ["A", "B"]
        with self.assertRaisesRegex(RuntimeError, "Controller"):
            trial.trial(self.root)
        self.assert_idle()

    def test_missing_user(self):
        self.rig.auto_user = False
        with self.assertRaisesRegex(RuntimeError, "fresh USER"):
            trial.trial(self.root)
        self.assert_idle()

    def test_lost_reply_after_dispatch_no_retry(self):
        def drop(code, output):
            if "['run_once']" in code:
                raise TimeoutError("Lost response")
            return output
        self.rig.reply = drop
        with self.assertRaisesRegex(TimeoutError, "Lost response"):
            trial.trial(self.root)
        for motor in self.rig.motors:
            self.assertEqual(motor.set_effort.call_args_list.count(call(.28)), 1)
            motor.set_effort.assert_called_with(0)
        entry = json.loads(self.log.read_text())
        self.assertEqual(entry["outcome"], "Unconfirmed")
        self.assertNotIn("feedback_decision", entry)

    def test_unexpected_encoder_response_preserved_and_flagged(self):
        self.rig.increments = [0, 35]
        result = trial.trial(self.root)
        self.assertEqual(result["after"]["delta_encoder_counts"], [0, 35])
        self.assertIn("encoder", result["warning"])

    def test_missing_stop_or_second_lesson_and_bad_provenance_never_open_usb(self):
        for rows, error in [([], RuntimeError), (ROWS[:1], RuntimeError), (ROWS[1:], RuntimeError),
                            ([ROWS[0], dict(ROWS[1], source="demo")], ValueError),
                            ([ROWS[0], dict(ROWS[1], imu=None)], ValueError)]:
            self.profile.write_text(json.dumps(rows))
            with self.assertRaises(error):
                trial.trial(self.root)
        self.fit.assert_not_called()
        self.assertEqual(self.rig.commands, [])

    def test_power_off_teaching_captures_real_telemetry_in_separate_profile(self):
        self.profile.unlink()
        row = trial.teach("forward", self.root)
        self.assertEqual(json.loads(self.profile.read_text()), [row])
        self.assertEqual(row["imu"], ROWS[0]["imu"])
        self.assertEqual(row["delta_encoder_counts"], [0, 0])
        self.assertFalse(row["powered"])
        self.assertFalse((self.root / "lessons.json").exists())
        self.assert_idle()
        self.rig.powered = True
        with self.assertRaisesRegex(RuntimeError, "OFF"):
            trial.teach("forward", self.root)
        self.assertEqual(json.loads(self.profile.read_text()), [row])

    def test_motion_during_power_change_is_not_absorbed_into_baseline(self):
        def identity(robot):
            if robot.powered:
                robot.counts[0] += 1
            return "A"
        self.identity.side_effect = identity
        with self.assertRaisesRegex(RuntimeError, "power change"):
            trial.trial(self.root)
        self.assert_idle()

    def test_unexpected_movement_while_awaiting_user(self):
        def shift(code, response):
            if "def arm_once" in code:
                self.rig.counts[1] += 5
            return response
        self.rig.reply = shift
        with self.assertRaisesRegex(RuntimeError, "Encoder movement"):
            trial.trial(self.root)
        self.assert_idle()

    def test_board_checks_counters_after_user_before_actuation(self):
        def shift(code, response):
            if "['arm_once']()" in code:
                self.rig.counts[1] += 5
            return response
        self.rig.reply = shift
        with self.assertRaisesRegex(RuntimeError, "Encoder movement"):
            trial.trial(self.root)
        for motor in self.rig.motors:
            self.assertTrue(all(c == call(0) for c in motor.set_effort.call_args_list))
        self.assertEqual(json.loads(self.log.read_text())["outcome"], "Unconfirmed")

    def test_lost_post_echo_preserves_confirmed_encoder_result(self):
        def packet():
            lost = self.rig.counts[0] == self.manual[0] + 30
            return [self.rig.left, self.rig.right, 65535 if lost else self.rig.cm,
                    self.rig.powered, self.rig._pressed()]
        self.rig._packet = packet
        result = trial.trial(self.root)
        self.assertEqual(result["outcome"], "Command finished")
        self.assertEqual(result["after"]["delta_encoder_counts"], [30, 30])
        self.assertIsNone(result["after"]["cm"])
        self.assertIn("sensor_error", result["after"])
        self.assertIsNone(result["feedback_decision"])
