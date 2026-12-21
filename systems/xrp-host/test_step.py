"""Exercise the on-device source in memory, without importing the host or a driver."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch


STEP = compile((Path(__file__).parent / "cadence_xrp" / "xrp_step.py").read_text(), "xrp_step.py", "exec")


class Clock:
    now = 0

    def ticks_ms(self):
        return self.now

    @staticmethod
    def ticks_diff(now, earlier):
        return now - earlier

    def sleep_ms(self, duration):
        self.now += duration
        if self.now > 20000:
            raise AssertionError("Unbounded wait")


class Rig:
    def __init__(self, cm=60):
        self.time = Clock()
        self.board = Mock()
        self.board.is_button_pressed.side_effect = lambda: 50 <= self.time.now < 120
        self.board.are_motors_powered.return_value = True
        self.row = [.3, .4, cm, True, False]
        self.sample = Mock(return_value=self.row)
        self.env = dict(time=self.time, board=self.board, sample=self.sample)
        # Keep the simulated wiring independent of the production constants.
        # The two positions in every packet mean left, right, in that order.
        self.by_port = {3: Mock(name="left_motor_3"), 2: Mock(name="right_motor_R")}
        self.motors = [self.by_port[3], self.by_port[2]]
        self.servo = Mock()
        self.get_motor = Mock(side_effect=self._motor)
        self.get_servo = Mock(return_value=self.servo)
        for m in self.motors:
            m.get_position_counts.return_value = 0
        self.modules = {
            "XRPLib": Mock(),
            "XRPLib.encoded_motor": Mock(EncodedMotor=Mock(get_default_encoded_motor=self.get_motor)),
            "XRPLib.servo": Mock(Servo=Mock(get_default_servo=self.get_servo)),
        }
        with patch.dict(sys.modules, self.modules):
            exec(STEP, self.env)

    def _motor(self, port):
        if type(port) is not int or port not in self.by_port:
            raise AssertionError(f"Unexpected motor port {port!r}. Only 3 and 2 are wired.")
        return self.by_port[port]

    def arm(self):
        return self.env["arm_once"]()

    def step(self, action="forward", port=1, degrees=90, prior=None, bounds=None):
        if bounds is None:
            bounds = (.23, .37, .33, .47, max(2, self.row[2]-5), min(400, self.row[2]+5))
        with patch.dict(sys.modules, self.modules):
            return self.env["run_once"](action, port, degrees, self.row[:3] if prior is None else prior, bounds)

    def no_outputs(self):
        self.get_motor.assert_not_called()
        self.get_servo.assert_not_called()

    def stopped(self):
        self.get_motor.assert_has_calls([call(3), call(2)])
        for m in self.motors:
            m.set_effort.assert_called_with(0)


class TestStep(unittest.TestCase):
    def test_cold_driver_lookup_precedes_user_and_is_not_repeated(self):
        r = Rig()
        resolve = r.get_motor.side_effect
        def cold(index):
            r.time.sleep_ms(450)
            return resolve(index)
        r.get_motor.side_effect = cold
        r.board.is_button_pressed.side_effect = lambda: 950 <= r.time.now < 1020
        with patch.dict(sys.modules, r.modules):
            r.env["prepare_wheels"]()
        self.assertEqual(r.time.now, 900)
        self.assertIsNone(r.env["armed_time"])
        for motor in r.motors:
            motor.set_effort.assert_not_called()
            motor.set_speed.assert_not_called()
        r.arm()
        r.step()
        self.assertEqual(r.get_motor.call_args_list, [call(3), call(2)])
        self.assertIsNone(r.env["prepared_wheels"])
        r.stopped()

    def test_prepared_wheels_require_fresh_approval_and_stationary_counts(self):
        for reason in ("not approved", "stale", "moved", "slow sensor"):
            with self.subTest(reason):
                r = Rig()
                with patch.dict(sys.modules, r.modules):
                    r.env["prepare_wheels"]()
                if reason != "not approved":
                    r.arm()
                if reason == "stale":
                    r.time.now += 400
                if reason == "moved":
                    r.by_port[3].get_position_counts.return_value = 1
                if reason == "slow sensor":
                    r.sample.side_effect = lambda: r.time.sleep_ms(600) or r.row
                with self.assertRaises(RuntimeError):
                    r.step()
                self.assertIsNone(r.env["prepared_wheels"])
                for motor in r.motors:
                    self.assertTrue(all(c == call(0) for c in motor.set_effort.call_args_list))

    def test_requires_fresh_press_release_and_clearance_delay(self):
        r = Rig()
        with self.assertRaises(RuntimeError):
            r.step()
        self.assertEqual(r.arm(), r.row)
        self.assertGreaterEqual(r.time.now, 1120)
        self.assertEqual(r.env["armed_time"], r.time.now)
        r.sample.assert_called_once()
        r.no_outputs()

    def test_failed_rearm_revokes_previous_permission(self):
        for reason, button, power in [
            ("initially held", lambda t: True, True),
            ("no press", lambda t: False, True),
            ("no release", lambda t: t >= 50, True),
            ("late release", lambda t: 50 <= t < 8000, True),
            ("bounce", lambda t: 50 <= t < 60, True),
            ("second press", lambda t: 50 <= t < 120 or t >= 200, True),
            ("unpowered", lambda t: False, False),
        ]:
            with self.subTest(reason):
                r = Rig()
                r.arm()
                start = r.time.now
                r.board.is_button_pressed.side_effect = lambda: button(r.time.now - start)
                r.board.are_motors_powered.return_value = power
                with self.assertRaises(RuntimeError):
                    r.arm()
                if reason in ("no press", "no release"):
                    self.assertTrue(8000 <= r.time.now - start < 8050)
                self.assertIsNone(r.env["armed_time"])
                r.no_outputs()

    def test_rejects_stale_time_and_unknown_or_stop_commands(self):
        for action, age in [("forward", -1), ("forward", 400), ("signal", 401),
                            ("stop", 0), ("reverse", 0)]:
            with self.subTest(action=action, age=age):
                r = Rig(20 if action == "signal" else 60)
                r.arm()
                r.time.now += age
                with self.assertRaises(RuntimeError):
                    r.step(action)
                self.assertIsNone(r.env["armed_time"])
                r.no_outputs()

    def test_preflight_invalid_or_changed_sensor(self):
        for field, value in [(0, -.01), (1, 1.1), (0, float("nan")), (0, .42),
                             (1, .28), (2, None), (2, 65535), (2, 401), (2, 1),
                             (2, float("nan")), (2, 56.9), (2, 63.1),
                             (3, False), (4, True)]:
            with self.subTest(field=field, value=value):
                r = Rig()
                r.arm()
                current = r.row.copy()
                current[field] = value
                r.sample.return_value = current
                with self.assertRaises(RuntimeError):
                    r.step()
                self.assertIsNone(r.env["armed_time"])
                r.no_outputs()

    def test_prior_reading_also_must_be_valid_and_clear(self):
        for action, cm, prior in [
            ("signal", 15, [.3, .4, 14]),
            ("signal", 25, [.3, .4, 26]),
            ("right", 31, [.3, .4, 30]),
            ("forward", 60, [float("nan"), .4, 60]),
            ("forward", 60, [.3, float("nan"), 60]),
            ("forward", 60, [.3, .4, float("nan")]),
        ]:
            with self.subTest(action=action, prior=prior):
                r = Rig(cm)
                r.arm()
                with self.assertRaises(RuntimeError):
                    r.step(action, prior=prior)
                r.no_outputs()

    def test_clearance_and_arm_limits(self):
        for args in [("forward", 30, 1, 90), ("left", 20, 1, 90), ("right", 2, 1, 90),
                     ("signal", 14, 1, 90), ("signal", 26, 1, 90), ("signal", 20, 0, 90),
                     ("signal", 20, 5, 90), ("signal", 20, 1, 69), ("signal", 20, 1, 111)]:
            action, cm, port, angle = args
            with self.subTest(args=args):
                r = Rig(cm)
                r.arm()
                with self.assertRaises(RuntimeError):
                    r.step(action, port, angle)
                r.no_outputs()

    def test_wheel_directions_duration_counts_and_one_shot(self):
        for action, efforts in [("forward", (.28, .28)), ("left", (0, .28)), ("right", (.28, 0))]:
            with self.subTest(action=action):
                r = Rig()
                r.arm()
                start = r.time.now
                after = [.35, .4, 56, True, False]
                r.sample.side_effect = [r.row, after]
                r.by_port[3].get_position_counts.side_effect = [10, 13]
                r.by_port[2].get_position_counts.side_effect = [-7, 1]
                events = []
                for port, motor in r.by_port.items():
                    motor.set_effort.side_effect = lambda value, p=port: events.append((p, value, r.time.now - start))
                self.assertEqual(r.step(action), [r.row, after, [3, 8]])
                self.assertEqual(r.get_motor.call_args_list, [call(3), call(2)])
                for motor in r.motors:
                    self.assertEqual(motor.method_calls[0], call.set_speed(0))
                self.assertEqual([(p, v) for p, v, _ in events],
                                 [(3, efforts[0]), (2, efforts[1]), (3, 0), (2, 0)])
                self.assertTrue(100 <= events[-1][2] < 105)
                r.stopped()
                r.get_servo.assert_not_called()
                with self.assertRaises(RuntimeError):
                    r.step(action)
                self.assertEqual(len(events), 4)

    def test_standalone_board_preserves_signed_left_and_right_deltas(self):
        r = Rig()
        self.assertEqual(r.env["WHEEL_PORTS"], (3, 2))
        r.arm()
        r.by_port[3].get_position_counts.side_effect = [12, -6]
        r.by_port[2].get_position_counts.side_effect = [-8, 19]
        self.assertEqual(r.step()[2], [-18, 27])
        r.stopped()

    def test_signal_is_bounded_and_releases(self):
        for cm, port, angle in [(15, 1, 70), (25, 4, 110)]:
            with self.subTest(port=port):
                r = Rig(cm)
                r.arm()
                start = r.time.now
                self.assertEqual(r.step("signal", port, angle), [r.row, r.row, None])
                self.assertTrue(300 <= r.time.now - start < 305)
                r.get_servo.assert_called_once_with(port)
                self.assertEqual(r.servo.method_calls, [call.set_angle(angle), call.free()])
                r.get_motor.assert_not_called()
                self.assertIsNone(r.env["armed_time"])

    def test_switch_abort_before_and_during_outputs(self):
        for action in ("forward", "signal"):
            for event in ("USER", "power"):
                for delay in (0, 50):
                    with self.subTest(action=action, event=event, delay=delay):
                        r = Rig(20 if action == "signal" else 60)
                        r.arm()
                        at = r.time.now + delay
                        if event == "USER":
                            r.board.is_button_pressed.side_effect = lambda: r.time.now >= at
                        else:
                            r.board.are_motors_powered.side_effect = lambda: r.time.now < at
                        with self.assertRaises(RuntimeError):
                            r.step(action)
                        self.assertLess(r.time.now - at, 5)
                        if not delay:
                            r.no_outputs()
                        elif action == "signal":
                            r.servo.free.assert_called_once()
                        else:
                            r.stopped()

    def test_slow_resample_expires_before_output(self):
        for action in ("forward", "signal"):
            with self.subTest(action=action):
                r = Rig(20 if action == "signal" else 60)
                r.arm()
                r.sample.side_effect = lambda: r.time.sleep_ms(600) or r.row
                with self.assertRaises(RuntimeError):
                    r.step(action)
                r.servo.set_angle.assert_not_called()
                for motor in r.motors:
                    self.assertTrue(all(c == call(0) for c in motor.set_effort.call_args_list))

    def test_faults_during_output_always_attempt_cleanup(self):
        for action, fault in [("signal", KeyboardInterrupt), ("forward", OSError),
                              ("forward", KeyboardInterrupt)]:
            with self.subTest(action=action, fault=fault):
                r = Rig(20 if action == "signal" else 60)
                r.arm()
                if action == "signal":
                    r.servo.set_angle.side_effect = fault
                else:
                    r.by_port[2].set_effort.side_effect = lambda value: self.raise_if_nonzero(value, fault)
                with self.assertRaises(fault):
                    r.step(action)
                if action == "signal":
                    r.servo.free.assert_called_once()
                else:
                    r.stopped()
                self.assertIsNone(r.env["armed_time"])

    @staticmethod
    def raise_if_nonzero(value, fault):
        if value:
            raise fault()

    def test_right_stop_even_if_left_stop_fails(self):
        r = Rig()
        r.arm()
        r.by_port[3].set_effort.side_effect = [None, OSError("stop failed")]
        with self.assertRaisesRegex(OSError, "stop failed"):
            r.step()
        r.stopped()


if __name__ == "__main__":
    unittest.main()
