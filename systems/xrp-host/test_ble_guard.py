"""Exercise both RAM-only wheel programs and the arm without a device or radio."""
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import Mock, call, patch

from cadence_xrp.ble_guard import GUARD_SOURCE
from test_step import Rig


def install(rig, alive=lambda: True):
    rig.env["link_alive"] = alive
    exec(GUARD_SOURCE, rig.env)


class BLEGuardTests(TestCase):
    def test_invalid_or_missing_link_cannot_fall_back_to_usb(self):
        for probe in (None, lambda: False, lambda: 1, Mock(side_effect=OSError("radio"))):
            with self.subTest(probe=probe):
                r = Rig()
                if probe is not None:
                    r.env["link_alive"] = probe
                with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                    exec(GUARD_SOURCE, r.env)
                r.env["link_alive"] = lambda: True
                with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                    r.arm()
                r.no_outputs()

    def test_loss_while_waiting_for_press_release_or_clearance(self):
        for loss in (25, 95, 400):
            with self.subTest(loss=loss):
                r = Rig()
                install(r, lambda: r.time.now < loss)
                with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                    r.arm()
                self.assertLess(r.time.now - loss, 6)
                self.assertIsNone(r.env["armed_time"])
                r.sample.assert_not_called()
                r.no_outputs()

    def test_loss_during_a_read_revokes_permission(self):
        for name in ("sample", "wheel_counts", "sample_imu"):
            with self.subTest(read=name):
                r = Rig()

                def read():
                    r.env["link_alive"] = lambda: False
                    return r.row

                if name != "sample":
                    r.env[name] = read
                install(r)
                r.arm()
                if name == "sample":
                    r.sample.side_effect = read
                with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                    if name == "sample":
                        r.step()
                    else:
                        r.env[name]()
                self.assertIsNone(r.env["armed_time"])
                r.no_outputs()

    def test_interrupt_cannot_leave_an_armed_session(self):
        r = Rig()
        install(r)
        r.arm()
        r.env["link_alive"] = Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            r.env["check_switch"]()
        self.assertIsNone(r.env["armed_time"])
        r.env["link_alive"] = lambda: True
        with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
            r.arm()
        r.no_outputs()

    def test_loss_between_wheel_writes_stops_both(self):
        r = Rig()
        install(r)
        r.arm()

        def drop(value):
            if value:
                r.env["link_alive"] = lambda: False

        r.motors[0].set_effort.side_effect = drop
        with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
            r.step()
        self.assertEqual(r.motors[0].set_effort.call_args_list, [call(.28), call(0)])
        r.motors[1].set_effort.assert_called_once_with(0)

    def test_loss_or_probe_error_mid_pulse_always_cleans_up(self):
        for action in ("forward", "signal"):
            for error in (False, True):
                with self.subTest(action=action, error=error):
                    r = Rig(20 if action == "signal" else 40)
                    install(r)
                    r.arm()
                    loss = r.time.now + 50

                    def probe():
                        if r.time.now < loss:
                            return True
                        if error:
                            raise OSError("radio")
                        return False

                    r.env["link_alive"] = probe
                    with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                        r.step(action)
                    self.assertLess(r.time.now - loss, 4)
                    if action == "signal":
                        self.assertEqual(r.servo.method_calls, [call.set_angle(90), call.free()])
                    else:
                        r.stopped()
                    r.env["link_alive"] = lambda: True
                    with self.assertRaisesRegex(RuntimeError, "No active permission"):
                        r.step(action)
                    with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                        r.arm()

    def test_distance_controller_inherits_guard_with_prepared_wheels(self):
        for prepare_first in (False, True):
            with self.subTest(prepare_first=prepare_first):
                r = Rig(40)
                exec(Path(__file__).with_name("floor_distance_step.py").read_text(), r.env)
                with patch.dict(sys.modules, r.modules):
                    if prepare_first:
                        r.env["prepare_wheels"]()
                    install(r)
                    if not prepare_first:
                        r.env["prepare_wheels"]()
                r.arm()
                loss = r.time.now + 55
                r.env["link_alive"] = lambda: r.time.now < loss
                with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                    r.env["run_distance_once"]("forward", 0, 0, r.row[:3], (.23, .37, .33, .47, 35, 45))
                self.assertLess(r.time.now - loss, 4)
                self.assertIsNone(r.env["prepared_wheels"])
                for motor in r.motors:
                    self.assertEqual(motor.set_effort.call_args_list, [call(.28), call(0)])

    def test_healthy_link_keeps_single_use_duration_and_decision_deadline(self):
        for action, duration in (("forward", 260), ("signal", 300)):
            r = Rig(20 if action == "signal" else 40)
            install(r)
            r.arm()
            start = r.time.now
            r.step(action)
            self.assertIn(r.time.now - start, range(duration, duration + 3))
            with self.assertRaisesRegex(RuntimeError, "No active permission"):
                r.step(action)
        r = Rig()
        install(r)
        r.arm()
        r.time.now += 400
        with self.assertRaisesRegex(RuntimeError, "Stale decision"):
            r.step()
        r.no_outputs()
