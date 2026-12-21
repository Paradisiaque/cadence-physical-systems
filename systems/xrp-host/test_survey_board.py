"""Run the RAM survey program and BLE guard on a virtual clock and mock XRPLib."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import call, patch

from cadence_xrp.ble_guard import guarded_source
from test_full_rig import USBRig


ROOT = Path(__file__).resolve().parent
PRELUDE = (ROOT / "cadence_xrp/xrp_step.py").read_text().split("def run_once(")[0]
PRELUDE += "\n_user_pin=board.button\n"
SURVEY = (ROOT / "survey_board.py").read_text()


class UserPin:
    IRQ_FALLING = 4
    handler = None

    def irq(self, handler, trigger=None):
        if handler is not None and trigger != self.IRQ_FALLING:
            raise AssertionError("Expected falling edge on USER")
        self.handler = handler

    def tap(self):
        # A short tap goes away before the next polled switch read.
        self.handler(self)


class SurveyRig(USBRig):
    transport = "ble"

    def __init__(self):
        super().__init__(left=.55, right=.60, cm=43)
        self.powered = True
        self.clients = {17}
        self.pin = self.board.button = UserPin()
        self.yaw = 360.
        self.turn = [-3., 3.]
        self.imu.get_acc_rates.return_value = (0, 0, 1000)
        self.imu.get_yaw.side_effect = lambda: self.yaw

    def _effort(self, index, effort):
        super()._effort(index, effort)
        if effort:
            self.yaw += self.turn[index]

    def start(self):
        baseline = self.env["prepare_survey"]()
        self.user_at = self.time.now
        return self.env["begin_survey"](baseline)

    def step(self, index=0, action="left"):
        return self.env["survey_step"](index, action)

    def at(self, delay, event):
        """Inject a single event on the first simulated sleep reaching the delay."""
        deadline = self.time.now + delay
        sleep = self.time.sleep_ms

        def advance(ms):
            sleep(ms)
            if self.time.now >= deadline:
                self.time.sleep_ms = sleep
                event()
        self.time.sleep_ms = advance


@contextmanager
def board(*, started=True):
    r = SurveyRig()
    stream = SimpleNamespace(_uart=SimpleNamespace(_connections=r.clients))
    with r, r.open(), patch.dict(sys.modules, {"machine": SimpleNamespace(Pin=UserPin)}), \
            patch.object(os, "dupterm", create=True, return_value=stream):
        r.env = r.globals["_pai_xrp"]
        r.env["_map_imu"] = r.imu
        exec(guarded_source(r, PRELUDE) + "\n" + SURVEY, r.env)
        if started:
            r.start()
        yield r


class SurveyBoardTests(TestCase):
    def assert_drives(self, r, left=0, right=0):
        for motor, n in zip(r.motors, (left, right)):
            requests = motor.set_effort.call_args_list
            self.assertEqual([v for v in requests if v != call(0)], [call(.28)] * n)
            if requests:
                self.assertEqual(requests[-1], call(0))
        r.servo.set_angle.assert_not_called()

    def test_three_pulses_signed_turns_coast_zero_and_final_lockout(self):
        with board(started=False) as r:
            self.assertNotIn("run_once", r.env)
            initial = r.start()
            self.assertGreaterEqual(initial[3], 1125)
            self.assertEqual(r.get_motor.call_args_list, [call(3), call(2)])
            for motor in r.motors:
                motor.set_speed.assert_called_once_with(0)
            self.assert_drives(r)
            for i, (action, expected, yaw) in enumerate((
                    ("left", [0, 30], 363.), ("right", [30, 0], 360.), ("forward", [30, 30], 360.))):
                r.time.sleep_ms(80)
                before, after, counts, ms, reason = r.step(i, action)
                self.assertEqual((counts, ms, reason), (expected, 100, "pulse"))
                self.assertEqual(after[1], yaw)
                self.assertGreaterEqual(after[3] - before[3], ms + 160)
                self.assert_drives(r, *[(0, 1), (1, 1), (2, 2)][i])
            with self.assertRaisesRegex(RuntimeError, "permission"):
                r.step(3, "forward")
            r.env["finish_survey"]()
            self.assertIsNone(r.pin.handler)
            with self.assertRaisesRegex(RuntimeError, "Start refused"):
                r.env["begin_survey"](r.counts)
            self.assert_drives(r, 2, 2)

    def test_setup_switch_wiring_and_button_are_required(self):
        for failure in ("power", "held", "wiring", "no press", "baseline", "tilt", "missing echo"):
            with self.subTest(failure=failure), board(started=False) as r:
                if failure == "power":
                    r.powered = False
                elif failure == "held":
                    r.user_at = -60
                elif failure == "wiring":
                    r.env["WHEEL_PORTS"] = (1, 2)
                elif failure == "tilt":
                    r.imu.get_acc_rates.return_value = (155, 0, 1000)
                elif failure == "missing echo":
                    r.cm = None
                with self.assertRaises(RuntimeError):
                    if failure in ("no press", "baseline"):
                        baseline = r.env["prepare_survey"]()
                        if failure == "baseline":
                            r.counts[0] += 1
                            r.user_at = r.time.now
                        r.env["begin_survey"](baseline)
                    else:
                        r.start()
                self.assertIsNone(r.env["_permit"])
                self.assert_drives(r)

    def test_out_of_order_wrong_action_or_replay_consumes_ticket(self):
        for args in ((0, "signal"), (0, "forward"), (0, "right"), (1, "right"), (False, "left")):
            with self.subTest(args=args), board() as r:
                with self.assertRaises(RuntimeError):
                    r.step(*args)
                with self.assertRaisesRegex(RuntimeError, "permission"):
                    r.step()
                self.assert_drives(r)
        with board() as r:
            r.step()
            with self.assertRaisesRegex(RuntimeError, "permission"):
                r.step()
            with self.assertRaisesRegex(RuntimeError, "permission"):
                r.step(1, "right")
            self.assert_drives(r, 0, 1)

    def test_expired_session_stale_decision_and_slow_preflight(self):
        for elapsed, error in ((-1, "expired"), (400, "Expired decision"), (5000, "Session expired")):
            with self.subTest(elapsed=elapsed), board() as r:
                r.time.now += elapsed
                with self.assertRaisesRegex(RuntimeError, error):
                    r.step()
                self.assertIsNone(r.env["_permit"])
                self.assert_drives(r)
        with board() as r:
            sample = r.env["sample"]
            r.env["sample"] = lambda: r.time.sleep_ms(600) or sample()
            with self.assertRaisesRegex(RuntimeError, "Expired dispatch"):
                r.step()
            self.assert_drives(r)

    def test_changed_scene_or_sensor_failure_before_dispatch(self):
        for key, value in (("yaw", 360.61), ("yaw", float("nan")), ("counts", [0, 1]),
                           ("left", .61), ("right", .66), ("cm", 39.99), ("cm", 46.01),
                           ("cm", None), ("cm", 65535), ("powered", False)):
            with self.subTest(key=key, value=value), board() as r:
                setattr(r, key, value)
                with self.assertRaises(RuntimeError):
                    r.step()
                self.assertIsNone(r.env["_permit"])
                self.assert_drives(r)

    def test_forward_checks_return_heading_and_range(self):
        for field in ("heading", "range"):
            with self.subTest(field=field), board(started=False) as r:
                if field == "heading":
                    r.turn[1] = 5.1
                else:
                    r.cm = 50.
                r.start()
                r.step()
                r.step(1, "right")
                with self.assertRaisesRegex(RuntimeError, "forward envelope"):
                    r.step(2, "forward")
                self.assert_drives(r, 1, 1)

    def test_user_tap_or_changed_peer_between_commands(self):
        for failure in ("user", "loss", "replacement", "additional"):
            with self.subTest(failure=failure), board() as r:
                r.step()
                if failure == "user":
                    r.pin.tap()
                else:
                    if failure != "additional":
                        r.clients.clear()
                    if failure != "loss":
                        r.clients.add(18)
                with self.assertRaises(RuntimeError):
                    r.step(1, "right")
                self.assertIsNone(r.env["_permit"])
                self.assert_drives(r, 0, 1)

    def test_interrupt_during_motion_and_coast_stops_both_wheels(self):
        for failure in ("user", "link", "power"):
            for delay in (48, 150):
                with self.subTest(failure=failure, delay=delay), board() as r:
                    r.at(delay, {"user": r.pin.tap, "link": r.clients.clear,
                                 "power": lambda: setattr(r, "powered", False)}[failure])
                    start = r.time.now
                    with self.assertRaises(RuntimeError):
                        r.step()
                    self.assertLess(r.time.now-start, delay+4)
                    self.assertIsNone(r.env["_permit"])
                    self.assert_drives(r, 0, 1)

    def test_loss_between_forward_wheel_writes(self):
        with board() as r:
            r.step()
            r.step(1, "right")

            def left(value):
                r._effort(0, value)
                if value:
                    r.clients.clear()

            r.motors[0].set_effort.side_effect = left
            with self.assertRaisesRegex(RuntimeError, "BLE link lost"):
                r.step(2, "forward")
            self.assert_drives(r, 2, 1)

    def test_interrupt_on_second_motor_write_still_zeros_both(self):
        with board() as r:
            r.step()
            r.step(1, "right")
            r.motors[1].set_effort.side_effect = [KeyboardInterrupt, None]
            with self.assertRaises(KeyboardInterrupt):
                r.step(2, "forward")
            self.assertIsNone(r.env["_permit"])
            self.assert_drives(r, 2, 2)

    def test_finish_clears_ticket_and_irq_even_if_first_motor_stop_fails(self):
        with board() as r:
            r.motors[0].set_effort.side_effect = OSError("driver fault")
            r.motors[1].set_effort.reset_mock()
            with self.assertRaisesRegex(OSError, "driver fault"):
                r.env["finish_survey"]()
            r.motors[1].set_effort.assert_called_once_with(0)
            self.assertIsNone(r.pin.handler)
            self.assertIsNone(r.env["_permit"])
            with self.assertRaisesRegex(RuntimeError, "permission"):
                r.step()
            self.assert_drives(r)

    def test_motion_limit_and_unverified_turn_cannot_unlock_more_pulses(self):
        for count, turn, reason in ((55, 3., "motion limit"), (-4, 3., "motion limit"),
                                    (30, 8.1, "motion limit"), (2, 3., "turn unverified"),
                                    (30, -.5, "turn unverified"), (30, .1, "turn unverified")):
            with self.subTest(count=count, turn=turn), board() as r:
                r.increments[1], r.turn[1] = count, turn
                result = r.step()
                self.assertEqual(result[-1], reason)
                with self.assertRaisesRegex(RuntimeError, "permission"):
                    r.step(1, "right")
                self.assert_drives(r, 0, 1)

    def test_transient_nonfinite_yaw_during_pulse_cuts_effort(self):
        with board() as r:
            r.imu.get_yaw.side_effect = [360., float("nan"), 363.]
            result = r.step()
            self.assertEqual(result[-1], "motion limit")
            self.assertLess(result[-2], 100)
            self.assertIsNone(r.env["_permit"])
            self.assert_drives(r, 0, 1)

    def test_lost_echo_after_coast_and_unbalanced_forward_are_not_successes(self):
        with board() as r:
            r.at(180, lambda: setattr(r, "cm", None))
            self.assertEqual(r.step()[-1], "time or range")
            self.assertIsNone(r.env["_permit"])
            self.assert_drives(r, 0, 1)
        with board() as r:
            r.step()
            r.step(1, "right")
            r.increments = [3, 29]
            self.assertEqual(r.step(2, "forward")[-1], "forward unverified")
            self.assertIsNone(r.env["_permit"])
            self.assert_drives(r, 2, 2)
