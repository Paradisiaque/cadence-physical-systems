"""Run the board's trimmed Forward pulse against fake time and drivers only."""
import sys
from unittest import TestCase
from unittest.mock import call, patch

from test_step import Rig


def armed(cm=40, *, prepare=True):
    r = Rig(cm)
    if prepare:
        with patch.dict(sys.modules, r.modules):
            r.env["prepare_wheels"]()
    r.arm()
    return r


def pulse(r, trim, *, action="forward", port=0, degrees=0, expected_counts=None):
    cm = r.row[2]
    bounds = (.23, .37, .33, .47, cm-5, cm+5)
    with patch.dict(sys.modules, r.modules):
        return r.env["run_once"](action, port, degrees, r.row[:3], bounds, expected_counts, trim)


class TrimStepTests(TestCase):
    def assert_rejected(self, r, trim, **kwargs):
        with self.assertRaises(RuntimeError):
            pulse(r, trim, **kwargs)
        self.assertIsNone(r.env["prepared_wheels"])
        self.assertIsNone(r.env["armed_time"])
        r.get_servo.assert_not_called()
        for motor in r.motors:
            motor.set_effort.assert_not_called()

    def test_signed_efforts_duration_coast_and_single_use(self):
        for trim, left, right in [(-2, .26, .28), (-1, .27, .28), (0, .28, .28),
                                  (1, .28, .27), (2, .28, .26)]:
            with self.subTest(trim=trim):
                r = armed(35 if trim < 0 else 55)
                start = r.time.now
                events = []
                for port, motor in r.by_port.items():
                    motor.set_effort.side_effect = lambda v, p=port: events.append((p, v, r.time.now))
                r.by_port[3].get_position_counts.side_effect = [0, 19]
                r.by_port[2].get_position_counts.side_effect = [0, 23]
                after = [.32, .39, r.row[2], True, False]
                r.sample.side_effect = [r.row, after]
                self.assertEqual(pulse(r, trim), [r.row, after, [19, 23]])
                stop = events[-1][2]
                self.assertEqual(events, [(3, left, start), (2, right, start),
                                          (3, 0, stop), (2, 0, stop)])
                self.assertTrue(100 <= stop - start < 103)
                self.assertEqual(r.time.now - stop, 160)
                self.assertEqual(r.get_motor.call_args_list, [call(3), call(2)])
                r.get_servo.assert_not_called()
                with self.assertRaises(RuntimeError):
                    pulse(r, trim)
                self.assertEqual(len(events), 4)

    def test_trim_requires_strict_bounded_integer(self):
        for trim in (-3, 3, False, True, 0., 1., -1.5, "1", None):
            with self.subTest(trim=trim):
                self.assert_rejected(armed(), trim)

    def test_nonzero_trim_requires_prepared_forward_only(self):
        for trim in (-1, 1):
            with self.subTest(trim=trim):
                r = armed(prepare=False)
                self.assert_rejected(r, trim)
                r.no_outputs()
                for action in ("left", "right", "stop"):
                    self.assert_rejected(armed(), trim, action=action)
                self.assert_rejected(armed(20), trim, action="signal", port=1, degrees=90)
                self.assert_rejected(armed(), trim, port=1)
                self.assert_rejected(armed(), trim, degrees=90)
                r = armed()
                r.env["wheel_counts"] = lambda: [0, 0]
                self.assert_rejected(r, trim, expected_counts=[0, 0])

    def test_both_readings_must_be_inside_trim_window(self):
        for prior, current in [(34.9, 35), (35, 34.9), (55.1, 55), (55, 55.1)]:
            with self.subTest(prior=prior, current=current):
                r = armed(prior)
                r.sample.return_value = [.3, .4, current, True, False]
                self.assert_rejected(r, 1)

    def test_stale_permission_and_encoder_drift_still_block_effort(self):
        r = armed()
        r.time.now += 400
        self.assert_rejected(r, -2)
        for motor in (3, 2):
            with self.subTest(motor=motor):
                r = armed()
                r.by_port[motor].get_position_counts.return_value = 1
                self.assert_rejected(r, 2)

    def test_abort_or_driver_fault_attempts_both_stops(self):
        for reason in ("switch", "USER", "right drive", "left stop"):
            with self.subTest(reason=reason):
                r = armed()
                cutoff = r.time.now + 50
                if reason == "switch":
                    r.board.are_motors_powered.side_effect = lambda: r.time.now < cutoff
                elif reason == "USER":
                    r.board.is_button_pressed.side_effect = lambda: r.time.now >= cutoff
                elif reason == "right drive":
                    r.by_port[2].set_effort.side_effect = [OSError(), None]
                else:
                    r.by_port[3].set_effort.side_effect = [None, OSError()]
                with self.assertRaises(RuntimeError if reason in ("switch", "USER") else OSError):
                    pulse(r, 2)
                r.stopped()
                self.assertIsNone(r.env["armed_time"])
                self.assertIsNone(r.env["prepared_wheels"])
                if reason in ("switch", "USER"):
                    self.assertTrue(0 <= r.time.now - cutoff < 3)
