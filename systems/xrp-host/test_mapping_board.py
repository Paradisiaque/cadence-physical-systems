"""Offline checks of the 60-second survey, including the rolling sonar gate."""
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase
from unittest.mock import call

from test_study_board import study


PROGRAM = compile(Path(__file__).with_name("mapping_board.py").read_text(), "mapping_board.py", "exec")


class Session:
    def __init__(self, setup):
        self.rig, self.env = setup.rig, setup.env
        self.seq, self.baseline = 0, setup.baseline

    def start(self):
        self.rig.user_at = self.rig.time.now
        self.initial = self.env["begin_mapping"](self.baseline)
        self.origin = self.initial[3]

    def poll(self, delay=500):
        self.rig.time.sleep_ms(delay)
        self.seq += 1
        return self.env["mapping_poll"](self.seq)

    def until(self, elapsed):
        target = self.origin + elapsed
        while self.rig.time.now < target:
            self.poll(min(500, target-self.rig.time.now))

    def readings(self, echoes, delay=500):
        for cm in echoes:
            self.rig.cm = cm
            self.poll(delay)

    def pulse(self, action="left"):
        return self.env["mapping_pulse"](self.seq, action)

    def writes(self):
        return [(m.set_speed.call_count, m.set_effort.call_count) for m in self.rig.motors]


@contextmanager
def mapping(*, started=True):
    # study() loads survey_board.py and study_board.py on the virtual XRP.
    with study(started=False) as setup:
        exec(PROGRAM, setup.env)
        s = Session(setup)
        if started:
            s.start()
        yield s


class MappingBoardTests(TestCase):
    def assert_drives(self, s, left=0, right=0):
        for motor, count in zip(s.rig.motors, (left, right)):
            motor.set_speed.assert_called_once_with(0)
            calls = motor.set_effort.call_args_list
            self.assertEqual([v for v in calls if v != call(0)], [call(.28)] * count)
            self.assertEqual(calls[-1], call(0))
        s.rig.servo.set_angle.assert_not_called()

    def assert_revoked(self, s):
        with self.assertRaises(RuntimeError):
            s.poll()
        with self.assertRaises(RuntimeError):
            s.pulse()

    def assert_refused(self, s, action="left"):
        with self.assertRaises(RuntimeError):
            s.pulse(action)
        self.assert_revoked(s)

    def assert_hold(self, s, cm):
        writes = s.writes()
        s.rig.cm = cm
        before, after, counts, duration, reason = s.pulse()
        self.assertEqual(before, [[.55, .60, cm, True, False], s.rig.yaw, s.rig.counts, s.rig.time.now])
        self.assertEqual([after, counts, duration, reason], [None, [0, 0], 0, "range hold"])
        self.assertEqual(s.writes(), writes)

    def test_after_turn_outlier_does_not_pin_next_six_polls(self):
        with mapping() as s:
            s.until(4000)
            s.rig.at(150, lambda: setattr(s.rig, "cm", 92.))
            first = s.pulse()
            self.assertEqual(first[-1], "pulse")
            self.assertEqual(first[1][0][2], 92.)
            s.readings([56.] * 6, delay=600)
            second = s.pulse("right")
            self.assertEqual(second[0][0][2], 56.)
            self.assertEqual(second[2:], [[16, 0], 100, "pulse"])
            self.assert_drives(s, 1, 1)

    def test_rolling_window_requires_six_polls_and_checks_full_spread(self):
        for echoes in ([60.] * 5, [56., 57., 58., 59., 59.01, 58.], [92.] + [56.] * 5,
                       [56., 59., 56., 59., 55.99, 57.]):
            with self.subTest(echoes=echoes), mapping() as s:
                s.readings(echoes, delay=800)
                self.assert_refused(s)
                self.assert_drives(s)
        with mapping() as s:
            s.readings([92., 56., 57., 59., 56., 58., 57.], delay=600)
            s.rig.cm = 59.
            self.assertEqual(s.pulse()[-1], "pulse")
            self.assert_drives(s, 0, 1)

    def test_seventh_echo_checks_both_extrema_and_consumes_permission_without_writes(self):
        for final in (55.99, 59.01, 92.):
            with self.subTest(final=final), mapping() as s:
                s.readings([56., 59., 57., 58., 57., 58.], delay=700)
                self.assert_hold(s, final)
                self.assert_refused(s)
                self.assert_drives(s)

    def test_hold_requires_an_entirely_new_six_poll_window(self):
        for polls in (5, 6):
            with self.subTest(polls=polls), mapping() as s:
                s.until(4000)
                self.assert_hold(s, 92.)
                s.readings([60.] * polls, delay=800)
                if polls == 5:
                    self.assert_refused(s)
                else:
                    self.assertEqual(s.pulse()[-1], "pulse")
                self.assert_drives(s, 0, int(polls == 6))

    def test_invalid_clearance_aborts_at_start_poll_final_check_or_after_motion(self):
        for stage in ("start", "poll", "final", "after"):
            with self.subTest(stage=stage), mapping(started=False) as s:
                if stage == "start":
                    s.rig.cm = 49.99
                    with self.assertRaises(RuntimeError):
                        s.start()
                else:
                    s.start()
                    s.until(4000)
                    if stage == "after":
                        s.rig.at(150, lambda: setattr(s.rig, "cm", 49.99))
                        self.assertEqual(s.pulse()[-1], "mapping limit")
                    else:
                        s.rig.cm = 49.99
                        with self.assertRaises(RuntimeError):
                            s.poll() if stage == "poll" else s.pulse()
                self.assert_revoked(s)
                self.assert_drives(s, 0, int(stage == "after"))

    def test_invalid_scene_overrides_range_hold(self):
        for field, value in (("cm", 100.01), ("cm", None), ("cm", float("nan")),
                             ("left", .47), ("left", .61), ("right", .69), ("powered", False),
                             ("counts", [1, 0]), ("yaw", 360.61), ("yaw", float("nan"))):
            with self.subTest(field=field, value=value), mapping() as s:
                s.until(4000)
                s.rig.cm = 92.
                setattr(s.rig, field, value)
                self.assert_refused(s)
                self.assert_drives(s)

    def test_twelve_turns_with_coasting_and_spacing_then_no_thirteenth(self):
        with mapping() as s:
            self.assertIsNone(s.env["_permit"])
            self.assertIsNone(s.env["_study"])
            for i in range(12):
                s.until(4000+i*3700)
                before, after, counts, duration, reason = s.pulse("right" if i % 2 else "left")
                self.assertEqual(before[3]-s.origin, 4000+i*3700)
                self.assertGreaterEqual(after[3]-before[3], 260)
                self.assertEqual(after[1]-before[1], -3. if i % 2 else 3.)
                self.assertEqual(counts, [16, 0] if i % 2 else [0, 16])
                self.assertEqual((duration, reason), (100, "pulse"))
                self.assert_drives(s, (i+1)//2, (i+2)//2)
            s.until(50000)
            self.assert_refused(s)
            self.assert_drives(s, 6, 6)

    def test_early_late_too_frequent_and_expired(self):
        for when in (3999, 58999, 59000):
            with self.subTest(when=when), mapping() as s:
                s.until(when)
                if when == 58999:
                    self.assertEqual(s.pulse()[-1], "pulse")
                else:
                    self.assert_refused(s)
                self.assert_drives(s, 0, int(when == 58999))
        with mapping() as s:
            s.until(4000)
            s.pulse()
            s.until(7699)
            self.assert_refused(s, "right")
            self.assert_drives(s, 0, 1)
        with mapping() as s:
            s.until(59999)
            with self.assertRaises(RuntimeError):
                s.poll(1)
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_stale_poll_replayed_decision_and_invalid_sequence_types(self):
        for index in (0, 1, 3, 2., True):
            with self.subTest(index=index), mapping() as s:
                s.poll()
                with self.assertRaises(RuntimeError):
                    s.env["mapping_poll"](index)
                self.assert_revoked(s)
                self.assert_drives(s)
        for index in (7, 9, 8., False):
            with self.subTest(index=index), mapping() as s:
                s.until(4000)
                with self.assertRaises(RuntimeError):
                    s.env["mapping_pulse"](index, "left")
                self.assert_revoked(s)
                self.assert_drives(s)
        with mapping() as s:
            s.until(4000)
            s.pulse()
            self.assert_refused(s)
            self.assert_drives(s, 0, 1)

    def test_stale_decisions_late_observations_and_slow_final_echo(self):
        for failure in ("missed", "delayed poll", "stale", "slow"):
            with self.subTest(failure=failure), mapping() as s:
                s.until(4000)
                if failure in ("slow", "delayed poll"):
                    read = s.env["sample"]
                    s.env["sample"] = lambda: s.rig.time.sleep_ms(600) or read()
                if failure in ("missed", "delayed poll"):
                    with self.assertRaises(RuntimeError):
                        s.poll(1500 if failure == "missed" else 900)
                    self.assert_revoked(s)
                else:
                    if failure == "stale":
                        s.rig.time.sleep_ms(400)
                    self.assert_refused(s)
                self.assert_drives(s)

    def test_count_reserve_and_inward_only_when_outside_four_degrees(self):
        with mapping() as s:
            s.rig.increments = [30, 30]
            for i in range(10):
                s.until(4000+i*4000)
                s.pulse("right" if i % 2 else "left")
            s.until(44000)
            self.assert_refused(s)
            self.assert_drives(s, 5, 5)
        for action in ("left", "right"):
            with self.subTest(action=action), mapping() as s:
                s.until(4000)
                s.pulse()
                s.until(8000)
                s.pulse()
                self.assertEqual(s.rig.yaw, 366.)
                s.until(12000)
                if action == "left":
                    self.assert_refused(s)
                else:
                    self.assertEqual(s.pulse(action)[-1], "pulse")
                self.assert_drives(s, int(action == "right"), 2)

    def test_other_actions_user_link_and_power_shutdown(self):
        for action in ("forward", "signal", "reverse", "stop"):
            with self.subTest(action=action), mapping() as s:
                s.until(4000)
                self.assert_refused(s, action)
                self.assert_drives(s)
        for failure in ("link", "user", "power"):
            for delay in (0, 48, 150):
                with self.subTest(failure=failure, delay=delay), mapping() as s:
                    s.until(4000)
                    r = s.rig
                    event = {"link": r.clients.clear, "user": r.pin.tap,
                             "power": lambda: setattr(r, "powered", False)}[failure]
                    if delay:
                        r.at(delay, event)
                    else:
                        event()
                    self.assert_refused(s)
                    self.assert_drives(s, 0, int(bool(delay)))
        with mapping() as s:
            s.until(4000)
            s.env["finish_survey"]()
            self.assertIsNone(s.rig.pin.handler)
            self.assert_refused(s)
            self.assert_drives(s)
