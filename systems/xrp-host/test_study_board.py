"""Run the supervised study's MicroPython in memory on a five-minute virtual clock."""
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase
from unittest.mock import call

from test_survey_board import board


PROGRAM = compile(Path(__file__).with_name("study_board.py").read_text(), "study_board.py", "exec")


class Session:
    def __init__(self, rig):
        self.rig, self.seq = rig, 0
        self.env = rig.env
        self.baseline = self.env["prepare_survey"]()

    def start(self):
        self.rig.user_at = self.rig.time.now
        self.initial = self.env["begin_study"](self.baseline)
        self.origin = self.initial[3]

    def poll(self, delay=500):
        self.rig.time.sleep_ms(delay)
        self.seq += 1
        return self.env["study_poll"](self.seq)

    def until(self, elapsed):
        target = self.origin + elapsed
        while self.rig.time.now < target:
            self.poll(min(1000, target-self.rig.time.now))

    def pulse(self, action="left"):
        return self.env["study_pulse"](self.seq, action)


@contextmanager
def study(*, started=True):
    with board(started=False) as r:
        def advance(ms):
            r.time.now += ms
            if r.time.now > 315000:
                raise AssertionError("Unbounded wait in simulated study")
        r.time.sleep_ms = advance
        r.cm = 60.
        r.increments = [16, 16]
        exec(PROGRAM, r.env)
        session = Session(r)
        if started:
            session.start()
        yield session


class StudyBoardTests(TestCase):
    def assert_drives(self, s, left=0, right=0):
        for motor, count in zip(s.rig.motors, (left, right)):
            requests = motor.set_effort.call_args_list
            self.assertEqual([v for v in requests if v != call(0)], [call(.28)] * count)
            motor.set_effort.assert_called_with(0)
        s.rig.servo.set_angle.assert_not_called()

    def assert_revoked(self, s):
        with self.assertRaises(RuntimeError):
            s.poll()
        with self.assertRaises(RuntimeError):
            s.pulse()

    def test_five_minutes_of_observations_do_not_imply_permission_to_pulse(self):
        with study() as s:
            self.assertGreaterEqual(s.origin, 1125)
            self.assertEqual(s.initial[:3], [[.55, .60, 60., True, False], 360., [0, 0]])
            self.assertIsNone(s.env["_permit"])
            first = s.poll()
            self.assertEqual(first[3], s.origin + 500)
            s.until(299900)
            with self.assertRaises(RuntimeError):
                s.poll(100)
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_twelve_pulses_including_zero_and_coast_then_no_thirteenth(self):
        with study() as s:
            for i in range(12):
                s.until(8000 + i*24000)
                before, after, counts, duration, reason = s.pulse("right" if i % 2 else "left")
                self.assertEqual(counts, [16, 0] if i % 2 else [0, 16])
                self.assertEqual(after[1]-before[1], -3. if i % 2 else 3.)
                self.assertEqual((duration, reason), (100, "pulse"))
                self.assertGreaterEqual(after[3]-before[3], duration+160)
                self.assert_drives(s, (i+1)//2, (i+2)//2)
            s.until(296000)
            with self.assertRaises(RuntimeError):
                s.pulse()
            self.assert_revoked(s)
            self.assert_drives(s, 6, 6)

    def test_counts_reserve_blocks_next_pulse_before_session_limit(self):
        with study() as s:
            s.rig.increments = [30, 30]
            for i in range(10):
                s.until(8000 + i*24000)
                self.assertEqual(s.pulse("right" if i % 2 else "left")[-1], "pulse")
            self.assertEqual(s.rig.counts, [150, 150])
            s.until(248000)
            with self.assertRaises(RuntimeError):
                s.pulse()
            self.assert_revoked(s)
            self.assert_drives(s, 5, 5)

    def test_refuse_early_late_and_too_frequent_requests(self):
        for elapsed in (7999, 299000):
            with self.subTest(elapsed=elapsed), study() as s:
                s.until(elapsed)
                with self.assertRaises(RuntimeError):
                    s.pulse()
                self.assert_revoked(s)
                self.assert_drives(s)
        with study() as s:
            s.until(8000)
            s.pulse()
            s.until(30999)
            with self.assertRaises(RuntimeError):
                s.pulse("right")
            self.assert_revoked(s)
            self.assert_drives(s, 0, 1)

    def test_no_forward_servo_wrong_sequence_or_other_action(self):
        for index, action in ((8, "forward"), (8, "signal"), (8, "reverse"), (8, "stop"),
                              (7, "left"), (9, "right"), (8., "left"), (False, "left")):
            with self.subTest(index=index, action=action), study() as s:
                s.until(8000)
                with self.assertRaises(RuntimeError):
                    s.env["study_pulse"](index, action)
                self.assert_revoked(s)
                self.assert_drives(s)

    def test_consumed_poll_cannot_move_twice(self):
        with study() as s:
            s.until(8000)
            s.pulse()
            with self.assertRaises(RuntimeError):
                s.pulse()
            self.assert_revoked(s)
            self.assert_drives(s, 0, 1)

    def test_timing_boundaries_before_and_after_sensor_reads(self):
        with study() as s:
            s.poll(1499)
            s.until(8000)
            s.pulse()
            s.until(31000)
            s.pulse("right")
            s.until(298600)
            s.rig.time.sleep_ms(399)
            self.assertEqual(s.pulse()[-1], "pulse")
            self.assert_drives(s, 1, 2)
        with study() as s:
            read = s.env["sample"]
            s.env["sample"] = lambda: s.rig.time.sleep_ms(1000) or read()
            with self.assertRaises(RuntimeError):
                s.poll(500)
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_lost_poll_out_of_order_or_replayed_observation(self):
        for seq in (0, 1, 3, 2., True):
            with self.subTest(seq=seq), study() as s:
                s.poll()
                with self.assertRaises(RuntimeError):
                    s.env["study_poll"](seq)
                self.assert_revoked(s)
                self.assert_drives(s)
        with study() as s:
            with self.assertRaises(RuntimeError):
                s.poll(1501)
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_stale_reply_or_slow_final_sample_blocks_both_drivers(self):
        for slow in (False, True):
            with self.subTest(slow=slow), study() as s:
                s.until(8000)
                if slow:
                    read = s.env["sample"]
                    s.env["sample"] = lambda: s.rig.time.sleep_ms(600) or read()
                else:
                    s.rig.time.sleep_ms(400)
                with self.assertRaises(RuntimeError):
                    s.pulse()
                self.assert_revoked(s)
                self.assert_drives(s)

    def test_setup_requires_stillness_and_fresh_user_press(self):
        with study(started=False) as s:
            with self.assertRaises(RuntimeError):
                s.env["begin_study"](s.baseline)
            self.assert_drives(s)
        with study(started=False) as s:
            s.rig.counts[1] += 1
            with self.assertRaises(RuntimeError):
                s.start()
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_initial_clearance_and_no_legacy_motion_ticket(self):
        with study(started=False) as s:
            s.rig.cm = 49.99
            with self.assertRaises(RuntimeError):
                s.start()
            with self.assertRaises(RuntimeError):
                s.rig.step()
            self.assert_revoked(s)
            self.assert_drives(s)
        for cm in (50., 100.):
            with self.subTest(cm=cm), study(started=False) as s:
                s.rig.cm = cm
                s.start()
                self.assertIsNone(s.env["_permit"])
                s.until(8000)
                self.assertEqual(s.pulse()[-1], "pulse")
                self.assert_drives(s, 0, 1)

    def test_small_stationary_yaw_changes_cannot_accumulate_past_fan(self):
        with study() as s:
            for _ in range(24):
                s.rig.yaw += .5
                s.poll()
            s.rig.yaw += .01
            with self.assertRaises(RuntimeError):
                s.poll()
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_failed_motion_check_prevents_subsequent_polls_or_pulses(self):
        for failure, reason in (("count", "motion limit"), ("turn", "turn unverified"),
                                ("range", "study limit"), ("missing", "time or range")):
            with self.subTest(failure=failure), study() as s:
                s.until(8000)
                if failure == "count":
                    s.rig.increments[1] = 55
                elif failure == "turn":
                    s.rig.turn[1] = -.5
                else:
                    cm = None if failure == "missing" else 49.99
                    s.rig.at(150, lambda: setattr(s.rig, "cm", cm))
                self.assertEqual(s.pulse()[-1], reason)
                self.assert_revoked(s)
                self.assert_drives(s, 0, 1)

    def test_floor_imu_range_and_encoder_guards(self):
        for field, value in (("cm", 49.99), ("cm", 100.01), ("cm", None), ("cm", float("nan")),
                             ("left", .47), ("right", .69), ("powered", False), ("counts", [0,1]),
                             ("yaw", 372.01), ("yaw", float("nan"))):
            with self.subTest(field=field, value=value), study() as s:
                s.until(8000)
                setattr(s.rig, field, value)
                with self.assertRaises(RuntimeError):
                    s.pulse()
                self.assert_revoked(s)
                self.assert_drives(s)

    def test_beyond_four_degrees_only_the_inward_turn_is_permitted(self):
        for outward in ("left", "right"):
            for reverse in (False, True):
                with self.subTest(outward=outward, reverse=reverse), study() as s:
                    s.until(8000)
                    s.pulse(outward)
                    s.until(32000)
                    s.pulse(outward)
                    self.assertEqual(abs(s.rig.yaw - 360.), 6.)
                    s.until(56000)
                    if reverse:
                        inward = "right" if outward == "left" else "left"
                        self.assertEqual(s.pulse(inward)[-1], "pulse")
                    else:
                        with self.assertRaises(RuntimeError):
                            s.pulse(outward)
                        self.assert_revoked(s)
                    self.assert_drives(s, 2 if outward == "right" else int(reverse),
                                       2 if outward == "left" else int(reverse))

    def test_link_power_or_user_cancellation_between_or_during_pulses(self):
        for event in ("loss", "user", "power"):
            for delay in (0, 48, 150):
                with self.subTest(event=event, delay=delay), study() as s:
                    s.until(8000)
                    r = s.rig
                    interrupt = {"loss": r.clients.clear, "user": r.pin.tap,
                                 "power": lambda: setattr(r, "powered", False)}[event]
                    if delay:
                        r.at(delay, interrupt)
                    else:
                        interrupt()
                    start = r.time.now
                    with self.assertRaises(RuntimeError):
                        s.pulse()
                    self.assertLess(r.time.now - start, delay + 4)
                    self.assert_revoked(s)
                    self.assert_drives(s, 0, int(delay != 0))

    def test_finish_removes_user_handler_and_revokes_the_unspent_observation(self):
        with study() as s:
            s.until(8000)
            s.env["finish_survey"]()
            self.assertIsNone(s.rig.pin.handler)
            with self.assertRaises(RuntimeError):
                s.pulse()
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_echo_outlier_while_stopped_needs_six_new_matching_polls(self):
        for matches in (5, 6):
            with study() as s:
                s.until(8000)
                s.rig.cm = 94.
                self.assertEqual(s.poll()[0][2],94.)
                s.rig.cm = 60.
                for _ in range(matches):
                    s.poll()
                if matches == 5:
                    with self.assertRaises(RuntimeError):
                        s.pulse()
                    self.assert_revoked(s)
                    self.assert_drives(s)
                else:
                    self.assertEqual(s.pulse()[-1],"pulse")
                    self.assert_drives(s,0,1)

    def test_final_clearance_must_also_agree_with_rest_position(self):
        with study() as s:
            s.until(8000)
            s.rig.cm = 62.
            s.poll()
            s.rig.cm = 64.
            with self.assertRaises(RuntimeError):
                s.pulse()
            self.assert_drives(s)
