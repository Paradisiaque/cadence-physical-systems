"""Execute the supervised roaming extension on a virtual XRP and virtual clock."""
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase
from unittest.mock import call

from test_survey_board import board


PROGRAM = compile(Path(__file__).with_name("roam_board.py").read_text(), "roam_board.py", "exec")


class Session:
    def __init__(self, rig):
        self.rig, self.env, self.seq = rig, rig.env, 0
        self.baseline = self.env["prepare_survey"]()

    def start(self):
        self.rig.user_at = self.rig.time.now
        self.initial = self.env["begin_roam"](self.baseline)
        self.origin = self.initial[3]

    def poll(self, delay=200):
        self.rig.time.sleep_ms(delay)
        self.seq += 1
        return self.env["roam_poll"](self.seq)

    def until(self, elapsed):
        target = self.origin + elapsed
        while self.rig.time.now < target:
            self.poll(min(200, target-self.rig.time.now))

    def readings(self, *echoes, delay=200):
        for cm in echoes:
            self.rig.cm = cm
            self.poll(delay)

    def step(self, action="forward"):
        return self.env["roam_step"](self.seq, action)

    def writes(self):
        return [(m.set_speed.call_count, m.set_effort.call_count) for m in self.rig.motors]


@contextmanager
def roam(*, started=True):
    with board(started=False) as r:
        def advance(ms):
            r.time.now += ms
            if r.time.now > 45000:
                raise AssertionError("Unbounded wait in virtual roaming session")

        r.time.sleep_ms = advance
        r.cm = 56.
        r.increments = [16, 16]
        exec(PROGRAM, r.env)
        session = Session(r)
        if started:
            session.start()
        yield session


class RoamBoardTests(TestCase):
    def assert_drives(self, s, left=0, right=0):
        for motor, count in zip(s.rig.motors, (left, right)):
            motor.set_speed.assert_called_once_with(0)
            efforts = motor.set_effort.call_args_list
            self.assertEqual([v for v in efforts if v != call(0)], [call(.28)] * count)
            self.assertEqual(efforts[-1], call(0))
        s.rig.servo.set_angle.assert_not_called()

    def assert_revoked(self, s):
        with self.assertRaises(RuntimeError):
            s.poll()
        with self.assertRaises(RuntimeError):
            s.step()

    def assert_refused(self, s, action="forward"):
        with self.assertRaises(RuntimeError):
            s.step(action)
        self.assert_revoked(s)

    def assert_idle(self, s, action, reason):
        writes = s.writes()
        r = s.rig
        frame = [[r.left, r.right, r.cm, True, False], r.yaw, r.counts[:], r.time.now]
        self.assertEqual(s.step(action), [frame, None, [0, 0], 0, reason])
        self.assertEqual(s.writes(), writes)
        self.assertEqual(r.counts, frame[2])

    def test_start_needs_user_stillness_and_no_legacy_ticket(self):
        for fault in ("missing USER", "encoder", "power"):
            with self.subTest(fault=fault), roam(started=False) as s:
                if fault == "encoder":
                    s.rig.counts[1] += 1
                elif fault == "power":
                    s.rig.powered = False
                with self.assertRaises(RuntimeError):
                    if fault == "missing USER":
                        s.env["begin_roam"](s.baseline)
                    else:
                        s.start()
                self.assertIsNone(s.env["_permit"])
                self.assert_revoked(s)
                self.assert_drives(s)
        with roam() as s:
            self.assertEqual(s.initial[:3], [[.55, .6, 56., True, False], 360., [0, 0]])
            self.assertIsNone(s.env["_permit"])
            with self.assertRaises(RuntimeError):
                s.rig.step()
            self.assert_drives(s)

    def test_both_forward_wheels_signed_turns_then_stop_without_drive(self):
        with roam() as s:
            for i, (action, delta, yaw) in enumerate((
                    ("forward", [16, 16], 0.), ("left", [0, 16], 3.), ("right", [16, 0], -3.))):
                s.until(3000 + i*900)
                before, after, counts, drive_ms, reason = s.step(action)
                self.assertEqual(before[3]-s.origin, 3000 + i*900)
                self.assertGreaterEqual(after[3]-before[3], drive_ms+160)
                self.assertEqual(after[1]-before[1], yaw)
                self.assertEqual((counts, drive_ms, reason), (delta, 100, "pulse"))
                self.assert_drives(s, *[(1, 1), (1, 2), (2, 2)][i])
            s.until(5700)
            self.assert_idle(s, "stop", "stop")
            self.assert_drives(s, 2, 2)

    def test_mixed_echoes_use_minimum_of_only_last_three(self):
        for recent, final, allowed in (
            ([92., 56., 92.], 56., True), ([56., 92., 56.], 92., True),
            ([56., 92., 92.], 53., True), ([92., 56., 92.], 52.99, False),
            ([56., 92., 92., 92.], 56., False), ([92., 92., 92.], 100., True),
        ):
            with self.subTest(recent=recent, final=final), roam() as s:
                s.until(3000)
                s.readings(*recent)
                s.rig.cm = final
                if allowed:
                    self.assertEqual(s.step()[2:], [[16, 16], 100, "pulse"])
                else:
                    self.assert_idle(s, "forward", "hold")
                self.assert_drives(s, int(allowed), int(allowed))

    def test_forward_threshold_veto_and_turn_clearance(self):
        for cm, action, result in ((45., "forward", "pulse"), (44.99, "forward", "hold"),
                                   (40.01, "forward", "hold"), (40.01, "left", "pulse"),
                                   (44.99, "right", "pulse"), (40.01, "stop", "stop")):
            with self.subTest(cm=cm, action=action), roam() as s:
                s.until(3000)
                s.readings(cm, cm, cm)
                if result == "pulse":
                    self.assertEqual(s.step(action)[-1], "pulse")
                    self.assert_drives(s, int(action != "left"), int(action != "right"))
                else:
                    self.assert_idle(s, action, result)
                    self.assert_drives(s)
        for action in ("left", "right"):
            with self.subTest(action=action), roam() as s:
                s.until(3000)
                s.rig.cm = 52.99
                self.assert_idle(s, action, "hold")
                self.assert_drives(s)

    def test_three_new_polls_required_after_pulse_hold_or_stop(self):
        for first in ("left", "hold", "stop"):
            for polls in (0, 2, 3):
                with self.subTest(first=first, polls=polls), roam() as s:
                    s.until(3000)
                    if first == "left":
                        self.assertEqual(s.step(first)[-1], "pulse")
                    elif first == "stop":
                        self.assert_idle(s, first, "stop")
                    else:
                        s.rig.cm = 51.
                        self.assert_idle(s, "forward", "hold")
                    s.readings(*([56.] * polls), delay=500)
                    if polls == 3:
                        self.assertEqual(s.step()[-1], "pulse")
                    else:
                        self.assert_refused(s)
                    self.assert_drives(s, int(polls == 3), int(polls == 3)+int(first == "left"))

    def test_invalid_echo_cannot_be_replaced_with_hold_or_stop(self):
        for cm in (40., 39.99, 100.01, None, float("nan")):
            for phase in ("initial", "poll", "forward", "stop", "after"):
                with self.subTest(cm=cm, phase=phase), roam(started=False) as s:
                    if phase == "initial":
                        s.rig.cm = cm
                        with self.assertRaises(RuntimeError):
                            s.start()
                    else:
                        s.start()
                        s.until(3000)
                        if phase == "after":
                            s.rig.at(150, lambda: setattr(s.rig, "cm", cm))
                            self.assertNotIn(s.step()[-1], ("pulse", "stop", "hold"))
                        else:
                            s.rig.cm = cm
                            with self.assertRaises(RuntimeError):
                                if phase == "poll":
                                    s.poll()
                                else:
                                    s.step(phase)
                    self.assert_revoked(s)
                    self.assert_drives(s, int(phase == "after"), int(phase == "after"))

    def test_floor_imu_power_and_unrequested_movement_abort(self):
        for field, value in (("left", .4758), ("right", .682), ("left", .61), ("powered", False),
                             ("counts", [1, 0]), ("yaw", 360.61), ("yaw", float("nan"))):
            for phase in ("poll", "step"):
                with self.subTest(field=field, value=value, phase=phase), roam() as s:
                    s.until(3000)
                    setattr(s.rig, field, value)
                    with self.assertRaises(RuntimeError):
                        getattr(s, phase)()
                    self.assert_revoked(s)
                    self.assert_drives(s)
        with roam() as s:
            s.until(3000)
            s.rig.imu.get_acc_rates.return_value = (0, 155, 1000)
            self.assert_refused(s)
            self.assert_drives(s)

    def test_early_late_spacing_and_expiry(self):
        for when in (2999, 28999, 29000):
            with self.subTest(when=when), roam() as s:
                s.until(when)
                if when == 28999:
                    self.assertEqual(s.step()[-1], "pulse")
                else:
                    self.assert_refused(s)
                self.assert_drives(s, int(when == 28999), int(when == 28999))
        with roam() as s:
            s.until(3000)
            s.step()
            s.until(3899)
            self.assert_refused(s)
            self.assert_drives(s, 1, 1)
        with roam() as s:
            s.until(29999)
            with self.assertRaises(RuntimeError):
                s.poll(1)
            self.assert_revoked(s)
            self.assert_drives(s)

    def test_starting_clearance_and_initial_three_polls(self):
        for cm in (49.99, 50., 100.):
            with self.subTest(cm=cm), roam(started=False) as s:
                s.rig.cm = cm
                if cm < 50:
                    with self.assertRaises(RuntimeError):
                        s.start()
                    self.assert_revoked(s)
                else:
                    s.start()
                    self.assertEqual(s.initial[0][2], cm)
                    s.poll(1400)
                    s.poll(1400)
                    s.rig.time.sleep_ms(200)
                    self.assert_refused(s)
                self.assert_drives(s)

    def test_forward_veto_uses_every_recent_poll_even_when_final_echo_is_distant(self):
        for i in range(3):
            with self.subTest(i=i), roam() as s:
                recent = [56., 92., 56.]
                recent[i] = 44.99
                s.readings(*recent, delay=1000)
                s.rig.cm = 56.
                self.assert_idle(s, "forward", "hold")
                self.assert_drives(s)

    def test_stop_takes_priority_over_a_range_veto(self):
        with roam() as s:
            s.readings(92., 92., 92., delay=1000)
            s.rig.cm = 41.
            self.assert_idle(s, "stop", "stop")
            self.assert_drives(s)

    def test_fan_boundary_outward_forward_stop_and_inward_on_both_sides(self):
        for outward, inward, sign in (("left", "right", 1), ("right", "left", -1)):
            with self.subTest(outward=outward), roam() as s:
                for i in range(5):
                    s.until(3000+900*i)
                    self.assertEqual(s.step(outward)[-1], "pulse")
                self.assertEqual(s.rig.yaw, 360 + sign*15)
                for i, action in enumerate((outward, "forward", "stop")):
                    s.until(7500+900*i)
                    self.assert_idle(s, action, "stop" if action == "stop" else "hold")
                s.until(10200)
                self.assertEqual(s.step(inward)[-1], "pulse")
                self.assertEqual(s.rig.yaw, 360 + sign*12)
                s.until(11100)
                self.assertEqual(s.step("forward")[-1], "pulse")
                self.assert_drives(s, *((2, 6) if sign == 1 else (6, 2)))

    def test_stopped_drift_and_post_drive_fan_cutoff(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign), roam() as s:
                for _ in range(40):
                    s.rig.yaw += sign*.5
                    s.poll()
                self.assert_idle(s, "stop", "stop")
                s.rig.yaw += sign*.01
                with self.assertRaises(RuntimeError):
                    s.poll()
                self.assert_revoked(s)
                self.assert_drives(s)
        with roam() as s:
            for _ in range(24):
                s.rig.yaw += .5
                s.poll()
            s.rig.turn[1] = 8.
            # A turn ending exactly on the fan boundary is permitted.
            self.assertEqual(s.step("left")[-1], "pulse")
            self.assertEqual(s.rig.yaw, 380.)
            s.until(5800)
            self.assert_idle(s, "forward", "hold")
            self.assert_drives(s, 0, 1)
        with roam() as s:
            for _ in range(4):
                s.rig.yaw += .5
                s.poll()
            s.until(3000)
            s.rig.turn[1] = 8.1
            self.assertEqual(s.step("left")[-1], "motion limit")
            self.assert_revoked(s)
            self.assert_drives(s, 0, 1)

    def test_total_decision_limit_includes_stops_and_holds(self):
        with roam() as s:
            for i in range(22):
                s.rig.cm = 56.
                s.until(3000+900*i)
                if i == 0:
                    self.assert_idle(s, "stop", "stop")
                elif i == 1:
                    s.rig.cm = 52.
                    self.assert_idle(s, "forward", "hold")
                else:
                    self.assertEqual(s.step()[-1], "pulse")
            s.until(22800)
            self.assert_refused(s)
            self.assert_drives(s, 20, 20)

    def test_exact_reserve_allows_one_more_then_blocks_before_either_wheel(self):
        with roam() as s:
            s.rig.increments = [45, 45]
            for i in range(10):
                s.until(3000+900*i)
                self.assertEqual(sum(s.rig.counts), 90*i)
                self.assertEqual(s.step()[2:], [[45, 45], 100, "pulse"])
            self.assertEqual(s.rig.counts, [450, 450])
            s.until(12000)
            self.assert_refused(s)
            self.assert_drives(s, 10, 10)

    def test_wrong_actions_sequences_and_duplicates_never_replay(self):
        for seq, action in ((15, "reverse"), (15, "signal"), (15, "Forward"), (15, None),
                            (14, "left"), (16, "right"), (15., "forward"), (True, "stop")):
            with self.subTest(seq=seq, action=action), roam() as s:
                s.until(3000)
                with self.assertRaises(RuntimeError):
                    s.env["roam_step"](seq, action)
                self.assert_revoked(s)
                self.assert_drives(s)
        for seq in (0, 1, 3, 2., True):
            with self.subTest(seq=seq), roam() as s:
                s.poll()
                with self.assertRaises(RuntimeError):
                    s.env["roam_poll"](seq)
                self.assert_revoked(s)
                self.assert_drives(s)
        with roam() as s:
            s.until(3000)
            s.step()
            self.assert_refused(s)
            self.assert_drives(s, 1, 1)

    def test_freshness_checked_on_both_sides_of_sensor_read(self):
        for delay, cost, operation in ((1500, 0, "poll"), (1499, 1, "poll"),
                                       (400, 0, "step"), (399, 201, "step")):
            with self.subTest(delay=delay, cost=cost, operation=operation), roam() as s:
                s.until(3000)
                read = s.env["sample"]
                s.env["sample"] = lambda: s.rig.time.sleep_ms(cost) or read()
                s.rig.time.sleep_ms(delay)
                with self.assertRaises(RuntimeError):
                    if operation == "step":
                        s.step()
                    else:
                        s.poll(0)
                self.assert_revoked(s)
                self.assert_drives(s)

    def test_drive_failure_zeros_both_and_disallows_retry(self):
        for inc, reason in (([0, 16], "forward unverified"), ([16, 0], "forward unverified"),
                            ([3, 29], "forward unverified"), ([55, 16], "motion limit"),
                            ([16, -4], "motion limit")):
            with self.subTest(increments=inc), roam() as s:
                s.rig.increments = inc
                s.until(3000)
                self.assertEqual(s.step()[-1], reason)
                self.assert_revoked(s)
                self.assert_drives(s, 1, 1)

    def test_user_power_or_link_loss_before_during_and_after_drive(self):
        for fault in ("user", "power", "link"):
            for delay in (0, 48, 150):
                with self.subTest(fault=fault, delay=delay), roam() as s:
                    s.until(3000)
                    r = s.rig
                    interrupt = {"user": r.pin.tap, "power": lambda: setattr(r, "powered", False),
                                 "link": r.clients.clear}[fault]
                    if delay:
                        r.at(delay, interrupt)
                    else:
                        interrupt()
                    start = r.time.now
                    with self.assertRaises(RuntimeError):
                        s.step()
                    self.assertLess(r.time.now-start, delay+4)
                    self.assert_revoked(s)
                    self.assert_drives(s, int(delay > 0), int(delay > 0))

    def test_finish_clears_user_handler_and_unspent_decision(self):
        with roam() as s:
            s.until(3000)
            s.env["finish_survey"]()
            self.assertIsNone(s.rig.pin.handler)
            self.assert_refused(s)
            self.assert_drives(s)
