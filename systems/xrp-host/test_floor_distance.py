"""Run the attended 5 cm floor path on a clock-driven, in-memory USB rig."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase, mock
import json

import supervised
from pilot import DATA
from test_floor_trial import rows
from test_full_rig import USBRig


class DistanceRig(USBRig):
    """Integrate synthetic encoders from elapsed board time and applied effort."""

    def __init__(self):
        super().__init__(left=.511, right=.691, cm=43.)
        self.rates = [.30, .30]  # counts per ms at 28%
        self.efforts = [0, 0]
        self.travel = [0., 0.]
        self.coast = 0
        self.start = self.stop = None
        self.sonar = []
        self.echo_ms = 0
        self.tick = lambda elapsed: None
        # Nonzero absolute positions ensure the cutoff uses relative travel.
        for i, motor in enumerate(self.motors):
            motor.get_position_counts.side_effect = (
                lambda i=i: (320, -51)[i] + int(self.travel[i]))
        sleep = self.time.sleep_ms

        def advance(ms):
            sleep(ms)
            if any(self.efforts):
                for i, value in enumerate(self.efforts):
                    self.travel[i] += ms * self.rates[i] * value / .28
                self.tick(self.time.now - self.start)
            elif self.stop is not None and self.coast:
                self.travel = [x + self.coast for x in self.travel]
                self.coast = 0

        self.time.sleep_ms = advance

    def _effort(self, index, value):
        if value:
            if self.stop is not None or not self.powered or not .26 <= value <= .28:
                raise AssertionError("Repeated, unpowered or out-of-bounds drive")
            if self.start is None:
                self.start = self.time.now
        self.efforts[index] = value
        if self.start is not None and self.stop is None and not any(self.efforts):
            self.stop = self.time.now

    def _packet(self):
        if any(self.efforts):
            self.sonar.append(self.time.now - self.start)
            if self.echo_ms:
                self.time.sleep_ms(self.echo_ms)
        return super()._packet()


class FloorDistanceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA/"floor/trial-001.json").is_file():
            raise SkipTest("The first reviewed floor trial is unavailable.")
        root = Path(cls.enterClassContext(TemporaryDirectory()))
        journals = {"steps.jsonl", "approvals.jsonl", "movements.jsonl"}
        transient = ignore_patterns("action-view.json", "motion.lock", "launcher-status.txt")

        def ignore(directory, names):
            # Keep the stand journals intact. Only import reviewed trial 001
            # into the isolated floor fixture, even after later experiments.
            if Path(directory) == DATA/"floor":
                return journals | {n for n in names if n.startswith("trial-") and n != "trial-001.json"}
            if Path(directory) == DATA/"floor/learning":
                return names
            return transient(directory, names)

        cls.base = copytree(DATA, root/"fixture", ignore=ignore)
        for name in journals:
            with (DATA/"floor"/name).open() as source:
                (cls.base/"floor"/name).write_text(source.readline())

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.data = copytree(self.base, root/"data")
        self.log = self.data/"floor/steps.jsonl"
        self.approvals = self.data/"floor/approvals.jsonl"
        self.memory = self.data/"floor/movements.jsonl"
        self.rig = self.enterContext(DistanceRig())
        self.enterContext(mock.patch.object(supervised, "DATA", self.data))
        self.usb = self.enterContext(mock.patch.object(supervised, "XRP", side_effect=self.rig.open))
        self.identity = self.enterContext(mock.patch.object(supervised, "controller_identity", return_value="mock"))
        self.enterContext(mock.patch.object(supervised.time, "sleep"))
        self.enterContext(mock.patch("sys.stdin.isatty", return_value=True))
        self.enterContext(mock.patch("sys.argv", ["supervised.py", "--floor-5cm"]))
        self.operator = self.enterContext(mock.patch("builtins.input", side_effect=self.answer))
        self.enterContext(redirect_stdout(StringIO()))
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

    def assert_stopped_once(self):
        self.assertEqual(self.usb.call_count, 2)
        self.assertNotIn("_pai_xrp", self.rig.globals)
        for fn in ("arm_once", "run_distance_once"):
            self.assertEqual(sum(f"['{fn}']" in c for c in self.rig.commands), 1)
        self.assertFalse(any("['run_once']" in c for c in self.rig.commands))
        self.rig.servo.set_angle.assert_not_called()
        for motor in self.rig.motors:
            motor.set_effort.assert_called_with(0)
            self.assertIn(mock.call(.28), motor.set_effort.call_args_list)
            self.assertTrue(all(c == mock.call(0) for c in motor.set_speed.call_args_list))
        self.assertLessEqual(self.rig.stop - self.rig.start, 800)

    def assert_no_retry(self):
        self.rig.powered = False
        openings = self.usb.call_count
        with self.assertRaises((RuntimeError, ValueError)):
            supervised.main()
        self.assertEqual(self.usb.call_count, openings)

    def drive(self, reason):
        supervised.main()
        self.assert_stopped_once()
        _, step = rows(self.log)
        _, approval = rows(self.approvals)
        self.assertEqual(step["session"], approval["session"])
        for row in (step, approval):
            self.assertEqual(row["profile"], "floor")
            self.assertEqual(row["surface"], "surface-01")
            self.assertEqual(row["wheel_ports"], {"left": 3, "right": 2})
            self.assertEqual(row["target_mm"], 50)
            self.assertEqual(row["target_counts"], 155)
            self.assertEqual(row["cut_mean_counts"], 148)
            self.assertEqual(row["max_duration_ms"], 800)
            self.assertFalse(row["training"])
        for decision in (step["decision"], step["full_preview"], step["full_decision"]):
            self.assertTrue(decision["qualified"])
            self.assertEqual(decision["choice"], "forward")
        info = step["telemetry"]
        self.assertEqual(info["reason"], reason)
        self.assertIs(step["encoder_cutoff_reached"], reason == "target")
        self.assertEqual(info["range_checks"], len(self.rig.sonar))
        self.assertEqual(info["drive_ms"], self.rig.stop - self.rig.start)
        self.assertEqual(self.rig.time.now - self.rig.stop, 160)
        self.assertEqual(step["delta_encoder_counts"], [int(x) for x in self.rig.travel])
        self.assertEqual(self.memory.read_bytes(), (self.base/"floor/movements.jsonl").read_bytes())
        return info

    def test_target_stops_early_for_coast_and_is_single_use(self):
        self.rig.coast = 7
        info = self.drive("target")
        self.assertTrue(all(148 <= x <= 149 for x in info["cut_counts"]))
        self.assertEqual(rows(self.log)[-1]["delta_encoder_counts"],
                         [x + 7 for x in info["cut_counts"]])
        self.assertGreaterEqual(len(self.rig.sonar), 5)
        self.assertTrue(all(b-a >= 80 for a, b in zip(self.rig.sonar, self.rig.sonar[1:])))
        for name in ("steps.jsonl", "stand/approvals.jsonl", "floor/surface-01/full.npz"):
            self.assertEqual((self.data/name).read_bytes(), (self.base/name).read_bytes())
        self.assert_no_retry()

    def test_smaller_effort_only_on_leading_wheel(self):
        self.rig.rates = [.30, .33]
        info = self.drive("target")
        self.assertTrue(296 <= sum(info["cut_counts"]) <= 299)
        left, right = self.rig.motors
        self.assertTrue(all(c.args[0] in (0, .28) for c in left.set_effort.call_args_list))
        self.assertTrue(any(.26 <= c.args[0] < .28 for c in right.set_effort.call_args_list))

    def test_left_stall_stops_before_skew_limit(self):
        self.rig.rates = [0, .1]
        info = self.drive("stall")
        self.assertTrue(150 <= info["drive_ms"] <= 155)
        self.assertEqual(info["cut_counts"][0], 0)
        self.assertGreater(info["cut_counts"][1], 0)

    def test_right_stall_stops_on_skew_first(self):
        self.rig.rates = [.3, 0]
        info = self.drive("skew")
        self.assertLess(info["drive_ms"], 150)
        self.assertTrue(26 <= info["cut_counts"][0] <= 27)
        self.assertEqual(info["cut_counts"][1], 0)

    def test_reverse_feedback_stops_both(self):
        self.rig.rates[0] = -.30
        info = self.drive("reverse")
        self.assertLess(info["drive_ms"], 150)

    def test_single_wheel_limit_takes_priority_over_target(self):
        # A jump between samples crosses both thresholds without hitting skew.
        def jump(ms):
            if ms >= 470:
                self.rig.travel[1] = 162.
        self.rig.tick = jump
        info = self.drive("limit")
        self.assertEqual(info["cut_counts"][1], 162)
        self.assertLess(info["cut_counts"][0], 148)

    def test_slow_progress_hits_time_cutoff(self):
        self.rig.rates = [.1, .1]
        self.rig.echo_ms = 35
        info = self.drive("timeout")
        self.assertEqual(info["drive_ms"], 800)
        self.assertLess(max(info["cut_counts"]), 148)

    def test_obstacle_appearing_after_start(self):
        def obstacle(ms):
            if ms >= 100:
                self.rig.cm = 29.
        self.rig.tick = obstacle
        info = self.drive("range")
        self.assertTrue(100 <= info["drive_ms"] <= 190)
        self.assertEqual(self.rig.sonar[-1], info["drive_ms"])
        self.assert_no_retry()

    def test_missing_echo_stops_at_first_ping(self):
        self.rig.tick = lambda ms: setattr(self.rig, "cm", None)
        self.rig.echo_ms = 35
        info = self.drive("range")
        self.assertEqual(info["range_checks"], 1)
        self.assertEqual(info["drive_ms"], self.rig.sonar[0] + self.rig.echo_ms)

    def test_surface_change_stops_at_first_ping(self):
        self.rig.tick = lambda ms: setattr(self.rig, "right", .95)
        info = self.drive("surface")
        self.assertEqual(info["range_checks"], 1)

    def test_power_cut_during_drive(self):
        def switch_off(ms):
            if ms >= 70:
                self.rig.powered = False
        self.rig.tick = switch_off
        with self.assertRaisesRegex(RuntimeError, "interlock"):
            supervised.main()
        self.assert_stopped_once()
        self.assertLess(self.rig.stop - self.rig.start, 80)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")
        self.assert_no_retry()

    def test_stop_pose_before_power(self):
        self.rig.cm = 18.9
        with self.assertRaises((ValueError, RuntimeError)):
            supervised.main()
        self.assertFalse(self.rig.powered)
        self.assertIsNone(self.rig.start)
        self.assertEqual(len(rows(self.approvals)), 1)

    def test_missed_user_blocks_reapproval(self):
        self.rig.auto_user = False
        with self.assertRaisesRegex(RuntimeError, "No fresh USER"):
            supervised.main()
        self.assertIsNone(self.rig.start)
        self.assertEqual(len(rows(self.approvals)), 2)
        self.assertEqual(len(rows(self.log)), 1)
        self.assert_no_retry()

    def test_stale_after_user(self):
        def delay(code, reply):
            if "['arm_once']" in code:
                self.rig.time.sleep_ms(400)
            return reply
        self.rig.reply = delay
        with self.assertRaisesRegex(RuntimeError, "Stale decision"):
            supervised.main()
        self.assertIsNone(self.rig.start)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")

    def test_scene_changed_between_approval_and_dispatch(self):
        def changed(code, reply):
            if "['arm_once']" in code:
                self.rig.cm = 39.
            return reply
        self.rig.reply = changed
        with self.assertRaises(RuntimeError):
            supervised.main()
        self.assertIsNone(self.rig.start)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")

    def test_movement_during_approval_blocks_dispatch(self):
        def moved(code, reply):
            if "['arm_once']" in code:
                self.rig.travel[0] += 1
            return reply
        self.rig.reply = moved
        with self.assertRaisesRegex(RuntimeError, "Encoder movement"):
            supervised.main()
        self.assertIsNone(self.rig.start)
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")

    def test_lost_reply_no_retry(self):
        def lost(code, reply):
            if "['run_distance_once']" in code:
                raise ConnectionError("Lost reply")
            return reply
        self.rig.reply = lost
        with self.assertRaisesRegex(ConnectionError, "Lost reply"):
            supervised.main()
        self.assert_stopped_once()
        self.assertEqual(rows(self.log)[-1]["outcome"], "Unconfirmed")
        self.assert_no_retry()

    def test_first_trial_mismatch_blocks_usb(self):
        path = self.data/"floor/trial-001.json"
        prior = json.loads(path.read_text())
        prior["viewer_event"]["counts"][0] += 1
        path.write_text(json.dumps(prior))
        with self.assertRaises((ValueError, RuntimeError)):
            supervised.main()
        self.usb.assert_not_called()

    def test_incompatible_modes_block_usb(self):
        for extra in ("--floor-first", "--stand", "--multi-action", "--balance",
                      "--learn", "--full-learning", "--memory-learning"):
            with self.subTest(extra=extra), mock.patch("sys.argv", ["supervised.py", "--floor-5cm", extra]):
                with self.assertRaises((SystemExit, ValueError, RuntimeError)):
                    supervised.main()
                self.usb.assert_not_called()

    def test_tile_cannot_use_an_unverified_profile(self):
        (self.data/"floor/tile-checks.json").unlink(missing_ok=True)
        with mock.patch("sys.argv", ["supervised.py","--tile-5cm"]):
            with self.assertRaises((OSError, ValueError)):
                supervised.main()
        self.usb.assert_not_called()

    def test_tile_checks_and_one_shared_attempt(self):
        from distance_preflight import check_setup
        from floor_history import _read
        refs = self.data/"floor/tile-checks.json"
        if not refs.exists():
            self.skipTest("Requires reviewed power-off tile batches.")
        path = self.data/"floor/rehearsals"/_read(refs)["forward"]["file"]
        row = _read(path)["readings"][-1]
        self.rig.left, self.rig.right, self.rig.cm = row["left"], row["right"], row["cm"]
        (self.data/"floor"/("preflight-"+path.name)).unlink(missing_ok=True)
        (self.data/"motion.lock").touch()
        with mock.patch("distance_preflight.capture",return_value=(path,None)), self.assertRaisesRegex(
                ValueError, "fresh Forward"):
            check_setup(self.data,tile=True)
        # Replay a second, later capture only in this temporary rig.
        from datetime import datetime, timedelta
        batch = _read(path)
        shift = timedelta(days=1)
        batch["started"] = (datetime.fromisoformat(batch["started"])+shift).isoformat()
        for sample in batch["readings"]:
            sample["time"] = (datetime.fromisoformat(sample["time"])+shift).isoformat()
        synthetic = path.with_name("test-batch.json")
        synthetic.write_text(json.dumps(batch))
        with mock.patch("distance_preflight.capture",return_value=(synthetic,None)):
            plan = _read(check_setup(self.data,tile=True))
        self.assertEqual(plan["surface"],"wood-tile-original")
        with mock.patch("sys.argv", ["supervised.py","--tile-5cm"]):
            supervised.main()
            self.assert_stopped_once()
            step = rows(self.log)[-1]
            self.assertEqual(step["surface"],plan["surface"])
            self.assertEqual(step["tile_checks_sha256"],plan["tile_checks_sha256"])
            self.assertEqual(step["telemetry"]["reason"],"target")
            self.assert_no_retry()
        self.assert_no_retry()
