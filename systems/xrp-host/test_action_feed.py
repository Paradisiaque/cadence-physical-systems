"""Exercise the action viewer with an in-memory board and temporary files only."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock

import action_feed
import supervised


class ActionViewTests(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.events = []
        self.write = action_feed._write

        def watch(folder, event):
            self.write(folder, event)
            self.events.append(action_feed.read_event(folder))

        stack.enter_context(mock.patch("action_feed._write", side_effect=watch))
        stack.enter_context(mock.patch("supervised.DATA", self.folder))
        self.reply = stack.enter_context(mock.patch("builtins.input", return_value="FORWARD"))
        self.evaluate = stack.enter_context(mock.patch("supervised.evaluate"))
        self.robot = mock.Mock()
        self.pilot = mock.Mock()
        self.pilot.counts.return_value = {"stop": 1}
        self.configure("forward", 40, [9, 10])

    def configure(self, action, cm, counts):
        current = dict(left=.70, right=.71, cm=cm, powered=True, button=False)
        self.pilot.examples = [dict(current, action=action),
                               dict(current, left=.1, right=.1, action="stop")]
        self.robot.sample.return_value = current
        self.second = [.71, .72, cm + 1, True, False]
        self.outcome = [[.72, .73, cm + 1, True, False], [.73, .74, cm, True, False], counts]
        self.robot.execute.side_effect = ["", json.dumps(self.second), json.dumps(self.outcome)]
        decision = dict(choice=action, qualified=True, steps=32, settle_ms=1.)
        self.evaluate.side_effect = [decision, dict(decision, settle_ms=2.)]

    def run_trial(self):
        with mock.patch("sys.stdout"):
            supervised.run(self.pilot, self.robot)

    def test_in_order_and_actual_second_sensor_frame(self):
        self.run_trial()
        self.assertEqual([e["phase"] for e in self.events],
                         ["preview", "waiting", "dispatch", "finished"])
        self.assertEqual(len({e["id"] for e in self.events}), 4)
        self.assertEqual(len({e["session"] for e in self.events}), 1)
        preview, waiting, dispatch, finished = self.events
        self.assertEqual(preview["row"], waiting["row"])
        self.assertEqual(preview["row"]["cm"], 40)
        self.assertEqual(preview["decision"]["settle_ms"], 1.)
        self.assertIsNone(waiting["issued_at"])
        self.assertIsNone(dispatch["counts"])
        self.assertEqual(dispatch["row"], finished["row"])
        self.assertEqual(dispatch["decision"]["settle_ms"], 2.)
        self.assertEqual(finished["row"]["cm"], 41)
        self.assertEqual(finished["counts"], [9, 10])
        self.assertEqual(finished["before"]["left"], .72)
        self.assertEqual(finished["after"]["left"], .73)
        self.assertEqual(finished["lessons"], 2)
        log = json.loads((self.folder / "floor/steps.jsonl").read_text())
        approval = json.loads((self.folder / "floor/approvals.jsonl").read_text())
        self.assertEqual(approval["mode"], "floor")
        self.assertEqual(approval["session"], log["session"])
        self.assertEqual(log["profile"], "floor")
        self.assertEqual(log["effort_pct"], [28,28])
        self.assertFalse((self.folder / "steps.jsonl").exists())
        self.assertFalse((self.folder / "stand").exists())
        self.assertEqual(log["time"], finished["issued_at"])
        self.assertEqual(log["wheel_ports"], {"left": 3, "right": 2})
        self.assertEqual(finished["wheel_ports"], log["wheel_ports"])
        self.assertEqual(log["delta_encoder_counts"], finished["counts"])
        self.assertEqual(self.robot.execute.call_count, 3)

    def test_servo_command_is_not_position_feedback(self):
        self.configure("signal", 20, None)
        self.reply.side_effect = ["2", "91", "SIGNAL"]
        self.run_trial()
        final = action_feed.read_event(self.folder)
        self.assertEqual(final["action"], "signal")
        self.assertEqual(final["phase"], "finished")
        self.assertEqual(final["servo_port"], 2)
        self.assertEqual(final["degrees"], 91)
        self.assertIsNone(final["counts"])

    def test_cancel_before_confirmation(self):
        self.reply.return_value = ""
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            self.run_trial()
        self.robot.execute.assert_not_called()
        self.assertEqual([e["phase"] for e in self.events], ["preview", "aborted"])
        self.assertIsNone(self.events[-1]["issued_at"])

    def test_abort_after_scene_change(self):
        self.second[2] = 12
        self.robot.execute.side_effect = ["", json.dumps(self.second)]
        with self.assertRaisesRegex(RuntimeError, "interlock"):
            self.run_trial()
        self.assertEqual(self.robot.execute.call_count, 2)
        self.assertEqual([e["phase"] for e in self.events], ["preview", "waiting", "aborted"])

    def test_timeout_never_presents_unconfirmed_command_as_finished(self):
        self.robot.execute.side_effect = ["", json.dumps(self.second), TimeoutError()]
        with self.assertRaises(TimeoutError):
            self.run_trial()
        self.assertEqual([e["phase"] for e in self.events][-2:], ["dispatch", "unconfirmed"])
        self.assertIsNone(self.events[-1]["after"])
        self.assertIsNone(self.events[-1]["counts"])

    def test_busy_feed_cannot_delay_dispatch(self):
        release = Event()
        timed_out = Event()

        def slow_write(folder, event):
            if not release.wait(1):
                timed_out.set()

        def execute(cmd, **kwargs):
            if "['arm_once']" in cmd:
                return json.dumps(self.second)
            if "['run_once']" in cmd:
                release.set()
                return json.dumps(self.outcome)
            return ""

        self.robot.execute.side_effect = execute
        with mock.patch("action_feed._write", side_effect=slow_write):
            self.run_trial()
        self.assertTrue(release.is_set())
        self.assertFalse(timed_out.is_set())

    def test_feed_io_failure_cannot_break_command_or_log(self):
        with mock.patch("action_feed._write", side_effect=OSError("Unavailable")):
            self.run_trial()
        self.assertIsNone(action_feed.read_event(self.folder))
        self.assertEqual(self.robot.execute.call_count, 3)
        self.assertEqual(json.loads((self.folder / "floor/steps.jsonl").read_text())["outcome"],
                         "Command finished")

    def test_old_future_and_malformed_frames_fail_closed(self):
        self.assertIsNone(action_feed.read_event(self.folder))
        self.run_trial()
        t = self.events[-1]["timestamp"]
        for now in (t - 30, t + 7):
            with mock.patch("action_feed.time.time", return_value=now):
                self.assertIsNone(action_feed.read_event(self.folder))
        path = self.folder / "action-view.json"
        for raw in ("{", "{}", '["test"]', '{"timestamp": "bad"}'):
            path.write_text(raw)
            self.assertIsNone(action_feed.read_event(self.folder))
