"""Offline host, pretrained Cadence policy and RAM board on one virtual clock."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import roam_run
from autonomy import Policy
from survey_run import decode
from test_roam_board import roam


class RoamIntegrationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = Policy.train()[0]

    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.entry = {}
        self.policy = deepcopy(self.trained)
        session = self.enterContext(roam(started=False))
        self.robot = r = session.rig
        r.increments = [17, 16]
        r.turn = [-1.47438, 1.2647]
        session.start()
        self.initial = decode(session.initial)
        self.start = r.time.now
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(roam_run, "monotonic", lambda: r.time.now / 1000))
        self.enterContext(patch.object(roam_run, "sleep", lambda s: r.time.sleep_ms(round(1000*s))))
        execute = r.execute

        def delayed(code, timeout=1.5):
            if "['roam_poll']" in code:
                r.time.sleep_ms(85)
            return execute(code, timeout)

        r.execute = delayed

    def drive(self):
        roam_run.drive(self.robot, self.policy, self.initial, self.output, self.entry)

    def calls(self, name):
        return [code for code in self.robot.commands if "['"+name+"']" in code]

    def assert_stopped(self):
        for motor in self.robot.motors:
            motor.set_effort.assert_called_with(0)
        self.robot.servo.set_angle.assert_not_called()

    def test_policy_runs_on_fresh_sensors_with_feedback_and_checkpoints(self):
        self.drive()
        decisions = self.entry["decisions"]
        self.assertGreaterEqual(self.entry["polls"], 3*len(decisions))
        self.assertGreater(len(decisions), 0)
        self.assertLessEqual(len(decisions), 22)
        self.assertLessEqual(self.robot.time.now-self.start, 31000)
        self.assertEqual(len(self.calls("roam_step")), len(decisions))
        expected = {"forward": [17, 16], "left": [0, 16], "right": [17, 0]}
        for d in decisions:
            self.assertIn(d["choice"], ("forward", "left", "right", "stop"))
            self.assertIn(d["reason"], ("pulse", "stop", "hold"))
            self.assertEqual(d["counts"], expected[d["choice"]] if d["reason"] == "pulse" else [0, 0])
            self.assertTrue(isfinite(d["reward"]))
            self.assertGreaterEqual(d["changed"], 0)
        self.assertEqual(self.robot.counts, [sum(d["counts"][i] for d in decisions) for i in (0, 1)])
        self.assertGreater(sum(self.robot.counts), 0)
        self.assertLessEqual(sum(self.robot.counts), 930)
        self.assertTrue(any(d["changed"] for d in decisions))
        self.assertTrue(any((self.output/"checkpoints").glob("*.npz")))
        self.assert_stopped()

    def test_lost_step_reply_is_never_retried(self):
        def lose(command, reply):
            if "['roam_step']" in command:
                raise ConnectionError("lost step reply")
            return reply
        self.robot.reply = lose
        with self.assertRaisesRegex(ConnectionError, "lost step reply"):
            self.drive()
        self.assertEqual(len(self.calls("roam_step")), 1)
        self.assertFalse(self.entry.get("decisions"))
        self.assert_stopped()

    def test_user_cancels_before_first_dispatch(self):
        def cancel(command, reply):
            if "['roam_poll'](2)" in command:
                self.robot.pin.tap()
            return reply
        self.robot.reply = cancel
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            self.drive()
        self.assertFalse(self.calls("roam_step"))
        self.assertEqual(self.robot.counts, [0, 0])
        self.assert_stopped()

    def test_invalid_echo_aborts_instead_of_reusing_last_clear_poll(self):
        self.robot.cm = 40.
        with self.assertRaises(RuntimeError):
            self.drive()
        self.assertFalse(self.calls("roam_step"))
        self.assertEqual(self.robot.counts, [0, 0])
        self.assert_stopped()
