"""Clock-driven host integration tests with an isolated virtual robot, never a radio."""
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from cadence_xrp import XRPBrain
import sensor_stream
from steering import Steering
from study_range import StudyRange
import study_run
from test_survey_board import UserPin
from test_full_rig import USBRig


class SimulatedStudy(USBRig):
    transport = "ble"

    def execute(self, code, timeout=1.5):
        if any(name in code for name in ("['begin_study']","['begin_mapping']")) and self.auto_user:
            self.user_at = self.time.now
        if any(name in code for name in ("['study_poll']","['mapping_poll']")):
            self.time.sleep_ms(85)
        return super().execute(code,timeout)


class StudyIntegrationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Steering.fit()
        # Fit a fresh synthetic source for the range forecaster. No local floor
        # model or previously recorded run enters these virtual-clock tests.
        folder = Path(cls.enterClassContext(TemporaryDirectory()))
        source = folder / "synthetic.npz"
        XRPBrain.fit([
            dict(left=.52, right=.57, cm=18., action="stop"),
            dict(left=.52, right=.57, cm=43., action="forward"),
        ]).save(source)
        cls.enterClassContext(patch.object(sensor_stream, "SOURCE", source))

    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        (self.data/"floor").mkdir()
        self.output = self.data/"study"
        self.output.mkdir()
        self.r = r = self.enterContext(SimulatedStudy(.51,.56,65.))
        r.board.button = UserPin()
        r.powered = True
        r.imu.get_yaw.side_effect = lambda: (r.counts[1]-r.counts[0])*.085
        r.imu.get_acc_rates.return_value = [0,0,1000]
        r.increments = [17,16]
        def advance(ms):
            r.time.now += ms
            if r.time.now > 310000:
                raise AssertionError("Unbounded run")
        r.time.sleep_ms = advance
        self.enterContext(r.open())
        self.enterContext(patch("os.dupterm",return_value=SimpleNamespace(
            _uart=SimpleNamespace(_connections={1})),create=True))
        self.enterContext(patch.dict("sys.modules", {"machine":SimpleNamespace(Pin=UserPin)}))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(study_run,"verify",return_value={"transport":"ble"}))
        self.enterContext(patch.object(study_run,"monotonic",side_effect=lambda:r.time.now/1000))
        self.enterContext(patch.object(study_run,"sleep",side_effect=lambda s:advance(round(1000*s))))
        epoch = datetime(2020,1,1,tzinfo=timezone.utc)
        self.enterContext(patch.object(study_run,"utc",side_effect=lambda:(
            epoch+timedelta(milliseconds=r.time.now)).isoformat()))

    def simulate(self,reply="STUDY"):
        with closing(StudyRange(self.output/"range")) as stream, patch("builtins.input",return_value=reply):
            return study_run.checkout(self.r,self.model,self.data,self.output,dict(session="virtual"),stream)

    def test_five_minutes_one_start_both_directions_and_measured_learning(self):
        result = self.simulate()
        self.assertTrue(result["shutdown_ack"])
        self.assertEqual(result["duration_ms"],300000)
        self.assertGreater(result["samples"],650)
        self.assertEqual(len(result["moves"]),12)
        self.assertEqual(sum("['begin_study']" in code for code in self.r.commands),1)
        self.assertEqual({x["decision"]["choice"] for x in result["moves"]},{"left","right"})
        self.assertTrue(all(x["learning"]["accepted"] for x in result["moves"]))
        self.assertEqual(len(list(self.output.glob("yaw-*.npz"))),13)
        self.r.servo.set_angle.assert_not_called()
        self.assertTrue((self.output/"map.svg").exists())
        timeline = [json.loads(line) for line in (self.output/"timeline.jsonl").read_text().splitlines()]
        self.assertEqual(len(timeline),result["samples"])
        self.assertTrue(all(x["forecast"]["band"]==2 for x in timeline))

    def test_lost_reply_no_retry(self):
        def lose(command,value):
            if "['study_pulse']" in command:
                raise ConnectionError("lost ack")
            return value
        self.r.reply = lose
        with self.assertRaises(ConnectionError):
            self.simulate()
        self.assertEqual(self.r.counts,[0,16])
        result = json.loads((self.output/"result.json").read_text())
        self.assertEqual(result["moves"][0]["outcome"],"Unconfirmed")
        self.assertFalse((self.output/"feedback.jsonl").exists())
        self.assertEqual(len(list(self.output.glob("yaw-*.npz"))),1)

    def test_second_user_tap_revokes_permission(self):
        def cancel(command,value):
            if "['study_poll'](7)" in command:
                self.r.board.button.tap()
            return value
        self.r.reply = cancel
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.simulate()
        self.assertEqual(self.r.counts,[0,0])
        self.assertIsNone(self.r.board.button.handler)

    def test_no_physical_start(self):
        self.r.auto_user = False
        with self.assertRaisesRegex(RuntimeError,"USER"):
            self.simulate()
        self.assertEqual(self.r.counts,[0,0])

    def test_no_typed_start(self):
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.simulate("")
        self.assertEqual(self.r.counts,[0,0])
        self.assertFalse((self.data/"floor/approvals.jsonl").exists())

    def test_sonar_window_resets_only_while_disarmed_and_retains_outlier(self):
        packets = iter([65.]*18+[95.]+[65.]*20)
        def change(command,value):
            if "['_observe']" in command:
                packet = json.loads(value)
                packet[0][2] = next(packets)
                return json.dumps(packet)
            return value
        self.r.reply = change
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.simulate("")
        self.assertEqual(len((self.output/"screening.jsonl").read_text().splitlines()),39)
        self.assertEqual(len(json.loads((self.output/"preflight.json").read_text())),20)
        self.assertEqual(self.r.counts,[0,0])

    def mapped(self):
        from yaw_study import YawStudy
        with closing(StudyRange(self.output/"range")) as stream, patch("builtins.input",return_value="MAP"), \
             patch("mapping_run.check",return_value={"transport":"ble"}):
            return study_run.checkout(self.r,self.model,self.data,self.output,dict(session="virtual"),stream,
                                      transferred=YawStudy(self.model))

    def test_mapping_expiry_and_new_bearings(self):
        result = self.mapped()
        self.assertTrue(result["shutdown_ack"])
        self.assertEqual(result["duration_ms"],60000)
        self.assertEqual(len(result["moves"]),12)
        self.assertEqual(sum("['begin_mapping']" in code for code in self.r.commands),1)
        self.assertEqual({x["decision"]["choice"] for x in result["moves"]},{"left","right"})
        self.r.servo.set_angle.assert_not_called()

    def test_mapping_lost_reply_never_reissues(self):
        def lose(command,value):
            if "['mapping_pulse']" in command:
                raise ConnectionError("lost")
            return value
        self.r.reply = lose
        with self.assertRaises(ConnectionError):
            self.mapped()
        self.assertEqual(sum("['mapping_pulse']" in code for code in self.r.commands),1)

    def test_mapping_final_return_hold_no_learning(self):
        def change(command,value):
            if "['mapping_poll']" in command:
                self.r.cm = 92. if "['mapping_poll'](17)" in command else 65.
            if "['mapping_pulse']" in command:
                self.r.cm = 65.
            return value
        self.r.reply = change
        result = self.mapped()
        self.assertEqual(result["holds"][0]["reason"],"Final echo changed")
        self.assertEqual(len(result["moves"]),11)
        self.assertEqual(len((self.output/"feedback.jsonl").read_text().splitlines()),11)
