"""No radio or actual motion. Execute the whole steering checkout in a simulated REPL."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock, TestCase

from test_full_rig import USBRig
from steering import Steering
from pilot import Pilot
from survey_run import checkout


class FakeSurvey(USBRig):
    def execute(self,code,timeout=1.5):
        if "['begin_survey']" in code and self.auto_user:
            self.user_at = self.time.now
        return super().execute(code,timeout)


class SurveyTrialTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Steering.fit()

    def setUp(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory()))
        (self.workspace/"floor").mkdir()
        self.output = self.workspace/"survey"
        self.output.mkdir()
        pilot = Pilot(self.workspace)
        pilot.teach(dict(left=.55,right=.60,cm=18.),"stop")
        pilot.teach(dict(left=.55,right=.60,cm=43.),"forward")
        self.trial = SimpleNamespace(data=self.workspace,pilot=pilot,metadata=dict(surface="tile",pilot="test"),
                                     _verify_history=mock.Mock(),forward=mock.Mock(return_value={}))
        self.rig=self.enterContext(FakeSurvey(.51,.57,45.))
        self.rig.powered=True
        self.rig.transport="ble"
        self.rig.imu.get_yaw.side_effect=lambda: (self.rig.counts[1]-self.rig.counts[0])*.119
        self.rig.imu.get_acc_rates.return_value=[0,0,1000]
        self.rig.increments=[18,18]
        self.enterContext(self.rig.open())
        stream=SimpleNamespace(_uart=SimpleNamespace(_connections={1}))
        self.enterContext(mock.patch("os.dupterm",return_value=stream,create=True))
        self.enterContext(mock.patch.dict("sys.modules",{"machine":SimpleNamespace(Pin=SimpleNamespace(IRQ_FALLING=4))}))
        self.enterContext(redirect_stdout(StringIO()))

    def start(self,reply="SURVEY"):
        with mock.patch("builtins.input",return_value=reply):
            return checkout(self.rig,self.model,self.trial,self.output,dict(session="test"))

    def test_one_physical_start_and_stop_after_three(self):
        result=self.start()
        self.assertEqual([s["decision"]["choice"] for s in result["moves"]],["left","right","forward"])
        self.assertEqual([s["counts"] for s in result["moves"]],[[0,18],[18,0],[18,18]])
        self.assertEqual(sum("['begin_survey']" in c for c in self.rig.commands),1)
        self.rig.servo.set_angle.assert_not_called()
        self.assertEqual(len(result["map"]["path"]),4)
        self.trial.forward.assert_called_once()
        for path in ("approvals.jsonl","steps.jsonl"):
            record=json.loads((self.workspace/"floor"/path).read_text())
            self.assertEqual(record["session"],"test")
        self.assertTrue((self.output/"map.svg").exists())

    def test_no_forward_outside_original_bounds(self):
        self.rig.cm=56
        self.assertEqual(len(self.start()["moves"]),2)
        self.trial.forward.assert_not_called()

    def test_lost_ack_no_second_dispatch(self):
        def lose(cmd,packet):
            if "['survey_step']" in cmd:
                raise ConnectionError("lost")
            return packet
        self.rig.reply=lose
        with self.assertRaisesRegex(ConnectionError,"lost"):
            self.start()
        result=json.loads((self.output/"result.json").read_text())
        self.assertEqual(result["moves"][0]["outcome"],"Unconfirmed")
        self.assertEqual(self.rig.counts,[0,18])

    def test_invalid_votes_and_cancel_cannot_move(self):
        with mock.patch.object(self.model,"decide",return_value=dict(qualified=False)), self.assertRaises(RuntimeError):
            self.start()
        self.assertEqual(self.rig.counts,[0,0])

    def test_cancel(self):
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.start("")
        self.assertEqual(self.rig.counts,[0,0])
        self.assertFalse((self.workspace/"floor"/"approvals.jsonl").exists())
