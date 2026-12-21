"""First trial and loopback UI regression tests. No physical devices."""
from http.client import HTTPConnection
import json
import sys
from pathlib import Path
import fcntl
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase, mock

import app
from pilot import evaluate
import preflight
import supervised
from test_preflight import sample
from test_step import Rig


class FirstTrial(TestCase):
    def setUp(self):
        self.row = dict(left=.3, right=.4, cm=39., powered=False, button=False)
        self.decision = dict(choice="forward", qualified=True)
        self.pilot = SimpleNamespace(brain=None, counts=lambda: {"stop":1},
            examples=[dict(self.row, action="forward"), dict(self.row, action="stop", cm=18.)])
        self.robot = mock.Mock()

    def test_approval_log_precedes_board_arming(self):
        self.robot.sample.return_value=dict(self.row,powered=True)
        with TemporaryDirectory() as folder, mock.patch("supervised.DATA",Path(folder)), \
             mock.patch("supervised.evaluate",return_value=self.decision), \
             mock.patch("builtins.input",return_value="FORWARD"), mock.patch("builtins.print",wraps=print), \
             mock.patch("sys.stdout"):
            self.pilot.folder=Path(folder)/"stand"
            with self.assertRaises(FileNotFoundError):
                supervised._run(self.pilot,self.robot,mock.Mock(session="test"),True)
            self.robot.execute.assert_not_called()
            self.pilot.folder.mkdir()
            self.robot.execute.side_effect=RuntimeError("mock disconnect")
            with self.assertRaisesRegex(RuntimeError,"mock disconnect"):
                supervised._run(self.pilot,self.robot,mock.Mock(session="test"),True)
            entry=json.loads((self.pilot.folder/"approvals.jsonl").read_text())
            self.assertEqual(entry["requested"],"forward")
            self.assertEqual(entry["session"],"test")
            self.assertTrue(entry["fixed_baseline"])
            self.assertEqual(entry["effort_pct"],[28,28])
            self.assertEqual(entry["wheel_ports"],{"left":3,"right":2})
            self.assertIn("pending USER",entry["phase"])
            self.assertFalse((Path(folder)/"steps.jsonl").exists())

    def test_exit_captures_reason_and_no_action(self):
        with TemporaryDirectory() as folder, mock.patch("supervised.DATA",Path(folder)), \
             mock.patch("sys.argv",["supervised.py","--stand"]):
            supervised.record_exit(RuntimeError("cancelled before approval"))
            exit_record=json.loads((Path(folder)/"session-exits.jsonl").read_text())
            self.assertTrue(exit_record["stand"])
            self.assertEqual(exit_record["reason"],"cancelled before approval")
            self.assertFalse((Path(folder)/"steps.jsonl").exists())

    def test_default_mode_requires_strict_playback_even_with_advanced_option(self):
        with mock.patch("preflight.verified",return_value={"stop":True,"forward":False}) as replay:
            with self.assertRaisesRegex(RuntimeError,"Verify both"):
                supervised.first_mode(self.pilot, multi_action=True)
            replay.assert_called_once_with(self.pilot, strict=True)
        self.pilot.examples.append(dict(self.row, action="left"))
        with self.assertRaisesRegex(RuntimeError,"Stop and Forward"):
            supervised.first_mode(self.pilot)

    def check(self,rows,answers=("WHEELS CLEAR",""),decision=None):
        self.robot.sample.side_effect=rows
        with mock.patch("builtins.input",side_effect=answers), mock.patch("builtins.print"), \
             mock.patch("supervised.time.sleep"), \
             mock.patch("supervised.evaluate",return_value=decision or self.decision):
            supervised.check_support(self.pilot,self.robot)

    def test_power_off_confirmation_cannot_drive(self):
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.check([],answers=[""])
        self.robot.sample.assert_not_called()
        self.robot.execute.return_value="wheels at zero"
        self.check([self.row]*5)
        self.assertEqual(self.robot.sample.call_count,5)
        self.robot.execute.assert_called_once_with("exec("+repr(supervised.CLEAR_WHEELS)+",_pai_xrp)",timeout=3)

    def test_off_only_zeroing(self):
        for powered,pressed in [(False,False),(True,False),(False,True)]:
            rig=Rig(40)
            rig.board.are_motors_powered.return_value=powered
            rig.board.is_button_pressed.side_effect=None
            rig.board.is_button_pressed.return_value=pressed
            with mock.patch.dict(sys.modules,rig.modules), mock.patch("builtins.print"):
                if powered or pressed:
                    with self.assertRaises(RuntimeError):
                        exec(supervised.CLEAR_WHEELS,rig.env)
                    rig.no_outputs()
                else:
                    exec(supervised.CLEAR_WHEELS,rig.env)
                    self.assertEqual(rig.get_motor.call_args_list,[mock.call(3),mock.call(2)])
                    for motor in rig.motors:
                        motor.set_speed.assert_called_once_with(0)
                        motor.set_effort.assert_called_once_with(0)
                    rig.get_servo.assert_not_called()

    def test_switch_change_during_zeroing_never_acknowledged(self):
        for event in ("power","USER"):
            with self.subTest(event=event):
                rig=Rig(40)
                rig.board.are_motors_powered.side_effect=[False,event=="power"]
                rig.board.is_button_pressed.side_effect=[False,event=="USER"]
                with mock.patch.dict(sys.modules,rig.modules), mock.patch("builtins.print") as ack:
                    with self.assertRaisesRegex(RuntimeError,"changed"):
                        exec(supervised.CLEAR_WHEELS,rig.env)
                    ack.assert_not_called()
                self.assertEqual(rig.get_motor.call_args_list,[mock.call(3),mock.call(2)])
                for motor in rig.motors:
                    motor.set_speed.assert_called_once_with(0)
                    motor.set_effort.assert_called_once_with(0)
                rig.get_servo.assert_not_called()

    def test_failed_zero_acknowledgement_blocks_power_prompt(self):
        self.robot.execute.return_value=""
        with self.assertRaisesRegex(RuntimeError,"Zero effort"):
            self.check([self.row]*5,answers=["WHEELS CLEAR"])

    def test_rejects_changed_support_pose_or_switch(self):
        for patch in ({"powered":True},{"button":True},{"left":.01},{"cm":34.9},{"cm":46.}):
            with self.subTest(patch=patch), self.assertRaises(RuntimeError):
                self.check([self.row]*4+[dict(self.row,**patch)])
        for decision in (dict(choice="stop",qualified=True),dict(choice=None,qualified=False)):
            with self.assertRaises(RuntimeError):
                self.check([self.row],decision=decision)
        self.robot.execute.assert_not_called()

    def test_board_enforces_first_wheel_limits_after_confirmation(self):
        for teach,approved,moved in [(39.,35.1,34.9),(51.,54.9,55.1)]:
            self.pilot.examples[0]["cm"]=teach
            row=dict(self.row, powered=True, cm=approved)
            _,bounds=supervised._permit_bounds(self.pilot,row,self.decision,True)
            with self.assertRaises(RuntimeError):
                supervised._permit_bounds(self.pilot,dict(row,cm=moved),self.decision,True)
            rig=Rig(approved)
            rig.arm()
            rig.sample.return_value=[.3,.4,moved,True,False]
            with self.assertRaisesRegex(RuntimeError,"bounds"):
                rig.step(bounds=bounds)
            rig.no_outputs()


class WheelCheckHTTP(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab=app.Bench(tmp.name)
        self.lab.pilot.teach(sample(18.,1),"stop")
        self.lab.pilot.teach(sample(45.,2),"forward")
        self.lab.robot=mock.Mock()
        self.lab.robot.sample.return_value=dict(left=.756,right=.784,cm=44.,powered=False,button=False)
        self.rows=[]
        for n in range(20,30):
            row=sample(44.,n)
            self.rows.append(dict(row,**evaluate(self.lab.pilot.brain,row)))
        self.lab.id=29

    def fill_history(self,age=0):
        t=monotonic()-age
        self.lab.history.clear()
        self.lab.history.extend((t-(29-r["frame"])*.2,r) for r in self.rows)

    def test_stand_has_separate_weights_and_one_shared_controller_lock(self):
        root=self.lab.pilot.folder
        raised=app.Bench(root,stand=True)
        self.assertEqual(self.lab.gate,raised.gate)
        self.assertEqual(raised.pilot.folder,root/"stand")
        self.assertEqual(raised.pilot.examples,[])
        raised.pilot.teach(sample(16,301),"stop")
        self.assertEqual(len(app.Pilot(root).examples),2)
        self.assertNotEqual(raised.pilot.labels,self.lab.pilot.labels)
        with mock.patch("app.XRP") as usb, self.lab.gate.open("a+") as gate:
            fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            s=raised.prep_state()
            self.assertTrue(s["stand"])
            self.assertFalse(s["connected"])
            self.assertFalse(self.lab.state()["connected"])
            usb.assert_not_called()

    def test_stand_rejects_multi_action(self):
        with mock.patch("sys.stdin.isatty",return_value=True), \
             mock.patch("sys.argv",["supervised.py","--stand","--multi-action"]), \
             mock.patch("supervised.XRP") as usb:
            with self.assertRaisesRegex(RuntimeError,"first wheel check only"):
                supervised.main()
            usb.assert_not_called()

    def test_expired_or_changed_cannot_be_saved(self):
        self.fill_history(1)
        with self.assertRaisesRegex(ValueError,"expired"):
            self.lab.check(29,"forward")
        self.fill_history()
        self.lab.history.append((monotonic(),dict(self.rows[-1],frame=30,powered=True)))
        with self.assertRaisesRegex(ValueError,"changed"):
            self.lab.check(29,"forward")
        self.assertFalse(preflight.path(self.lab.pilot,"forward").exists())

    @mock.patch("app.XRP")
    def test_check_only_loopback_api(self,usb):
        with app.Server(("127.0.0.1",0),app.Handler) as server:
            server.bench=self.lab
            server.host=f"127.0.0.1:{server.server_port}"
            worker=Thread(target=server.serve_forever,daemon=True)
            worker.start()
            def fetch(method,path,expected,**headers):
                c=HTTPConnection("127.0.0.1",server.server_port,timeout=3)
                try:
                    body=json.dumps({"frame":29,"action":"forward"}) if method=="POST" else None
                    c.request(method,path,body,{"Content-Type":"application/json",**headers})
                    result=c.getresponse()
                    self.assertEqual(result.status,expected)
                    return result.read()
                finally:
                    c.close()
            try:
                nav={"Sec-Fetch-Site":"same-site","Sec-Fetch-Mode":"navigate","Sec-Fetch-Dest":"document"}
                self.lab.last_poll=monotonic()
                self.assertIn(b"First wheel test",fetch("GET","/prep",200,**nav))
                fetch("GET","/prep/state",403,**nav)
                state=json.loads(fetch("GET","/prep/state",200))
                headers={"X-PAI-Token":state["token"]}
                fetch("POST","/drive",403,**headers)
                fetch("POST","/check",403)
                fetch("POST","/check",403,Origin="https://example.org",**headers)
                self.fill_history()
                fetch("POST","/check",200,**headers)
                fetch("POST","/check",400,**headers)
                status=json.loads(fetch("GET","/prep/state",200))["prep"]
                self.assertEqual(status["passed"],dict(stop=False,forward=True))
                self.assertEqual(status["results"]["forward"]["frames"],10)
                self.assertEqual(len(self.lab.pilot.examples),2)
                self.lab.robot.execute.assert_not_called()
                usb.assert_not_called()
            finally:
                server.shutdown()
                worker.join()
                self.lab.close()
