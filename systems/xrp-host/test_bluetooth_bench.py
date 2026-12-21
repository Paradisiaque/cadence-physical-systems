"""Raised BLE checks with the stock board source against simulated XRPLib."""
from io import StringIO
from contextlib import redirect_stdout
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, SkipTest
from unittest.mock import patch, call

import bluetooth_bench as bench
from test_full_rig import USBRig


class BatteryBenchTests(TestCase):
    def setUp(self):
        path=bench.DATA/"full"/"offline"/"stand"/"brain.npz"
        if not path.exists() or not (bench.DATA/"stand"/"lessons.json").exists():
            raise SkipTest("Optional physical stand data")
        self.model=bench.XRPBrain.load(path)
        self.pilot=bench.Pilot(bench.DATA/"stand")
        self.rig=self.enterContext(USBRig(.945,.952,40.8))
        self.rig.powered=True
        self.rig.transport="ble"
        self.enterContext(self.rig.open())
        self.clients={1}
        stream=SimpleNamespace(_uart=SimpleNamespace(_connections=self.clients))
        self.enterContext(patch("os.dupterm",return_value=stream,create=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.journal=StringIO()

    def run_action(self,action,approve=True):
        with patch("builtins.input",return_value=action.upper() if approve else ""):
            return bench.checkout(self.rig,self.pilot,self.model,action,self.journal)

    def test_forward(self):
        record=self.run_action("forward")
        self.assertEqual(record["delta_encoder_counts"],[30,30])
        self.assertEqual(record["decision"]["choice"],"forward")
        self.assertEqual(json.loads(self.journal.getvalue())["outcome"],"Command finished")
        for motor in self.rig.motors:
            self.assertEqual(motor.set_effort.call_args_list.count(call(.28)),1)
            motor.set_effort.assert_called_with(0)
        self.rig.servo.set_angle.assert_not_called()

    def test_servo(self):
        self.rig.cm=18.9
        record=self.run_action("signal")
        self.assertEqual(record["total_encoder_change"],[0,0])
        self.assertEqual(record["decision"]["choice"],"stop")
        self.rig.servo.set_angle.assert_called_once_with(90)
        self.rig.servo.free.assert_called_once_with()
        self.assertEqual(self.rig.counts,[0,0])

    def test_stop_cannot_drive(self):
        self.rig.cm=19
        with self.assertRaises(RuntimeError):
            self.run_action("forward")
        self.assertFalse(self.rig.commands)

    def test_missing_press(self):
        self.rig.auto_user=False
        with self.assertRaisesRegex(RuntimeError,"USER"):
            self.run_action("forward")
        self.assertEqual(self.rig.counts,[0,0])

    def test_cancel(self):
        with self.assertRaisesRegex(RuntimeError,"Cancelled"):
            self.run_action("forward",False)
        self.assertEqual(self.rig.counts,[0,0])
        self.assertEqual(self.journal.getvalue(),"")

    def test_lost_link(self):
        def drop(code,reply):
            if "['arm_once']()" in code:
                self.clients.clear()
            return reply
        self.rig.reply=drop
        with self.assertRaisesRegex(RuntimeError,"link lost"):
            self.run_action("forward")
        self.assertEqual(self.rig.counts,[0,0])
        self.assertEqual(json.loads(self.journal.getvalue())["outcome"],"Unconfirmed")
