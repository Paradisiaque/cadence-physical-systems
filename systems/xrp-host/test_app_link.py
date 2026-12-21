"""Exercise the lab's connection lifecycle using only temporary files and fake links."""
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, mock

import app
from cadence_xrp.connection import profile, settings


class LabLinkTests(TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(settings(data=self.root,mode="auto"))
        self.enterContext(mock.patch.object(app,"MODEL",self.root/"distance.npz"))
        self.link=self.enterContext(mock.patch.object(app,"XRP"))
        self.robot=self.link.return_value.__enter__.return_value
        self.robot.transport="ble"
        self.robot.transport_note="Bluetooth Low Energy"
        self.robot.sample.return_value=dict(left=.3,right=.4,cm=40.,powered=False,button=False)
        self.bench=app.Bench(self.root)
        self.addCleanup(self.bench.close)

    def enroll(self):
        path=profile(self.root)
        path.parent.mkdir()
        path.touch()

    def delayed_open(self):
        self.enroll()
        entered,release=Event(),Event()

        def wait():
            entered.set()
            if not release.wait(3):
                raise TimeoutError("Test did not release the fake connection.")
            return self.robot

        self.link.return_value.__enter__.side_effect=wait
        self.addCleanup(release.set)
        pending=self.bench.state()
        self.assertFalse(pending["connected"])
        self.assertIsNone(pending["transport"])
        self.assertIn("Bluetooth",pending["transport_note"])
        self.assertTrue(entered.wait(2))
        return release

    def finish_open(self):
        self.bench.opening.join(2)
        self.assertFalse(self.bench.opening.is_alive())

    def test_pending_is_shared_and_reserves_the_controller(self):
        release=self.delayed_open()
        with self.bench.gate.open("a+") as gate, self.assertRaises(BlockingIOError):
            fcntl.flock(gate,fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertFalse(self.bench.prep_state()["connected"])
        self.robot.sample.assert_not_called()
        self.link.assert_called_once()
        self.bench.last_poll=0
        release.set()
        self.finish_open()
        app.Server.service_actions(SimpleNamespace(bench=self.bench))
        self.robot.close.assert_not_called()
        for read in (self.bench.state,self.bench.prep_state):
            result=read()
            self.assertTrue(result["connected"])
            self.assertEqual(result["transport"],"ble")
            self.assertEqual(result["transport_note"],"Bluetooth Low Energy")
            json.dumps(result,allow_nan=False)
        with self.bench.gate.open("a+") as gate:
            fcntl.flock(gate,fcntl.LOCK_EX | fcntl.LOCK_NB)
            blocked=self.bench.state()
            self.assertFalse(blocked["connected"])
            self.assertIsNone(blocked["transport"])
            self.assertFalse(self.bench.history)
            self.robot.close.assert_called_once()

    def test_idle_pending_open_releases_late_connection(self):
        release=self.delayed_open()
        self.bench.last_poll=0
        app.Server.service_actions(SimpleNamespace(bench=self.bench))
        self.bench.close()
        release.set()
        self.finish_open()
        self.robot.close.assert_called_once()
        self.robot.sample.assert_not_called()
        self.assertIsNone(self.bench.robot)

    def test_selected_backup_and_failed_sample_do_not_replay(self):
        self.enroll()
        self.robot.transport="usb"
        self.robot.transport_note="USB backup · Bluetooth unavailable."
        self.bench.state()
        self.finish_open()
        result=self.bench.prep_state()
        self.assertEqual(result["transport"],"usb")
        self.assertIn("backup",result["transport_note"])
        self.bench.history.clear()
        self.robot.sample.side_effect=ConnectionError("Lost link")
        result=self.bench.state()
        self.assertFalse(result["connected"])
        self.assertIsNone(result["transport"])
        self.assertEqual(self.bench.state()["message"],"Lost link")
        self.link.assert_called_once()
        self.robot.close.assert_called_once()
        self.assertEqual(self.robot.sample.call_count,2)

    def test_open_failure_uses_existing_retry_delay(self):
        self.enroll()
        self.link.return_value.__enter__.side_effect=ConnectionError("No XRP")
        self.bench.state()
        self.finish_open()
        for _ in range(2):
            result=self.bench.state()
            self.assertFalse(result["connected"])
            self.assertIsNone(result["transport"])
            self.assertEqual(result["message"],"No XRP")
        self.link.assert_called_once()

    def test_unbound_and_forced_usb_open_synchronously(self):
        self.robot.transport="usb"
        self.robot.transport_note="USB selected."
        self.assertEqual(self.bench.state()["transport"],"usb")
        self.bench.close()
        self.enroll()
        with settings(mode="usb"):
            self.assertEqual(self.bench.state()["transport"],"usb")
        self.assertIsNone(self.bench.opening)
