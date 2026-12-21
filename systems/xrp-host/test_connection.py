"""Selector and enrollment checks with temporary bindings and no physical transports."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from uuid import UUID
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from cadence_xrp import __main__, connection as link, hardware


# Synthetic test binding, unrelated to any device.
CHIP = "123456789abcdef0"
CONFIG = dict(name="XRP-" + CHIP[-5:], address=str(UUID(int=1)),
              identity=link.fingerprint(CHIP))
OFF = dict(left=.9, right=.94, cm=42, powered=False, button=False)


class ConnectionTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"CADENCE_XRP_TRANSPORT": "auto"}))
        self.enterContext(link.settings(data=self.root))
        self.enterContext(patch("time.sleep"))
        # Use the actual USB backup's identity check. Keep every port closed.
        def check(robot):
            robot._verify()
            return robot
        self.usb = self.enterContext(patch.object(link.USB, "__enter__", autospec=True, side_effect=check))
        self.chip = self.enterContext(patch.object(link.USB, "chip_id", return_value=CHIP))
        self.sample = self.enterContext(patch.object(link.USB, "sample", return_value=OFF))
        self.command = self.enterContext(patch.object(link.USB, "execute"))
        self.discovery = self.enterContext(patch.object(link, "discover", return_value=CONFIG["address"]))
        self.ble = self.enterContext(patch.object(link, "BluetoothXRP"))
        self.open_radio = self.ble.return_value.__enter__
        self.radio = self.open_radio.return_value
        self.radio.transport = "ble"
        self.radio.config = CONFIG
        self.radio.sample.return_value = OFF

    def provision(self, config=CONFIG):
        path = link.profile(self.root)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(config))

    def test_unbound_auto_uses_usb_and_explicit_ble_refuses(self):
        with link.XRP() as robot:
            self.assertEqual(robot.transport, "usb")
        with self.assertRaisesRegex(ConnectionError, "bind"), link.XRP(mode="ble"):
            self.fail("Cannot open Bluetooth before binding")
        self.usb.assert_called_once()
        self.ble.assert_not_called()
        self.discovery.assert_not_awaited()

    def test_auto_prefers_bound_radio_and_closes_once(self):
        self.provision()
        with link.XRP() as robot:
            self.assertIs(robot, self.radio)
            identity = link.controller_identity(robot)
            self.assertEqual(identity[:3], ("ble", CONFIG["identity"], CONFIG["address"]))
        self.ble.assert_called_once_with(CONFIG)
        self.radio.close.assert_called_once()
        self.usb.assert_not_called()

    def test_only_opening_failure_permits_a_verified_fallback(self):
        self.provision()
        for failure in (TimeoutError(), ImportError(), ConnectionError()):
            self.open_radio.side_effect = failure
            with link.XRP() as robot:
                self.assertEqual(robot.transport, "usb")
                self.assertTrue(robot.verified)
                self.assertIn("backup", robot.transport_note)
        self.assertEqual(self.chip.call_count, 3)
        self.chip.return_value = "aaaaaaaaaaaaaaaa"
        with self.assertRaises(link.IdentityError), link.XRP():
            self.fail("USB fallback accepted a different board")

    def test_bad_binding_or_radio_identity_never_triggers_fallback(self):
        for bad in ({}, dict(CONFIG, name="other"), dict(CONFIG, address=""),
                    dict(CONFIG, identity="wrong")):
            self.provision(bad)
            with self.assertRaises(link.IdentityError), link.XRP():
                self.fail("Broken binding accepted")
        self.ble.assert_not_called()
        self.provision()
        self.open_radio.side_effect = link.IdentityError("different chip")
        with self.assertRaises(link.IdentityError), link.XRP():
            self.fail("Wrong controller accepted")
        self.usb.assert_not_called()

    def test_transaction_failure_closes_radio_without_retry_or_fallback(self):
        self.provision()
        self.radio.execute.side_effect = TimeoutError("uncertain")
        with self.assertRaisesRegex(TimeoutError, "uncertain"), link.XRP() as robot:
            robot.execute("print('one request')")
        self.ble.assert_called_once()
        self.radio.execute.assert_called_once()
        self.radio.close.assert_called_once()
        self.usb.assert_not_called()

    def test_power_change_pins_both_links_and_restores_context_on_failure(self):
        self.provision()
        self.open_radio.side_effect = ConnectionError("offline")
        with self.assertRaisesRegex(ConnectionError, "offline"), link.same_link(("ble",)), link.XRP():
            self.fail("A pinned Bluetooth session used USB")
        self.usb.assert_not_called()
        with link.same_link(("usb",)), link.XRP() as robot:
            self.assertTrue(robot.verified)
            with patch("cadence_xrp.attended.controller_identity", return_value=("board",)):
                self.assertEqual(link.controller_identity(robot), ("usb", "board"))
        self.ble.assert_called_once()
        self.assertEqual(link.preference(), "auto")

    def test_settings_nest_and_scope_data_and_mode(self):
        self.provision()
        os.environ["CADENCE_XRP_TRANSPORT"] = "usb"
        self.assertEqual(link.preference(), "usb")
        with link.settings(data=self.root / "other", mode="ble"):
            self.assertIsNone(link.enrolled())
            with link.settings(mode="auto"):
                self.assertEqual(link.preference(), "auto")
            self.assertEqual(link.preference(), "ble")
        self.assertEqual(link.enrolled(), CONFIG)
        self.assertEqual(link.preference(), "usb")
        with self.assertRaises(ValueError):
            link.XRP(mode="unsupported")

    def test_bind_via_cli_writes_verified_profile_after_two_off_checks(self):
        args = ["cadence-xrp", "--data", str(self.root), "bind"]
        with patch("sys.argv", args), redirect_stdout(StringIO()) as output:
            __main__.main()
        self.sample.assert_called_once()
        self.command.assert_called_once()
        self.discovery.assert_awaited_once_with(CONFIG["name"])
        self.ble.assert_called_once_with(CONFIG)
        self.radio.sample.assert_called_once()
        self.assertEqual(link.enrolled(), CONFIG)
        self.assertEqual(link.profile().stat().st_mode & 0o077, 0)
        self.assertNotIn(CHIP, link.profile().read_text())
        self.assertNotIn(CONFIG["address"], output.getvalue())

    def test_unsafe_bind_preserves_previous_profile(self):
        original = dict(CONFIG, identity=link.fingerprint("different"))
        self.provision(original)
        for state in (dict(OFF, powered=True), dict(OFF, button=True)):
            self.sample.return_value = state
            with self.assertRaises(RuntimeError):
                link.bind(self.root)
        self.discovery.assert_not_awaited()
        self.command.assert_not_called()
        self.sample.return_value = OFF
        for state in (dict(OFF, powered=True), dict(OFF, button=True)):
            self.radio.sample.return_value = state
            with self.assertRaises(RuntimeError):
                link.bind(self.root)
            self.assertEqual(link.enrolled(), original)
        self.open_radio.side_effect = link.IdentityError("wrong board")
        with self.assertRaises(link.IdentityError):
            link.bind(self.root)
        self.assertEqual(link.enrolled(), original)

    def test_handoff_restores_stream_and_only_clears_idle_duplicate_output(self):
        class BLEUARTStream:
            pass
        stream = BLEUARTStream()
        stream._uart = SimpleNamespace(_connections={1})
        stream._tx_buf, stream._tx_buf_index = bytearray(b"old"), 3
        with patch.object(os, "dupterm", create=True, return_value=stream) as terminal:
            with self.assertRaisesRegex(RuntimeError, "other Bluetooth"):
                exec(link._HANDOFF, {})
            terminal.assert_called_with(stream, 0)
            self.assertEqual((stream._tx_buf, stream._tx_buf_index), (b"old", 3))
            stream._uart._connections.clear()
            exec(link._HANDOFF, {})
            terminal.assert_called_with(stream, 0)
            self.assertEqual((stream._tx_buf, stream._tx_buf_index), (b"", 0))

    def test_cli_transport_and_data_reach_power_off_observer(self):
        def sample():
            self.assertEqual(link.preference(), "ble")
            self.assertEqual(link.profile(), self.root / "other" / "connection" / "xrp.json")
            return OFF
        sample.transport, sample.transport_note = "ble", "simulated"
        args = ["cadence-xrp", "--transport", "ble", "--data", str(self.root / "other"),
                "observe", "--frames", "1"]
        with patch.object(hardware, "power_off") as power, patch("sys.argv", args), \
                redirect_stdout(StringIO()) as output:
            power.return_value.__enter__.return_value = sample
            __main__.main()
        power.assert_called_once_with(self.root / "other")
        self.assertIn('"transport": "ble"', output.getvalue())
        self.assertEqual(link.preference(), "auto")

    def test_sense_reads_on_battery_without_actuator_setup(self):
        self.provision()
        self.radio.sample.return_value = dict(OFF, powered=True)
        self.radio.transport_note = "Bluetooth Low Energy"
        args = ["cadence-xrp","--data",str(self.root),"--transport","ble","sense","--frames","1"]
        with patch("sys.argv",args), redirect_stdout(StringIO()) as output:
            __main__.main()
        row = json.loads(output.getvalue())
        self.assertTrue(row["powered"])
        self.assertEqual(row["transport"],"ble")
        self.radio.execute.assert_not_called()
        self.radio.sample.assert_called_once()
        self.usb.assert_not_called()
