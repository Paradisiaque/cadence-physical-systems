"""Simulate the XRP Bluetooth UART, including the raw REPL transaction boundaries."""
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from cadence_xrp.bluetooth import BluetoothXRP, IdentityError, RX, TX, _Port, fingerprint


class Peripheral:
    """Emit notification fragments without interpreting or running uploaded code."""

    chip = "0123456789abcdef"
    mtu_size = 203
    fault = None
    disconnected = False

    def __init__(self):
        self.rx = SimpleNamespace(properties=["write"])
        self.tx = SimpleNamespace(properties=["notify"])
        self.services = SimpleNamespace(get_characteristic={RX: self.rx, TX: self.tx}.get)
        self.writes = []
        self.pending = bytearray()
        self.requests = []

    def client(self, address, *, timeout, disconnected_callback):
        self.lost = disconnected_callback
        return self

    async def connect(self):
        pass

    async def disconnect(self):
        self.disconnected = True
        self.lost(self)

    async def start_notify(self, characteristic, callback):
        assert characteristic is self.tx
        self.notify = callback

    async def write_gatt_char(self, characteristic, data, *, response):
        assert characteristic == RX and response is True
        self.writes.append(bytes(data))
        if self.fault == "disconnect":
            self.lost(self)
            return
        if self.fault == "timeout":
            raise TimeoutError("Missing write acknowledgment")
        if data in (b"\r", b"\x02"):
            self.notify(self.tx, b">>> ")
        elif data == b"\x01":
            self.notify(self.tx, b"raw REPL; CTRL-B to exit\r")
            self.notify(self.tx, b"\n>")
        else:
            self.pending.extend(data)
            if not self.pending.endswith(b"\x04"):
                return
            code = self.pending[:-1].decode()
            self.pending.clear()
            self.requests.append(code)
            if self.fault == "lost_reply":
                self.notify(self.tx, b"OK")
                return
            output = ""
            if "uname().machine" in code:
                output = "SparkFun XRP Controller with RP2350"
            elif "unique_id()" in code:
                output = self.chip
            elif code.startswith("print(_pai_xrp['__version__']"):
                output = "2.0.0"
            elif "['sample']()" in code:
                output = "[0.8,0.7,42,false,false]"
            # Split acknowledgment, payload and merged stdout/stderr delimiters.
            self.notify(self.tx, b"O")
            self.notify(self.tx, b"K" + output[:2].encode())
            self.notify(self.tx, output[2:].encode() + b"\r\n\x04\x04>")


class BluetoothTests(TestCase):
    def setUp(self):
        self.radio = Peripheral()
        self.client = Mock(side_effect=self.radio.client)
        # Even hosts without Bleak installed can exercise the actual transport.
        self.enterContext(patch.dict(sys.modules, {"bleak": SimpleNamespace(BleakClient=self.client)}))
        self.enterContext(patch("cadence_xrp.usb.time.sleep"))
        self.config = dict(name="test-xrp", address="simulated", identity=fingerprint(self.radio.chip))

    def test_split_and_merged_notifications_across_handshake_and_sample(self):
        with BluetoothXRP(self.config) as robot:
            port = robot.port
            self.assertEqual(robot.library, "2.0.0")
            self.assertEqual(robot.sample(), dict(left=.8, right=.7, cm=42, powered=False, button=False))
            self.radio.writes.clear()
            payload = "#" * 400
            robot.execute(payload)
            self.assertEqual(self.radio.writes, [b"#" * 200, b"#" * 200, b"\x04"])
            self.assertEqual(self.radio.requests.count(payload), 1)
        self.assertTrue(self.radio.disconnected)
        self.assertFalse(port.thread.is_alive())

    def test_chip_mismatch_before_sensor_setup(self):
        self.config["identity"] = fingerprint("ffffffffffffffff")
        with self.assertRaises(IdentityError), BluetoothXRP(self.config):
            self.fail("An unidentified controller was accepted")
        self.assertTrue(self.radio.disconnected)
        self.assertFalse(any("XRPLib" in code for code in self.radio.requests))
        self.client.assert_called_once()

    def test_bad_uart_or_insufficient_mtu_closes_connection(self):
        for failure in ("write", "notify", "mtu"):
            with self.subTest(failure=failure):
                self.radio.disconnected = False
                self.radio.rx.properties = [] if failure == "write" else ["write"]
                self.radio.tx.properties = [] if failure == "notify" else ["notify"]
                self.radio.mtu_size = 202 if failure == "mtu" else 203
                with self.assertRaises(ConnectionError):
                    _Port("simulated")
                self.assertTrue(self.radio.disconnected)
                self.assertEqual(self.radio.writes, [])

    def test_notification_overflow_closes_without_using_stale_bytes(self):
        port = _Port("simulated")
        self.addCleanup(port.close)
        data = bytearray(b"abc")
        self.radio.notify(self.radio.tx, data)
        data.clear()
        self.assertEqual(port.read(2), b"ab")
        self.assertGreater(port.received.maxsize, 0)
        for _ in range(port.received.maxsize + 1):
            self.radio.notify(self.radio.tx, b"x")
        self.assertTrue(port.closed.is_set())
        with self.assertRaises(ConnectionError):
            port.read(1)
        with self.assertRaises(ConnectionError):
            port.write(b"test")
        self.assertEqual(self.radio.writes, [])

    def check_failed_write(self, fault, error):
        with BluetoothXRP(self.config) as robot:
            self.radio.writes.clear()
            self.radio.fault = fault
            with self.assertRaises(error):
                robot.execute("#" * 450)
            self.assertTrue(robot.port.closed.is_set())
            with self.assertRaises(ConnectionError):
                robot.execute("#another")
        self.assertEqual(self.radio.writes, [b"#" * 200])
        self.assertTrue(self.radio.disconnected)
        self.client.assert_called_once()

    def test_disconnect_blocks_remaining_fragments_and_cleanup_writes(self):
        self.check_failed_write("disconnect", ConnectionError)

    def test_write_timeout_blocks_remaining_fragments_and_cleanup_writes(self):
        self.check_failed_write("timeout", TimeoutError)

    def test_lost_reply_does_not_replay_or_continue_the_stream(self):
        with BluetoothXRP(self.config) as robot:
            self.radio.writes.clear()
            self.radio.fault = "lost_reply"
            with self.assertRaises(ConnectionError):
                robot.execute("#once", timeout=.01)
            self.assertTrue(robot.port.closed.is_set())
        self.assertEqual(self.radio.writes, [b"#once\x04"])
        self.assertEqual(self.radio.requests.count("#once"), 1)
        self.client.assert_called_once()
