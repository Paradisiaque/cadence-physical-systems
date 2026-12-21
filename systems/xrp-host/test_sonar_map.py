"""Exercise the board scan, fixed-pivot map and viewer with synthetic inputs only."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import sensor_lab
from sonar_map import Scan, Scanner, ScanArchive


class Offline(TestCase):
    def setUp(self):
        for target in ("serial.Serial", "socket.create_connection", "sensor_lab.urlopen"):
            self.enterContext(mock.patch(target, side_effect=AssertionError("Unexpected live I/O")))


class ScannerTests(Offline):
    def setUp(self):
        super().setUp()
        self.imu = mock.Mock(spec_set=["is_connected", "get_yaw", "get_acc_rates"])
        self.imu.is_connected.return_value = True
        self.imu.get_yaw.return_value = -381.5
        self.imu.get_acc_rates.return_value = [4, -7, 1001]
        imu = SimpleNamespace(IMU=SimpleNamespace(get_default_imu=lambda: self.imu))
        self.enterContext(mock.patch.dict(sys.modules, {
            "XRPLib": SimpleNamespace(), "XRPLib.imu": imu,
            "XRPLib.encoded_motor": None, "XRPLib.servo": None,
        }))
        self.board = mock.Mock(spec_set=["is_button_pressed"])
        self.board.is_button_pressed.return_value = False
        self.sample = mock.Mock(return_value=[.31, .42, 11.5, True, False])
        namespace = {"_pai_xrp": dict(json=json, board=self.board, sample=self.sample)}

        def execute(code, timeout=None):
            with redirect_stdout(StringIO()) as out:
                exec(code, namespace)
            return out.getvalue().strip()

        self.robot = SimpleNamespace(library="2.0.0", execute=mock.Mock(side_effect=execute))

    def test_board_reads_only_sensors_and_each_setup_has_a_new_origin(self):
        scanner = Scanner(self.robot)
        row = scanner.sample()
        self.assertEqual(row, dict(left=.31, right=.42, cm=11.5, powered=True, button=False,
                                   imu_yaw=-381.5, level=True, scan_id=scanner.scan_id))
        self.sample.assert_called_once_with()
        self.assertEqual(self.imu.method_calls, [
            mock.call.is_connected(), mock.call.get_yaw(), mock.call.get_acc_rates()])
        self.sample.return_value = [.3, .4, 65535, False, False]
        self.assertIsNone(scanner.sample()["cm"])
        self.assertNotEqual(Scanner(self.robot).scan_id, scanner.scan_id)

    def test_setup_refuses_wrong_version_held_user_or_missing_imu(self):
        self.robot.library = "1.0.0"
        with self.assertRaises(RuntimeError):
            Scanner(self.robot)
        self.robot.execute.assert_not_called()
        self.robot.library = "2.0.0"
        self.board.is_button_pressed.return_value = True
        with self.assertRaises(RuntimeError):
            Scanner(self.robot)
        self.board.is_button_pressed.return_value = False
        self.imu.is_connected.return_value = False
        with self.assertRaises(RuntimeError):
            Scanner(self.robot)
        self.sample.assert_not_called()

    def test_tilt_and_invalid_axes(self):
        scanner = Scanner(self.robot)
        for xyz in ([155, 0, 1000], [0, -155, 1000], [0, 0, 850], [0, 0, 1150]):
            self.imu.get_acc_rates.return_value = xyz
            self.assertFalse(scanner.sample()["level"])
        for yaw, x in ((True, 0), (float("nan"), 0), (0, float("inf")), (0, None)):
            self.imu.get_yaw.return_value = yaw
            self.imu.get_acc_rates.return_value = [x, 0, 1000]
            with self.assertRaises(ValueError):
                scanner.sample()


class ScanTests(Offline):
    def setUp(self):
        super().setUp()
        self.scan = Scan()
        self.now = datetime(2000, 1, 1, tzinfo=timezone.utc)
        self.clock = self.enterContext(mock.patch("sonar_map.datetime", wraps=datetime))
        self.frame = 0

    def row(self, yaw=358., cm=40., *, dt=.2, **changes):
        self.now += timedelta(seconds=dt)
        self.clock.now.return_value = self.now
        self.frame += 1
        row = dict(scan_id="A", transport="ble", connected=True, powered=True, button=False,
                   level=True, imu_yaw=yaw, cm=cm, time=self.now.isoformat(), age_ms=10,
                   left=.4, right=.5, frame=self.frame, stand=False)
        return dict(row, **changes)

    def test_relative_clockwise_bearings_wrap_and_replace_sector(self):
        self.scan.update(self.row())
        self.scan.update(self.row(364, 30))
        self.scan.update(self.row(358, 11))
        self.scan.update(self.row(352, 25))
        self.scan.update(self.row(351.95, 26))  # Below the stationary drift threshold.
        viewed = self.scan.packet()
        self.assertTrue(viewed["live"])
        self.assertEqual(viewed["bins"], 120)
        self.assertEqual(viewed["points"], [[0, 11], [6, 26], [354, 30]])
        self.assertEqual(viewed["yaw"], 6)

    def test_no_echo_clears_only_the_current_bearing(self):
        for missing in (None, 65535, 1.99, 401, float("nan")):
            with self.subTest(missing=missing):
                self.scan.update(self.row())
                self.scan.update(self.row(352, 11))
                self.scan.update(self.row(352, missing))
                viewed = self.scan.packet()
                self.assertTrue(viewed["live"])
                self.assertIsNone(viewed["cm"])
                self.assertEqual(viewed["points"], [[0, 40]])
                json.dumps(viewed, allow_nan=False)

    def test_session_power_transport_and_long_gap_restart_at_zero(self):
        for change in (dict(scan_id="B"), dict(powered=False), dict(transport="usb"), dict(dt=1.01)):
            with self.subTest(change=change):
                self.scan.update(self.row())
                self.scan.update(self.row(352, 10))
                self.scan.update(self.row(100, 33, **change))
                self.assertEqual(self.scan.packet()["points"], [[0, 33]])

    def test_duplicate_is_ignored_and_bad_frames_break_continuity(self):
        for change in (dict(age_ms=500), dict(age_ms=-1), dict(button=True), dict(level=False),
                       dict(connected=False), dict(scan_id=None), dict(imu_yaw=320),
                       dict(imu_yaw=float("inf")), dict(dt=-.1), dict(age_seconds=.5),
                       dict(age_seconds=-.11)):
            with self.subTest(change=change):
                row = self.row()
                self.scan.update(row)
                self.scan.update(dict(row, cm=17))
                self.assertEqual(self.scan.packet()["cm"], 40)
                bad = self.row(**change)
                if "age_seconds" in change:
                    bad["time"] = (self.now - timedelta(seconds=change["age_seconds"])).isoformat()
                self.scan.update(bad)
                packet = self.scan.packet()
                self.assertFalse(packet["live"])
                self.assertIsNone(packet["cm"])
                self.assertIsNone(packet["yaw"])
                self.assertEqual(packet["points"], [[0, 40]])
                self.scan.update(self.row(123, 22))
                self.assertEqual(self.scan.packet()["points"], [[0, 22]])
                self.scan.gap()

    def test_malformed_source_loses_live_status(self):
        for change in (dict(time="N/A"), dict(time="2000-01-01T10:00:00"), dict(time=None),
                       dict(age_ms=None),dict(transport=None),dict(powered=None)):
            self.scan.update(self.row())
            self.scan.update(self.row(**change))
            self.assertFalse(self.scan.live)
            self.assertIsNone(self.scan.cm)

    def test_rapid_turn_ignores_echo_and_preserves_heading(self):
        self.scan.update(self.row())
        self.scan.update(self.row(338, 50))
        self.assertIsNone(self.scan.cm)
        self.scan.update(self.row(336, 27))
        self.assertEqual(self.scan.packet()["points"], [[0,40],[22,27]])

    def test_widest_scan_survives_a_reset_and_restart(self):
        root = self.enterContext(TemporaryDirectory())
        archive = ScanArchive(root)
        self.scan.update(self.row())
        self.scan.update(self.row(354, 26))
        archive.record(self.scan.packet(), "ble")
        self.scan.gap()
        self.scan.update(self.row(100, 15))
        new = ScanArchive(root)
        new.record(self.scan.packet(), "ble")
        record = json.loads(new.path.read_text())
        self.assertEqual(record["points"], [[0,40],[4,26]])
        self.assertNotIn("scan_id",record)

    def test_viewer_reset_no_echo_and_stalled_worker(self):
        app = sensor_lab.Service(self.enterContext(TemporaryDirectory()), tracking=True)
        stream = mock.Mock(history=[], segment=1, mode="test", seq=0, revision=0, saved_at=0,
                           updates=0, delta_seq=0, latest=None, graph=None, delta=[])

        def publish_one(row):
            app.stop.clear()
            with mock.patch.object(sensor_lab, "Stream", return_value=stream), \
                 mock.patch.object(sensor_lab, "read_lab", return_value=row), \
                 mock.patch.object(app.stop, "wait", side_effect=lambda _: app.stop.set()):
                app.sample()
            return app.snapshot("")

        app.scan.update(self.row())
        app.control("reset-map")
        snapshot = publish_one(self.row(70, 11.5))
        self.assertEqual(snapshot["map"]["points"], [[0, 11.5]])
        self.assertTrue(snapshot["powered"])
        no_echo = publish_one(self.row(64, None))
        self.assertTrue(no_echo["map"]["live"])
        self.assertIsNone(no_echo["map"]["cm"])
        self.assertEqual(no_echo["proposal"], "Wait")
        stream.accept.assert_called_once()
        with mock.patch.object(sensor_lab, "monotonic", return_value=app.updated + 2):
            stale = app.snapshot("")
        self.assertFalse(stale["map"]["live"])
        self.assertIsNone(stale["map"]["yaw"])
        self.assertEqual(stale["map"]["points"], [[0, 11.5]])
        for action in ("forward", "signal", "arm", "drive"):
            with self.assertRaises(ValueError):
                app.control(action)
