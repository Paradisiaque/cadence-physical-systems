"""Exercise the board IMU code in memory with a simulated XRPLib."""
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from cadence_xrp.imu import IMU_SOURCE


class IMUTests(TestCase):
    def setUp(self):
        self.board = Mock(spec=["are_motors_powered", "is_button_pressed"])
        self.board.are_motors_powered.return_value = False
        self.board.is_button_pressed.return_value = False
        self.sensor = Mock(spec=["is_connected", "get_acc_gyro_rates"])
        self.sensor.is_connected.return_value = True
        self.default = Mock(return_value=self.sensor)
        imu = SimpleNamespace(IMU=SimpleNamespace(get_default_imu=self.default))
        self.enterContext(patch.dict(sys.modules, {"XRPLib": SimpleNamespace(), "XRPLib.imu": imu}))
        env = {"board": self.board}
        exec(IMU_SOURCE, env)
        self.install = env["install_imu"]
        self.sample = env["sample_imu"]

    def test_explicit_install_and_single_burst_per_frame(self):
        with self.assertRaisesRegex(RuntimeError, "setup required"):
            self.sample()
        self.default.assert_not_called()
        self.install()
        self.default.assert_called_once_with()
        self.sensor.get_acc_gyro_rates.return_value = [[250, -500, 1000], [12500, -3000, 0]]
        first = self.sample()
        self.sensor.get_acc_gyro_rates.assert_called_once_with()
        self.assertEqual(first, [.25, -.5, 1., 12.5, -3., 0.])
        # XRPLib reuses the same mutable array for later readings.
        self.sensor.get_acc_gyro_rates.return_value[1][0] = -250.5
        self.assertAlmostEqual(self.sample()[3], -.2505)
        self.assertEqual(first[3], 12.5)

    def test_unsafe_or_unknown_setup_does_not_initialize(self):
        for power, pressed in [(True, False), (False, True), (None, False), (False, None)]:
            with self.subTest(power=power, pressed=pressed):
                self.board.are_motors_powered.return_value = power
                self.board.is_button_pressed.return_value = pressed
                with self.assertRaisesRegex(RuntimeError, "power OFF"):
                    self.install()
        self.default.assert_not_called()

    def test_changed_switch_or_button_during_setup_invalidates_sensor(self):
        for switch in [self.board.are_motors_powered, self.board.is_button_pressed]:
            self.install()
            switch.side_effect = [False, True]
            with self.assertRaisesRegex(RuntimeError, "power OFF"):
                self.install()
            with self.assertRaisesRegex(RuntimeError, "setup required"):
                self.sample()
            switch.side_effect = None

    def test_device_identity_and_read_failures(self):
        self.sensor.is_connected.return_value = False
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.install()
        with self.assertRaisesRegex(RuntimeError, "setup required"):
            self.sample()
        self.sensor.is_connected.return_value = True
        self.install()
        self.sensor.get_acc_gyro_rates.side_effect = OSError("I2C")
        with self.assertRaisesRegex(OSError, "I2C"):
            self.sample()

    def test_malformed_axes_fail_closed(self):
        self.install()
        for gyro in ([0, 0], [0, 0, None], [0, True, 0], [float("nan"), 0, 0], [0, 0, float("inf")]):
            with self.subTest(gyro=gyro):
                self.sensor.get_acc_gyro_rates.return_value = [[0, 0, 1000], gyro]
                with self.assertRaises(ValueError):
                    self.sample()
