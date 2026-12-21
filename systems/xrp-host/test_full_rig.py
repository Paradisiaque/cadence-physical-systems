"""Offline USB sessions for integration tests. Run the real board source against mocks."""

from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_step import Rig


class USBRig:
    """Use rig.open as the XRP factory, and stub controller identity in the test.

    Set auto_user=False for a missed USER press, increments=[0, 35] to simulate
    a silent left encoder, or replace reply(code, output) to lose a response
    after the board has executed a command.
    """

    library = "2.0.0"
    machine = "SparkFun XRP Controller with RP2350"
    name = "simulated-usb"

    def __init__(self, left=.85, right=.85, cm=40):
        rig = Rig(cm)
        self.left, self.right, self.cm = left, right, cm
        self.time, self.board = rig.time, rig.board
        self.powered = False
        self.user_at = None
        self.auto_user = True
        self.board.are_motors_powered.side_effect = lambda: self.powered
        self.board.is_button_pressed.side_effect = self._pressed
        self.get_motor, self.by_port = rig.get_motor, rig.by_port
        self.motors, self.servo = rig.motors, rig.servo
        self.counts = [0, 0]
        self.increments = [30, 30]
        # Bind the synthetic counts to the wiring, independently of the
        # order in which board code requests motors during each USB session.
        for i, port in enumerate((3, 2)):
            motor = self.by_port[port]
            motor.get_position_counts.side_effect = lambda i=i: self.counts[i]
            motor.set_effort.side_effect = lambda effort, i=i: self._effort(i, effort)
        self.imu = Mock()
        self.imu.is_connected.return_value = True
        self.imu.get_acc_gyro_rates.return_value = [[0, 0, 1000], [0, 0, 0]]
        rig.modules["XRPLib.imu"] = SimpleNamespace(
            IMU=SimpleNamespace(get_default_imu=lambda: self.imu))
        self.modules = patch.dict(sys.modules, rig.modules)
        self.globals = {}
        self.commands = []

    def _effort(self, index, effort):
        if effort:
            self.counts[index] += self.increments[index]

    def _pressed(self):
        return self.user_at is not None and 50 <= self.time.now - self.user_at < 125

    def _packet(self):
        return [self.left, self.right, self.cm, self.powered, self._pressed()]

    def __enter__(self):
        self.modules.start()
        return self

    def __exit__(self, *_):
        self.modules.stop()

    @contextmanager
    def open(self):
        if "_pai_xrp" in self.globals:
            raise ConnectionError("XRP already open")
        self.globals["_pai_xrp"] = dict(json=json, board=self.board, time=self.time,
                                        sample=self._packet, __version__=self.library)
        try:
            yield self
        finally:
            self.globals.pop("_pai_xrp", None)

    def sample(self):
        return dict(zip(("left", "right", "cm", "powered", "button"), self._packet()))

    @staticmethod
    def reply(code, output):
        return output

    def execute(self, code, timeout=1.5):
        if "_pai_xrp" not in self.globals:
            raise ConnectionError("XRP closed")
        self.commands.append(code)
        if "arm_once" in code and "def arm_once" not in code and self.auto_user:
            self.user_at = self.time.now
        start = self.time.now
        with redirect_stdout(StringIO()) as stream:
            exec(code, self.globals)
        if self.time.now - start > timeout * 1000:
            raise TimeoutError("No response before deadline")
        return self.reply(code, stream.getvalue().strip())
