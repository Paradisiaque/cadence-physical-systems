"""Full XRP telemetry and one-shot transport. Board code lives only in RAM."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import secrets
import time

from .attended import CLEAR_WHEELS
from .guards import features, valid
from .imu import IMU_SOURCE
from .network import encode
from .usb import reading
from .connection import XRP, settings
from .ble_guard import guarded_source
from .xrp_step import WHEEL_PORTS


# The base dashboard's sample() remains sensor-only. This opt-in adapter also
# uses XRPLib's encoded motors, which initialize PWM even to read the counters.
_TELEMETRY = f"""
from XRPLib.encoded_motor import EncodedMotor
def wheel_counts():
    return [EncodedMotor.get_default_encoded_motor(i).get_position_counts() for i in {WHEEL_PORTS!r}]

def telemetry(row=None):
    if row is None:
        row = sample()
    return [row, sample_imu(), wheel_counts()]

def completed(result):
    before, after, delta = result
    try:
        axes = sample_imu()
    except (OSError, ValueError):
        axes = None
    return [before, [after, axes, wheel_counts()], delta]
"""


@contextmanager
def reserve(data):
    """Share the original lab's controller lock and allow the viewer time to yield."""
    root = Path(data)
    root.mkdir(exist_ok=True, parents=True)
    with settings(data=root), (root/"motion.lock").open("a+") as gate:
        deadline = time.monotonic() + (20 if (root/"connection"/"xrp.json").is_file() else 2)
        while True:
            try:
                fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Another session is using the XRP.") from exc
                time.sleep(.05)
        time.sleep(2.6)
        yield


def _counts(values):
    if (not isinstance(values, list) or len(values) != 2
            or any(type(v) is not int or abs(v) > 2**31 for v in values)):
        raise ValueError("Invalid XRP encoder packet.")
    return values


class _Session:
    """The only transition to powered sampling reuses the off-session's objects."""

    def __init__(self, robot):
        self.robot = robot
        if robot.library != "2.0.0":
            raise RuntimeError("Full telemetry expects XRPLib 2.0.0.")
        self.last = None

    def _call(self, expr, timeout=2):
        text = self.robot.execute(f"print(_pai_xrp['json'].dumps({expr}))", timeout=timeout)
        return json.loads(text)

    def prepare(self):
        if self.robot.execute(f"exec({CLEAR_WHEELS!r},_pai_xrp)", timeout=4) != "wheels at zero":
            raise RuntimeError("Power-off wheel zeroing was not confirmed.")
        source = IMU_SOURCE + "\ninstall_imu()\n" + _TELEMETRY
        self.robot.execute(f"exec({source!r},_pai_xrp)", timeout=5)
        self.last = self.counts()

    def counts(self):
        return _counts(self._call("_pai_xrp['wheel_counts']()"))

    def pause(self):
        # A fresh nonce identifies this power-off setup. No movement routine
        # has been installed. A controller reset invalidates this handoff.
        token = secrets.token_hex(16)
        self.robot.execute(f"_pai_prepared=({token!r},_pai_xrp)")
        return token, self.last

    def resume(self, handoff):
        token, baseline = handoff
        if self.robot.execute(
            "_pai_xrp['handoff']=globals().pop('_pai_prepared')\n"
            f"if _pai_xrp['handoff'][0]!={token!r}: raise RuntimeError('Setup changed')\n"
            "_pai_xrp=_pai_xrp['handoff'][1]\nprint('resumed')"
        ) != "resumed":
            raise RuntimeError("Power-off setup lost.")
        self.last = self.counts()
        if self.last != baseline:
            raise RuntimeError("Encoder movement during the power change.")

    def _decode(self, packet, *, post=False):
        raw, imu, counts = packet
        row = reading(raw)
        counts = _counts(counts)
        row.update(imu=imu, encoder_counts=counts,
                   delta_encoder_counts=[a-b for a, b in zip(counts, self.last, strict=True)])
        if not valid(row) or imu is None:
            if not post:
                raise ValueError("Missing XRP sensor data.")
            # Preserve the completed pulse and encoder evidence on a lost echo.
            row["sensor_error"] = "Incomplete post-action telemetry."
        else:
            encode(row)
        self.last = counts
        return row

    def sample(self):
        return self._decode(self._call("_pai_xrp['telemetry']()"))

    def arm_once(self):
        source = Path(__file__).with_name("xrp_step.py").read_text()
        source = guarded_source(self.robot, source)
        self.robot.execute(f"exec({source!r},_pai_xrp)")
        print("Press and release USER within 8 seconds, then move clear. Switch off to abort.", flush=True)
        return self._decode(self._call("_pai_xrp['telemetry'](_pai_xrp['arm_once']())", timeout=11))

    def run_once(self, action, port, degrees, row, bounds):
        args = repr((action, port, degrees, features(row), bounds, row["encoder_counts"]))
        pre, post, counts = self._call(f"_pai_xrp['completed'](_pai_xrp['run_once'](*{args}))", timeout=3)
        before, after = reading(pre), self._decode(post, post=True)
        if not valid(before):
            raise ValueError("Invalid pre-command reading.")
        if action == "signal":
            if counts is not None:
                raise ValueError("Unexpected wheel response to arm command.")
            after["commanded_degrees"] = degrees
        else:
            # Use the counters bracketing the actual pulse and coast, excluding
            # the earlier approval interval. Never infer wheel travel.
            after["delta_encoder_counts"] = _counts(counts)
        after["previous"] = action
        return before, after


@contextmanager
def sensors(data="data"):
    """Read sonar, both reflectance channels, switch and USER. No drivers for motion."""
    with reserve(data), XRP() as robot:
        def sample():
            return robot.sample()

        sample.transport = robot.transport
        sample.transport_note = robot.transport_note
        yield sample


@contextmanager
def power_off(data="data"):
    """Provide full telemetry with power off. No movement routine is loaded."""
    with reserve(data), XRP() as robot:
        session = _Session(robot)
        session.prepare()

        def sample():
            row = session.sample()
            if row["powered"] or row["button"]:
                raise RuntimeError("Keep motor power off and USER released.")
            return row

        sample.transport = getattr(robot, "transport", "usb")
        sample.transport_note = getattr(robot, "transport_note", "")
        yield sample
