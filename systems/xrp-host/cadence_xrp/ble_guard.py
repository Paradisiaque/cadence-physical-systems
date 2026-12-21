"""BLE-only interlocks for one temporary XRP session.

Execute GUARD_SOURCE in the step program's namespace before arming. The BLE
transport supplies a nonblocking link_alive() tied to the original connection.
The guard polls the local link state and latches a reported loss until a new
session. Radio loss can precede the controller's disconnect notification, so
the original on-board time limits and unconditional stop/release remain vital.
"""

GUARD_SOURCE = """
if "_ble_failed" in globals() or armed_time is not None:
    armed_time = prepared_wheels = None
    raise RuntimeError("Invalid BLE guard setup")
_ble_failed = False

def check_link():
    global _ble_failed, armed_time, prepared_wheels
    alive = False
    try:
        alive = not _ble_failed and link_alive() is True
    except Exception:
        pass
    finally:
        if not alive:
            _ble_failed = True
            armed_time = prepared_wheels = None
    if not alive:
        raise RuntimeError("BLE link lost")

def _ble_read(fn):
    def read():
        check_link()
        value = fn()
        check_link()
        return value
    return read

if "__name__" not in globals():
    __name__ = "xrp_ble"

class _BLEBoard:
    def __init__(self, original):
        self.is_button_pressed = _ble_read(original.is_button_pressed)
        self.are_motors_powered = _ble_read(original.are_motors_powered)

class _BLEMotor:
    def __init__(self, motor):
        self.motor = motor
        self.get_position_counts = _ble_read(motor.get_position_counts)

    def set_speed(self, value):
        if value:
            check_link()
        self.motor.set_speed(value)

    def set_effort(self, value):
        if value:
            check_link()
        self.motor.set_effort(value)

_ble_pair = _ble_read(_wheel_pair)
def _wheel_pair():
    a, b = _ble_pair()
    return _BLEMotor(a), _BLEMotor(b)

board = _BLEBoard(board)
sample = _ble_read(sample)
if "wheel_counts" in globals():
    wheel_counts = _ble_read(wheel_counts)
if "sample_imu" in globals():
    sample_imu = _ble_read(sample_imu)
if prepared_wheels is not None:
    prepared_wheels = (_BLEMotor(prepared_wheels[0]), _BLEMotor(prepared_wheels[1]), prepared_wheels[2])
check_link()
"""

# Capture the stock dupterm stream without replacing its IRQ handler. Hold only
# the connection set, not the stream or any IMU or motor objects, across polls.
_LINK_SOURCE = """
from os import dupterm
_uart_stream = dupterm(None, 0)
if _uart_stream is None:
    raise RuntimeError("Missing Bluetooth console")
dupterm(_uart_stream, 0)
_ble_clients = _uart_stream._uart._connections
if len(_ble_clients) != 1:
    raise RuntimeError("Expected one Bluetooth controller")
_ble_peer = tuple(_ble_clients)[0]
def link_alive():
    return len(_ble_clients) == 1 and _ble_peer in _ble_clients
"""


def guarded_source(robot, source):
    """Apply to the RAM program only, leaving the verified USB sources untouched."""
    if getattr(robot, "transport", None) != "ble":
        return source
    return source + "\n" + _LINK_SOURCE + GUARD_SOURCE
