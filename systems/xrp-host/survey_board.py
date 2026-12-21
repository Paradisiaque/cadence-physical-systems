"""RAM program for the short, supervised Bluetooth steering checkout.

The host prepends the existing physical start protocol, scanner and link guard.
This program owns one expiring permit. No action is queued on the XRP.
"""
from machine import Pin

_cancelled = False
_started = False
_permit = None
_driver = None
_origin = None
_start = None
_window_ms = 5000


def _cancel(_pin):
    global _cancelled
    _cancelled = True


def _zero():
    if _driver:
        try:
            _driver[0].set_effort(0)
        finally:
            _driver[1].set_effort(0)


def finish_survey():
    global _permit, _cancelled
    _permit = None
    _cancelled = True
    try:
        _zero()
    finally:
        if _started:
            _user_pin.irq(handler=None)


def prepare_survey():
    global _driver, _permit
    if _started or _driver is not None or WHEEL_PORTS != (3, 2):
        _permit = None
        raise RuntimeError("Invalid setup")
    check_switch()
    _driver = _wheel_pair()
    try:
        for motor in _driver:
            motor.set_speed(0)
    finally:
        _zero()
    check_switch()
    return _counts()


def _counts():
    return [_driver[0].get_position_counts(), _driver[1].get_position_counts()]


def _check():
    if _cancelled:
        raise RuntimeError("Cancelled")
    check_switch()
    if _cancelled:
        raise RuntimeError("Cancelled")
    if _start is not None and not 0 <= time.ticks_diff(time.ticks_ms(), _start) < _window_ms:
        raise RuntimeError("Session expired")


def _observe(packet=None):
    _check()
    row = sample() if packet is None else packet
    yaw = _map_imu.get_yaw()
    x, y, z = _map_imu.get_acc_rates()
    if not (abs(x) < 155 and abs(y) < 155 and 850 < z < 1150 and abs(yaw) < 100000):
        raise RuntimeError("Tilt or IMU")
    _check()
    return [row, yaw, _counts(), time.ticks_ms()]


def _clear(frame):
    row = frame[0]
    return (row[3] is True and row[4] is False and row[2] is not None
            and 40 <= row[2] <= 100 and .47581 <= row[0] <= .63577
            and .52196 <= row[1] <= .68192)


def begin_survey(baseline):
    global _started, _permit, _origin, _start, armed_time
    if _started or _cancelled or _driver is None:
        _permit = None
        raise RuntimeError("Start refused")
    _started = True
    row = arm_once()
    _start = armed_time
    armed_time = None
    _user_pin.irq(trigger=Pin.IRQ_FALLING, handler=_cancel)
    frame = _observe(row)
    if frame[2] != baseline:
        raise RuntimeError("Setup changed, encoder counts " + str(baseline) + " to " + str(frame[2]))
    if not _clear(frame):
        raise RuntimeError("Setup changed, sensor values " + str(frame[0]))
    _origin = frame[1]
    _permit = (0, frame)
    return frame


def survey_step(index, action):
    global _permit
    # Consume first. A failure, duplicate or lost response cannot repeat a pulse.
    ticket = _permit
    _permit = None
    if ticket is None or type(index) is not int or index != ticket[0] or not 0 <= index < 3:
        raise RuntimeError("No active permission")
    previous = ticket[1]
    if action != ("left", "right", "forward")[index]:
        raise RuntimeError("Out of sequence")
    _check()
    if not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < 400:
        raise RuntimeError("Expired decision")
    before = _observe()
    row, yaw, base, ticks = before
    if (not _clear(before) or base != previous[2] or abs(yaw-previous[1]) > .6
            or abs(row[2]-previous[0][2]) > 3
            or abs(row[0]-previous[0][0]) > .05 or abs(row[1]-previous[0][1]) > .05):
        raise RuntimeError("Scene changed")
    if index == 2 and (abs(yaw-_origin) > 2 or max(row[2],previous[0][2]) > 49.039):
        raise RuntimeError("Outside forward envelope")
    if not 0 <= time.ticks_diff(ticks, previous[3]) < 600:
        raise RuntimeError("Expired dispatch")
    if not 0 <= time.ticks_diff(ticks, _start) < 4550:
        raise RuntimeError("Time budget")
    result = _drive(action, before)
    if result[-1] == "pulse" and index < 2:
        _permit = (index+1, result[1])
    return result


def _drive(action, before):
    """Shared timed effort. Only call after consuming a fresh, validated ticket."""
    row, yaw, base, ticks = before
    reason = "pulse"
    try:
        _check()
        _driver[0].set_effort(0 if action == "left" else .28)
        _check()
        _driver[1].set_effort(0 if action == "right" else .28)
        while True:
            _check()
            elapsed = time.ticks_diff(time.ticks_ms(), ticks)
            if not 0 <= elapsed < 100:
                break
            positions = _counts()
            dx, dy = positions[0]-base[0], positions[1]-base[1]
            if min(dx,dy) < -3 or max(dx,dy) >= 55 or not abs(_map_imu.get_yaw()-yaw) <= 8:
                reason = "motion limit"
                break
            time.sleep_ms(min(3,100-elapsed))
    finally:
        _zero()
    drive_ms = time.ticks_diff(time.ticks_ms(), ticks)
    coast = time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(),coast) < 160:
        _check()
        time.sleep_ms(3)
    after = _observe()
    a, b = after[2][0]-base[0], after[2][1]-base[1]
    turn = after[1]-yaw
    if reason == "pulse" and not (0 < drive_ms <= 120 and _clear(after)):
        reason = "time or range"
    if action != "forward":
        active, passive, expected = (b,a,turn) if action=="left" else (a,b,-turn)
        if reason == "pulse" and not (3 <= active < 60 and abs(passive) <= 5
                                      and active > abs(passive) and .25 <= expected <= 8):
            reason = "turn unverified"
    elif reason == "pulse" and not (3 <= min(a,b) and max(a,b)<60 and abs(a-b)<26 and abs(turn)<=5):
        reason = "forward unverified"
    _check()
    return [before, after, [a,b], drive_ms, reason]
