"""Run in the XRP's RAM only, via the attended terminal. Does nothing at import.
Uses board, sample and time from xrp.SENSORS. No commands survive as a boot program.
"""
# Physical left and right, in that order. The Mac imports this same tuple
# for power-off zeroing, encoder telemetry and trial records. XRPLib 2.0.0
# applies the left-side polarity to Motor 3 in its encoded motor driver.
WHEEL_PORTS = (3, 2)
armed_time = None
prepared_wheels = None


def check_switch():
    if board.is_button_pressed() or not board.are_motors_powered():
        raise RuntimeError("USER or power interlock")


def wait_checked(ms):
    start = time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(), start) < ms:
        check_switch()
        time.sleep_ms(3)


def _wheel_pair():
    from XRPLib.encoded_motor import EncodedMotor
    return (EncodedMotor.get_default_encoded_motor(WHEEL_PORTS[0]),
            EncodedMotor.get_default_encoded_motor(WHEEL_PORTS[1]))


def prepare_wheels():
    """Resolve the drivers and sample both counters before the USER prompt."""
    global prepared_wheels
    if armed_time is not None or prepared_wheels is not None:
        raise RuntimeError("Wheel preparation out of sequence")
    check_switch()
    a, b = _wheel_pair()
    baseline = (a.get_position_counts(), b.get_position_counts())
    check_switch()
    prepared_wheels = (a, b, baseline)


def arm_once():
    global armed_time
    armed_time = None
    check_switch()
    start = time.ticks_ms()
    for state in (True, False):
        while board.is_button_pressed() != state:
            if not board.are_motors_powered() or time.ticks_diff(time.ticks_ms(), start) >= 8000:
                raise RuntimeError("No fresh USER press and release")
            time.sleep_ms(5)
        time.sleep_ms(25)
        if time.ticks_diff(time.ticks_ms(), start) >= 8000 or not board.are_motors_powered():
            raise RuntimeError("No fresh USER press and release")
        if board.is_button_pressed() != state:
            raise RuntimeError("Unstable USER button")
    wait_checked(1000)
    reading = sample()
    check_switch()
    armed_time = time.ticks_ms()
    return reading


def run_once(action, port, degrees, prior, bounds, expected_counts=None, trim=0):
    global armed_time, prepared_wheels
    stamp = armed_time
    armed_time = None
    prepared = prepared_wheels
    prepared_wheels = None
    if stamp is None or action not in ("forward","left","right","signal"):
        raise RuntimeError("No active permission")
    if not 0 <= time.ticks_diff(time.ticks_ms(), stamp) < 400:
        raise RuntimeError("Stale decision")
    if type(trim) is not int or not -2 <= trim <= 2:
        raise RuntimeError("Invalid wheel trim")
    if trim and (prepared is None or action != "forward" or expected_counts is not None
                 or type(port) is not int or port != 0 or type(degrees) is not int or degrees != 0):
        raise RuntimeError("Trim requires a prepared Forward pulse")
    check_switch()
    current = sample()
    left, right, cm = current[:3]
    if (not current[3] or current[4] or cm is None or not 2 <= cm <= 400
            or not 0 <= left <= 1 or not 0 <= right <= 1
            or not 0 <= prior[0] <= 1 or not 0 <= prior[1] <= 1 or not 2 <= prior[2] <= 400
            or abs(left-prior[0]) > .1 or abs(right-prior[1]) > .1 or abs(cm-prior[2]) > 3):
        raise RuntimeError("Reading invalid or scene changed")
    if trim and (not 35 <= prior[2] <= 55 or not 35 <= cm <= 55):
        raise RuntimeError("Trim requires both distances within 35-55 cm")
    # The host excluded every conflicting label from this demonstration box.
    # Check the prior and the fresh sample before constructing either driver.
    if type(bounds) not in (tuple, list) or len(bounds) != 6:
        raise RuntimeError("Invalid demonstration bounds")
    for axis in range(3):
        lo, hi = bounds[2*axis], bounds[2*axis+1]
        minimum, maximum, width = (0, 1, .16) if axis < 2 else (2, 400, 12)
        if (type(lo) not in (float, int) or type(hi) not in (float, int)
                or not minimum <= lo < hi <= maximum or hi-lo > width
                or not lo <= prior[axis] <= hi or not lo <= current[axis] <= hi):
            raise RuntimeError("Outside demonstration bounds")
    # Only the full profile installs wheel_counts and passes both baselines.
    if expected_counts is not None and wheel_counts() != expected_counts:
        raise RuntimeError("Encoder movement before dispatch")
    counts = None
    if action == "signal":
        if not 15 <= cm <= 25 or not 15 <= prior[2] <= 25 or port not in (1,2,3,4) or not 70 <= degrees <= 110:
            raise RuntimeError("Servo interlock")
        from XRPLib.servo import Servo
        servo = Servo.get_default_servo(port)
        try:
            check_switch()
            if not 0 <= time.ticks_diff(time.ticks_ms(), stamp) < 600:
                raise RuntimeError("Expired arm permission")
            servo.set_angle(degrees)
            wait_checked(300)
        finally:
            servo.free()
    else:
        if not 30 < cm <= 400 or prior[2] <= 30:
            raise RuntimeError("Insufficient front clearance")
        if prepared is None:
            # The full telemetry session already initialized these singletons.
            a, b = _wheel_pair()
        else:
            a, b, baseline = prepared
        # XRPLib singletons may still carry the previous program's speed targets.
        a.set_speed(0)
        b.set_speed(0)
        start_a = a.get_position_counts()
        start_b = b.get_position_counts()
        if prepared is not None and (start_a, start_b) != baseline:
            raise RuntimeError("Encoder movement while awaiting approval")
        # Percentage points only. Reduce one side without boosting the other.
        effort_a = (28 + trim) / 100 if trim < 0 else .28
        effort_b = (28 - trim) / 100 if trim > 0 else .28
        try:
            check_switch()
            if not 0 <= time.ticks_diff(time.ticks_ms(), stamp) < 600:
                raise RuntimeError("Expired wheel permission")
            a.set_effort(0 if action == "left" else effort_a)
            b.set_effort(0 if action == "right" else effort_b)
            wait_checked(100)
        finally:
            try:
                a.set_effort(0)
            finally:
                b.set_effort(0)
        time.sleep_ms(160)
        counts = [a.get_position_counts()-start_a, b.get_position_counts()-start_b]
    return [current, sample(), counts]
