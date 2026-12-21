"""RAM-only extension to xrp_step's wheel preparation and single-use USER handshake."""


def run_distance_once(action, port, degrees, prior, bounds):
    global armed_time, prepared_wheels
    stamp, wheels = armed_time, prepared_wheels
    armed_time = prepared_wheels = None
    if (stamp is None or wheels is None or WHEEL_PORTS != (3, 2) or action != "forward"
            or type(port) is not int or port != 0 or type(degrees) is not int or degrees != 0):
        raise RuntimeError("No active distance permission")
    if not 0 <= time.ticks_diff(time.ticks_ms(), stamp) < 400:
        raise RuntimeError("Stale decision")
    check_switch()
    current = sample()
    if (not current[3] or current[4] or current[2] is None or not 35 <= current[2] <= 55
            or not 35 <= prior[2] <= 55 or type(bounds) not in (tuple, list) or len(bounds) != 6):
        raise RuntimeError("Invalid floor reading")
    for axis in range(3):
        lo, hi = bounds[2*axis], bounds[2*axis+1]
        low, high, width, change = (0, 1, .16, .1) if axis < 2 else (2, 400, 12, 3)
        if (type(lo) not in (float, int) or type(hi) not in (float, int)
                or not low <= lo < hi <= high or hi - lo > width
                or not lo <= prior[axis] <= hi or not lo <= current[axis] <= hi
                or abs(current[axis]-prior[axis]) > change):
            raise RuntimeError("Outside demonstration bounds or scene changed")
    a, b, baseline = wheels
    a.set_speed(0)
    b.set_speed(0)
    x0, y0 = a.get_position_counts(), b.get_position_counts()
    if (x0, y0) != baseline:
        raise RuntimeError("Encoder movement while awaiting approval")

    # Stock wheel travel is 60*pi/585 mm per count. Aim for 155 including
    # an initial allowance of 7 counts for rolling after zero effort.
    peak_x = peak_y = peak_gap = changes = pings = 0
    min_cm = current[2]
    left = right = 28
    check_switch()
    start = last_x = last_y = last_ping_at = time.ticks_ms()
    if not 0 <= time.ticks_diff(start, stamp) < 600:
        raise RuntimeError("Expired wheel permission")
    try:
        a.set_effort(.28)
        b.set_effort(.28)
        while True:
            check_switch()
            x, y = a.get_position_counts()-x0, b.get_position_counts()-y0
            now = time.ticks_ms()
            elapsed = time.ticks_diff(now, start)
            gap = x-y
            peak_gap = max(peak_gap, abs(gap))
            if not 0 <= elapsed < 800:
                reason = "timeout"
                break
            if x < peak_x or y < peak_y:
                reason = "reverse"
                break
            if x >= 162 or y >= 162:
                reason = "limit"
                break
            if abs(gap) >= 26:
                reason = "skew"
                break
            if time.ticks_diff(now, last_x) >= 150 or time.ticks_diff(now, last_y) >= 150:
                reason = "stall"
                break
            if x+y >= 296:
                reason = "target"
                break
            if x > peak_x:
                peak_x, last_x = x, now
            if y > peak_y:
                peak_y, last_y = y, now
            # Only reduce the leading wheel. Avoid changing PWM for single ticks.
            next_left = 26 if gap >= 6 else (27 if gap >= 3 else 28)
            next_right = 26 if gap <= -6 else (27 if gap <= -3 else 28)
            if next_left != left:
                left = next_left
                a.set_effort(left/100)
                changes += 1
            if next_right != right:
                right = next_right
                b.set_effort(right/100)
                changes += 1
            # Leave time for sonar's blocking echo timeout. Don't ping close to
            # a cutoff. Recheck encoders and the switch immediately on return.
            if (time.ticks_diff(now, last_ping_at) >= 80 and elapsed < 740
                    and x+y < 256 and max(x,y) < 142 and abs(gap) < 20
                    and time.ticks_diff(now, last_x) < 105 and time.ticks_diff(now, last_y) < 105):
                packet = sample()
                last_ping_at = time.ticks_ms()
                check_switch()
                pings += 1
                cm = packet[2]
                if not packet[3] or packet[4]:
                    raise RuntimeError("USER or power interlock")
                if cm is not None and 2 <= cm <= 400:
                    min_cm = min(min_cm, cm)
                if cm is None or not 30 < cm <= 55 or not current[2]-10 <= cm <= current[2]+4:
                    reason = "range"
                    break
                if not bounds[0] <= packet[0] <= bounds[1] or not bounds[2] <= packet[1] <= bounds[3]:
                    reason = "surface"
                    break
                continue
            time.sleep_ms(min(3, 800-elapsed))
    finally:
        try:
            a.set_effort(0)
        finally:
            b.set_effort(0)
    drive_ms = time.ticks_diff(time.ticks_ms(), start)
    cut = [a.get_position_counts()-x0, b.get_position_counts()-y0]
    time.sleep_ms(160)
    counts = [a.get_position_counts()-x0, b.get_position_counts()-y0]
    telemetry = dict(reason=reason, drive_ms=drive_ms, cut_counts=cut, peak_gap=peak_gap,
                     changes=changes, range_checks=pings, min_cm=min_cm)
    return [current, sample(), counts, telemetry]
