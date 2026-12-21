"""Temporary XRP extension. One USER start, short turns and no queued motion."""
_study = None


def _stationary(frame, previous, dispatch=True):
    row, yaw, counts, now = frame
    return (_clear(frame) and row[2] >= 50 and counts == previous[2]
            and abs(yaw-_origin) <= 12 and abs(yaw-previous[1]) <= .6
            and (not dispatch or abs(row[2]-previous[0][2]) <= 3)
            and abs(row[0]-previous[0][0]) <= .05
            and abs(row[1]-previous[0][1]) <= .05)


def begin_study(baseline):
    global _study, _permit, _window_ms
    _study = None
    try:
        frame = begin_survey(baseline)
    finally:
        _permit = None
    if frame[0][2] < 50:
        raise RuntimeError("Insufficient initial clearance")
    _window_ms = 300000
    # Sequence, latest stationary observation, fresh poll, number of
    # dispatched pulses, last pulse start, cumulative absolute counts.
    _study = (0, frame, False, 0, None, 0, frame[0][2], 0)
    return frame


def _consume(seq):
    global _study
    ticket = _study
    _study = None
    if ticket is None or type(seq) is not int:
        raise RuntimeError("No active study")
    _check()
    return ticket


def study_poll(seq):
    global _study
    old, previous, _, n, last, used, anchor, stable = _consume(seq)
    if seq != old+1 or not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < 1500:
        raise RuntimeError("Stale or out of order poll")
    frame = _observe()
    if not 0 <= time.ticks_diff(frame[3], previous[3]) < 1500 or not _stationary(frame, previous, False):
        raise RuntimeError("Unstable or delayed reading")
    # While stopped, retain in-band multipath returns in the log. Never
    # dispatch on one. Require six consecutive returns near the last rest
    # position. A missing echo or a return outside 50-100 cm ends the study.
    stable = stable+1 if abs(frame[0][2]-anchor) <= 3 else 0
    _study = (seq, frame, stable >= 6, n, last, used, anchor, stable)
    return frame


def study_pulse(seq, action):
    global _study
    old, previous, fresh, n, last, used, anchor, stable = _consume(seq)
    if (not fresh or seq != old or action not in ("left", "right") or n >= 12
            or used + 64 > 360 or not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < 400):
        raise RuntimeError("No fresh turn permission")
    before = _observe()
    ticks = before[3]
    if (not _stationary(before, previous) or abs(before[0][2]-anchor) > 3
            or not 0 <= time.ticks_diff(ticks, previous[3]) < 600
            or not 8000 <= time.ticks_diff(ticks, _start) < 299000
            or (last is not None and time.ticks_diff(ticks, last) < 23000)):
        raise RuntimeError("Turn timing, floor or scene changed")
    outward = (before[1]-_origin) * (1 if action == "left" else -1)
    if outward > 4:
        raise RuntimeError("Outside turn fan")
    result = _drive(action, before)
    after, counts = result[1], result[2]
    used += abs(counts[0]) + abs(counts[1])
    if result[-1] == "pulse":
        if used > 360 or after[0][2] < 50 or abs(after[1]-_origin) > 12:
            result[-1] = "study limit"
        else:
            _study = (seq, after, False, n+1, ticks, used, after[0][2], 0)
    return result
