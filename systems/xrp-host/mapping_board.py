"""One 60-second local fan survey in RAM. No single echo sets a lasting reference."""
_mapping = None


def begin_mapping(baseline):
    global _mapping, _permit, _window_ms
    _mapping = None
    try:
        frame = begin_survey(baseline)
    finally:
        _permit = None
    if frame[0][2] < 50:
        raise RuntimeError("Insufficient initial clearance")
    _window_ms = 60000
    _mapping = (0, frame, 0, None, 0, [])
    return frame


def _take_mapping(seq):
    global _mapping
    ticket = _mapping
    _mapping = None
    if ticket is None or type(seq) is not int:
        raise RuntimeError("No mapping ticket")
    _check()
    return ticket


def mapping_poll(seq):
    global _mapping
    old, previous, n, last, used, echoes = _take_mapping(seq)
    if seq != old+1 or not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < 1500:
        raise RuntimeError("Stale or out of order poll")
    frame = _observe()
    if not 0 <= time.ticks_diff(frame[3], previous[3]) < 1500 or not _stationary(frame, previous, False):
        raise RuntimeError("Unexpected motion or delayed reading")
    _mapping = (seq, frame, n, last, used, (echoes+[frame[0][2]])[-6:])
    return frame


def mapping_pulse(seq, action):
    global _mapping
    old, previous, n, last, used, echoes = _take_mapping(seq)
    if (seq != old or action not in ("left", "right") or n >= 12
            or used + 64 > 360 or len(echoes) != 6 or max(echoes)-min(echoes) > 3
            or not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < 400):
        raise RuntimeError("No fresh mapping permission")
    before = _observe()
    ticks = before[3]
    if (not _stationary(before, previous, False)
            or not 0 <= time.ticks_diff(ticks, previous[3]) < 600
            or not 4000 <= time.ticks_diff(ticks, _start) < 59000
            or (last is not None and time.ticks_diff(ticks, last) < 3700)):
        raise RuntimeError("Timing, floor or scene changed")
    outward = (before[1]-_origin) * (1 if action == "left" else -1)
    if outward > 4:
        raise RuntimeError("Outside turn fan")
    # A last-moment divergent echo consumes this decision, without touching
    # the motors. The next decision needs an entirely new observation window.
    check = echoes + [before[0][2]]
    if max(check)-min(check) > 3:
        _mapping = (seq, before, n+1, ticks, used, [])
        return [before, None, [0,0], 0, "range hold"]
    result = _drive(action, before)
    after, counts = result[1], result[2]
    used += abs(counts[0]) + abs(counts[1])
    if result[-1] == "pulse":
        if used > 360 or after[0][2] < 50 or abs(after[1]-_origin) > 12:
            result[-1] = "mapping limit"
        else:
            _mapping = (seq, after, n+1, ticks, used, [])
    return result
