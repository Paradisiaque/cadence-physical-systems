"""Bounded 30-second autonomous floor experiment. Runs only in XRP RAM."""
_roam = None


def _local(frame):
    if not _clear(frame) or frame[0][2] <= 40 or abs(frame[1]-_origin) > 20:
        raise RuntimeError("Invalid scene or travel envelope")


def begin_roam(baseline):
    global _roam, _permit, _window_ms
    _roam = None
    try:
        frame = begin_survey(baseline)
    finally:
        _permit = None
    _local(frame)
    if frame[0][2] < 50:
        raise RuntimeError("Insufficient starting clearance")
    _window_ms = 30000
    _roam = (0, frame, 0, None, 0, [])
    return frame


def _take_roam(seq):
    global _roam
    ticket = _roam
    _roam = None
    if ticket is None or type(seq) is not int:
        raise RuntimeError("No permission")
    _check()
    return ticket


def _fresh_roam(previous, limit):
    if not 0 <= time.ticks_diff(time.ticks_ms(), previous[3]) < limit:
        raise RuntimeError("Stale observation")
    frame = _observe()
    _local(frame)
    if (frame[2] != previous[2] or abs(frame[1]-previous[1]) > .6
            or abs(frame[0][0]-previous[0][0]) > .05 or abs(frame[0][1]-previous[0][1]) > .05
            or not 0 <= time.ticks_diff(frame[3],previous[3]) < min(limit+200,1500)):
        raise RuntimeError("Movement while stopped or stale observation")
    return frame


def roam_poll(seq):
    global _roam
    old, previous, n, last, used, echoes = _take_roam(seq)
    if seq != old+1:
        raise RuntimeError("Out of sequence")
    frame = _fresh_roam(previous,1500)
    _roam = (seq, frame, n, last, used, (echoes+[frame[0][2]])[-3:])
    return frame


def roam_step(seq,action):
    global _roam
    old, previous, n, last, used, echoes = _take_roam(seq)
    if (seq != old or action not in ("left","right","forward","stop")
            or n >= 22 or used+120 > 930 or len(echoes) != 3):
        raise RuntimeError("Roam budget, sequence or action")
    before = _fresh_roam(previous,400)
    ticks = before[3]
    if not 3000 <= time.ticks_diff(ticks,_start) < 29000 or (
            last is not None and time.ticks_diff(ticks,last) < 900):
        raise RuntimeError("Roam timing")
    heading = before[1]-_origin
    cm = before[0][2]
    if action == "stop":
        result = [before,None,[0,0],0,"stop"]
    elif (cm < min(echoes)-3 or (action == "forward" and min(cm,min(echoes)) < 45)
          or (heading > 12 and action != "right") or (heading < -12 and action != "left")):
        result = [before,None,[0,0],0,"hold"]
    else:
        result = _drive(action,before)
        after = result[1]
        used += abs(result[2][0])+abs(result[2][1])
        if result[-1] != "pulse":
            return result
        if (used > 930 or after[0][2] <= 40 or abs(after[1]-_origin) > 20):
            result[-1] = "travel limit"
            return result
    _roam = (seq, result[1] or before, n+1, ticks, used, [])
    return result
