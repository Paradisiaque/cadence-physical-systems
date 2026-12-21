"""Select an observation bearing for a short, supervised local survey.

The fan is relative to the initial heading. Bearings increase clockwise.
An echo is evidence of sampling a direction, never of collision-free space.
The caller owns timing, movement limits and independent physical interlocks.
"""
from collections.abc import Mapping
from math import atan2, cos, degrees, hypot, isfinite, radians, sin


FAN = 12.
FORWARD_MAX = 49.039


def _number(v):
    try:
        return type(v) in (int, float) and isfinite(v)
    except OverflowError:
        return False


def _coordinates(seq):
    return isinstance(seq, (tuple, list)) and bool(seq) and all(
        isinstance(p, (tuple, list)) and len(p) == 2 and all(map(_number, p)) for p in seq)


def goal(packet, row):
    """Return a relative bearing error and reason, or None and a refusal reason.

    Call after recording this exact sonar reading in SurveyMap. Reproject old
    hits from the current pose, counting distinct 1° sectors on either side.
    The central ±1° is excluded to keep small yaw jitter from covering a side.
    """
    if not isinstance(row, Mapping) or not all(_number(row.get(k)) for k in ("left", "right", "cm")):
        return None, "Missing or invalid range or reflectance."
    if (row.get("powered", True) is not True or row.get("button", False) is not False
            or row.get("connected", True) is not True or row.get("level", True) is not True
            or row.get("stand", False) is not False):
        return None, "Survey interrupted or outside floor mode."
    age, yaw = row.get("age_ms", 0), row.get("yaw", 0)
    if not (_number(age) and 0 <= age < 500 and _number(yaw) and abs(yaw) < 100000):
        return None, "Invalid heading or stale reading."
    cm = row["cm"]
    if not (40 <= cm <= 100 and .47581 <= row["left"] <= .63577 and .52196 <= row["right"] <= .68192):
        return None, "Outside the calibrated range or floor readings."
    if (not isinstance(packet, Mapping) or not _coordinates(packet.get("points"))
            or not _coordinates(packet.get("path"))
            or not all(_number(packet.get(k)) for k in ("x", "y", "bearing"))):
        return None, "Incomplete survey pose or echoes."
    x, y, bearing = packet["x"], packet["y"], packet["bearing"]
    if (not 0 <= bearing < 360 or tuple(packet["path"][0]) != (0, 0)
            or tuple(packet["path"][-1]) != (x, y)):
        return None, "Inconsistent map pose."
    heading = bearing if bearing <= 180 else bearing - 360
    if abs(heading) > FAN:
        return None, "Heading outside the survey fan."
    points = packet["points"]
    px, py = points[-1]
    if hypot(px-x-cm*sin(radians(heading)), py-y-cm*cos(radians(heading))) > .05:
        return None, "Latest echo does not match this pose and range."

    left, right = set(), set()
    for px, py in points:
        angle = round(degrees(atan2(px-x, py-y)), 7)
        if 1 <= abs(angle) <= FAN:
            (left if angle < 0 else right).add(int(abs(angle)))
    if left and right and cm <= FORWARD_MAX:
        if abs(heading) <= 2:
            return -heading, "Both sides sampled. Hold the initial heading."
        # Stay out of the steering model's untrained 2–5° transition.
        return (-1 if heading > 0 else 1) * max(5., abs(heading)), "Return toward the initial heading."

    # Leave room for 0.6° of pre-pulse drift and an 8° turn. With balanced
    # coverage, extend the current side near center, then unwind. Flipping on
    # every tie would sample the same central bearings as the axle translates.
    if abs(heading) > FAN - 8 - .6 or (len(left) == len(right) and abs(heading) > 2):
        side = -1 if heading > 0 else 1
        reason = "Turn back toward the center of the survey fan."
    else:
        side = -1 if len(left) < len(right) or (len(left) == len(right) and heading <= 0) else 1
        reason = "Sample the left sector." if side < 0 else "Sample the right sector."
    return max(-20., min(20., side*10. - heading)), reason
