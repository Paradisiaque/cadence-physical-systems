"""Match raw sensor readings to lessons before and immediately before output."""

import math

ACTIONS = ("stop", "forward", "left", "right", "signal")
KEYS = ("left", "right", "cm")


def features(row):
    return [row[k] for k in KEYS]


def valid(row):
    return all(type(x) in (int, float) and lo <= x <= hi and math.isfinite(x)
               for x, (lo, hi) in zip((row.get(k) for k in KEYS), _LIMITS))


def allowed(action, row):
    if not valid(row) or action not in ACTIONS:
        return False
    if action == "signal":
        return 15 <= row["cm"] <= 25
    return action=="stop" or row["cm"]>30


TOLERANCE = (.08, .08, 6.)
_LIMITS = ((0., 1.), (0., 1.), (2., 400.))
# Round the box inwards with room for conversion to MicroPython floats.
_PAD = (.00002, .00002, .002)
_DIGITS = (5, 5, 3)


def _distance(point, center):
    return max(abs(x-y)/t for x, y, t in zip(point, center, TOLERANCE))


def _check(row):
    if not valid(row):
        raise RuntimeError("Invalid raw pose, cannot compare demonstrations.")
    return features(row)


def matching_actions(examples, row):
    """Include every nearby label, using uncapped sonar distance."""
    point = _check(row)
    return {e["action"] for e in examples if _distance(point, _check(e)) <= 1}


def bounds_for(examples, row, action):
    """Build an inclusive, unambiguous raw-pose box for a fresh board sample.

    Stay inside a single matching lesson's neighborhood. For each competing
    lesson, exclude its entire neighborhood along at least one axis. This
    does not assert that the model predicts the same label throughout the box.
    """
    if action not in ACTIONS or matching_actions(examples, row) != {action}:
        raise RuntimeError("No unambiguous matching demonstration. Review the pose in the teaching lab.")
    point = features(row)
    center = min((features(e) for e in examples if e["action"] == action),
                 key=lambda c: _distance(point, c))
    low = [x-t for x, t in zip(center, TOLERANCE)]
    high = [x+t for x, t in zip(center, TOLERANCE)]
    for example in examples:
        if example["action"] == action:
            continue
        other = features(example)
        axis = max(range(3), key=lambda i: abs(point[i]-other[i])/TOLERANCE[i])
        if point[axis] < other[axis]:
            high[axis] = min(high[axis], other[axis]-TOLERANCE[axis])
        else:
            low[axis] = max(low[axis], other[axis]+TOLERANCE[axis])

    bounds = []
    for i, (minimum, maximum) in enumerate(_LIMITS):
        lo = max(minimum, round(low[i]+_PAD[i], _DIGITS[i]))
        hi = min(maximum, round(high[i]-_PAD[i], _DIGITS[i]))
        if not lo <= point[i] <= hi:
            raise RuntimeError("Pose at a demonstration boundary. Move closer to a clear example.")
        bounds.extend((lo, hi))
    return tuple(bounds)
