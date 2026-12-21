"""Offline differential-drive survey. Run 'python explore_sim.py' for a JSON replay.

This illustrative room has a flat floor and four straight walls. The point robot
has a single idealized beam at its axle midpoint, matching SurveyMap. No wheel
slip, body footprint, echo cone, braking or communication delay is modeled.
Distances, wheel responses and noise are simulated, with no hardware access.
"""
from collections import Counter
import json
import math
import random

from cadence_xrp.network import OUTPUTS
from survey_map import CM_PER_COUNT, SurveyMap


ROOM_CM = dict(left=-44., right=44., back=-45., front=82.)
AXLE_CM = 15.5
CLEARANCE_CM = 35.
TARGETS_DEG = (-40., 40., 0.)


def _ray(x, y, heading):
    """Nearest wall along a ray, heading in radians clockwise from +y."""
    dx, dy = math.sin(heading), math.cos(heading)
    side = ROOM_CM["right" if dx > 0 else "left"]
    end = ROOM_CM["front" if dy > 0 else "back"]
    return min((side-x)/dx if dx else math.inf, (end-y)/dy if dy else math.inf)


def _advance(x, y, heading, counts):
    """Integrate the exact constant-curvature arc for one pair of wheel deltas."""
    left, right = (n * CM_PER_COUNT for n in counts)
    half_turn = (left-right) / (2*AXLE_CM)
    chord = (left+right) / 2 * (math.sin(half_turn)/half_turn if half_turn else 1.)
    return (x + chord * math.sin(heading+half_turn),
            y + chord * math.cos(heading+half_turn), heading + 2*half_turn)


def _gate(cm, vote, last):
    """Reject motion independently of the learned choice. No substitute steering."""
    if cm is None or not 2 <= cm <= 400:
        return "stop", "missing_or_invalid_echo"
    if cm <= CLEARANCE_CM:
        return "stop", "clearance"
    choice, slots = vote.get("choice"), vote.get("slots")
    if (vote.get("qualified") is not True or choice not in ("left", "right", "forward", "stop")
            or not isinstance(slots, (tuple, list)) or any(type(bit) is not int for bit in slots)
            or tuple(slots) != OUTPUTS[choice]):
        return "stop", "invalid_decision"
    if choice == "stop":
        return "stop", "model_stop"
    if last:
        return "stop", "step_limit"
    return choice, "accepted"


def simulate(model, seed=12, *, max_steps=96, missed_echo_at=None):
    """Run a finite closed loop, returning a JSON-ready trace, map and metrics.

    Each frame observes the preceding move, then decides the next move. The
    frame budget includes the terminal stop. A zero-based missed_echo_at drops
    one observation's sonar return. Timing is omitted for deterministic replay.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if missed_echo_at is not None and (type(missed_echo_at) is not int or missed_echo_at < 0):
        raise ValueError("missed_echo_at must be a nonnegative integer")
    rng = random.Random(seed)
    survey = SurveyMap()
    x = y = heading = distance = 0.
    leg = advances = 0
    counts = None
    trace = []
    for step in range(max_steps):
        # The map and controller get noisy measured yaw and range, never world pose.
        yaw = -math.degrees(heading) + (rng.uniform(-.1, .1) if step else 0.)
        cm = _ray(x, y, heading) + rng.uniform(-.15, .15)
        if step == missed_echo_at:
            cm = None
        survey.observe(yaw, cm, counts)
        row = dict(left=.51 + rng.uniform(-.01, .01), right=.57 + rng.uniform(-.01, .01), cm=cm)
        target = TARGETS_DEG[leg]
        error = (target + yaw + 180) % 360 - 180
        vote = model.decide(row.copy(), error) if cm is not None else {}
        action, reason = _gate(cm, vote, step == max_steps-1)
        trace.append(dict(step=step, **row, yaw=yaw, counts=counts, target_deg=target,
                          error_deg=error, choice=vote.get("choice"), slots=vote.get("slots"),
                          qualified=vote.get("qualified", False), residual=vote.get("residual"),
                          tolerance=vote.get("tolerance"), steps=vote.get("steps"),
                          action=action, reason=reason, true_xy_cm=[x, y]))
        if action == "stop":
            break

        # A short one-wheel move turns approximately five degrees. Keep each
        # target until five aligned advances, then hold the final bearing.
        if action == "forward" and abs(error) <= 5 and leg+1 < len(TARGETS_DEG):
            advances += 1
            if advances == 5:
                leg, advances = leg+1, 0
        counts = [rng.randint(41, 43) if bit else 0 for bit in vote["slots"][:2]]
        x, y, heading = _advance(x, y, heading, counts)
        distance += sum(counts) * CM_PER_COUNT / 2

    packet = survey.packet()
    packet["source"] = f"Simulation · seed {seed}"
    metrics = dict(steps=len(trace), actions=dict(Counter(t["action"] for t in trace)),
                   qualified=sum(t["qualified"] is True for t in trace),
                   distance_cm=distance, echoes=len(packet["points"]),
                   min_cm=min((t["cm"] for t in trace if t["cm"] is not None), default=None),
                   pose_error_cm=math.hypot(x-packet["x"], y-packet["y"]),
                   stop_reason=trace[-1]["reason"])
    return dict(seed=seed, room_cm=ROOM_CM.copy(), metrics=metrics, trace=trace, map=packet)


if __name__ == "__main__":
    from steering import Steering

    print(json.dumps(simulate(Steering.fit()), allow_nan=False))
