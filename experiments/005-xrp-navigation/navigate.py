"""Autonomous navigation simulation only. No physical commands or device imports."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "004-xrp-mapping"))
from verify_transfer import fit_verified
from survey_map import CM_PER_COUNT


OUTLINE = [[0, 0], [308, 0], [308, 38], [340, 38], [340, 300], [30, 300], [30, 240], [0, 240]]
OBSTACLES = [
    dict(name="Table", kind="table", box=[146, 120, 194, 174], height=74),
    dict(name="Sofa", kind="sofa", box=[6, 119, 37, 189], height=72),
    dict(name="Cabinet", kind="cabinet", box=[250, 263, 325, 294], height=110),
    dict(name="Bin", kind="bin", box=[256, 50, 286, 80], height=48),
]
START = (86., 54., 0.)
LIMIT = 420
AXLE = 15.5
RADIUS = 11.
SLOTS = dict(left=[0, 1, 0], right=[1, 0, 0], forward=[1, 1, 0], stop=[0, 0, 0])


def _walls():
    shapes = [OUTLINE]
    for obj in OBSTACLES:
        x1, y1, x2, y2 = obj["box"]
        shapes.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return [(a, b) for path in shapes for a, b in zip(path, path[1:] + path[:1])]


WALLS = _walls()


def _direction(angle):
    return math.sin(math.radians(angle)), math.cos(math.radians(angle))


def _ray(x, y, angle):
    dx, dy = _direction(angle)
    nearest = math.inf
    for (u, v), (s, t) in WALLS:
        if u == s and abs(dx) > 1e-10:
            d = (u-x) / dx
            if 0 < d < nearest and min(v, t) <= y+d*dy <= max(v, t):
                nearest = d
        if v == t and abs(dy) > 1e-10:
            d = (v-y) / dy
            if 0 < d < nearest and min(u, s) <= x+d*dx <= max(u, s):
                nearest = d
    return nearest, [x+nearest*dx, y+nearest*dy]


def _clearance(x, y):
    """Scoring only. The planner never gets the room or this measurement."""
    return min(math.hypot(max(min(u, s)-x, 0, x-max(u, s)),
                          max(min(v, t)-y, 0, y-max(v, t)))
               for (u, v), (s, t) in WALLS) - RADIUS


def _wrap(deg):
    return (deg+180) % 360 - 180


class Planner:
    """A rolling sonar sweep, conservative corridor check and preference for new space."""
    def __init__(self):
        self.sweeps = 0
        self.scan = []
        self.visited = []
        self.goals = []
        self.stage = "scan"
        self.remaining = 0

    def _candidate(self, index, x, y):
        angle, cm = self.scan[index]
        dx, dy = _direction(angle)
        # Nearby echoes on either side constrain the usable length of the ray.
        span = min(cm - 54, 180.)
        for other, distance in self.scan:
            a = math.radians(_wrap(other-angle))
            side = abs(math.sin(a)*distance)
            along = math.cos(a)*distance
            if side < 44 and along > 0:
                span = min(span, along - math.sqrt(44**2 - side**2))
        span = max(0., span)
        # Reward long runs into less visited space, using only estimated positions.
        future = (x + span*dx, y + span*dy)
        novelty = min(math.dist(future, old) for old in self.visited)
        return span + 1.5*novelty, span, angle

    def cue(self, x, y, heading, cm):
        self.visited.append((x, y))
        if self.stage == "advance" and (cm < 55 or self.remaining < 3):
            self.stage, self.scan = "scan", []
        if self.stage == "scan":
            self.scan.append((heading, cm))
            if len(self.scan) < 24:
                return 40 if self.sweeps % 2 == 0 else -40
            self.sweeps += 1
            _, self.remaining, target = max(self._candidate(i, x, y) for i in range(24))
            self.goals.append(target)
            self.stage = "align"
        error = _wrap(self.goals[-1] - heading)
        if abs(error) >= 8:
            return error
        self.stage = "advance"
        return 0.


def _move(pose, counts, rng):
    x, y, heading = pose
    left, right = (n*CM_PER_COUNT*rng.uniform(.985, 1.) for n in counts)
    half = (left-right) / (2*AXLE)
    chord = (left+right) / 2 * (math.sin(half)/half if half else 1.)
    dx, dy = _direction(heading+math.degrees(half))
    return x+dx*chord, y+dy*chord, heading+math.degrees(2*half)


def _gate(cm, vote, last):
    if not 35 < cm <= 400:
        return "stop", "clearance"
    if (not vote["qualified"] or vote["choice"] not in SLOTS
            or vote["slots"] != SLOTS[vote["choice"]]):
        return "stop", "invalid_vote"
    if vote["choice"] == "stop":
        return "stop", "model_stop"
    if last:
        return "stop", "step_limit"
    return vote["choice"], "accepted"


def simulate(model=None, *, seed=12, max_steps=LIMIT):
    if type(max_steps) is not int or not 1 <= max_steps <= LIMIT:
        raise ValueError("Invalid simulation step budget")
    if model is None:
        model, _ = fit_verified()
    rng, planner = Random(seed), Planner()
    pose = START
    ex, ey, eh = START
    distance, trace = 0., []
    for step in range(max_steps):
        x, y, heading = pose
        echo, hit = min((_ray(x, y, heading+a) for a in range(-7, 8)), key=lambda v: v[0])
        cm = echo + rng.uniform(-.15, .15)
        # Simulated IMU, wheel odometry and front sonar are the only pose cues.
        measured = heading + .005*step + (rng.uniform(-.1, .1) if step else 0.)
        if trace:
            dx, dy = _direction((eh+measured)/2)
            length = sum(trace[-1]["counts"]) * CM_PER_COUNT/2
            ex, ey = ex + length*dx, ey + length*dy
            planner.remaining -= length
        eh = measured
        error = planner.cue(ex, ey, eh, cm)
        row = dict(left=rng.uniform(.50, .52), right=rng.uniform(.55, .57), cm=cm)
        vote = model.decide(row, error)
        action, reason = _gate(cm, vote, step == max_steps-1)
        # Larger virtual moves. Differential pivots are a simulator convention.
        counts = {"forward": [170, 170], "left": [-63, 63], "right": [63, -63],
                  "stop": [0, 0]}[action]
        trace.append(dict(x=x, y=y, heading=heading, **row, hit=hit, action=action,
                          slots=vote["slots"], steps=vote["steps"], residual=vote["residual"],
                          error_deg=error, est_x=ex, est_y=ey, est_heading=eh,
                          choice=vote["choice"], qualified=vote["qualified"], stage=planner.stage,
                          counts=counts, reason=reason, clearance_cm=_clearance(x, y)))
        if action == "stop":
            break
        pose = _move(pose, counts, rng)
        distance += math.dist([x, y], pose[:2])
    clearance = min(t["clearance_cm"] for t in trace)
    summary = dict(simulation_only=True, seed=seed, steps=len(trace),
                   actions=dict(Counter(r["action"] for r in trace)),
                   qualified=sum(r["qualified"] for r in trace), distance_cm=distance,
                   stop_reason=trace[-1]["reason"], scans=planner.sweeps,
                   goals_deg=[g % 360 for g in planner.goals],
                   min_clearance_cm=clearance, collision=clearance <= 0,
                   final_pose_error_cm=math.dist((ex, ey), pose[:2]))
    return dict(room=dict(outline=OUTLINE, obstacles=OBSTACLES), trace=trace, summary=summary,
                assumptions=dict(
                    source="Simulation only. Frozen Cadence v2 steering. No hardware.",
                    units="cm and unwrapped clockwise degrees from +y. Pre-action frames.",
                    movement="Accelerated virtual motion only. 170 counts per wheel forward "
                             "or 63 opposite counts to pivot. No physical timing or commands.",
                    axle_cm=AXLE, footprint_radius_cm=RADIUS, forward_cm=170*CM_PER_COUNT,
                    pivot_deg=math.degrees(126*CM_PER_COUNT/AXLE), max_steps=max_steps,
                    simulated_slip_fraction=[0., .015], yaw_drift_deg_per_step=.005,
                    sonar_half_angle_deg=7))


def _rounded(value):
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Replace trajectory.json")
    generate = parser.parse_args().generate
    run = _rounded(simulate())
    file = HERE / "trajectory.json"
    if generate:
        file.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        from verify_transfer import _match
        _match(json.loads(file.read_text(encoding="utf-8")), run, "trajectory")
    print(json.dumps(run["summary"], indent=2))
