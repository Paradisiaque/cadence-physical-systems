"""Synthetic sonar mapping exercise. No XRP recordings or actuator connections.

The illustrative 73–75 counts per active wheel are deliberately larger than
physical pulses. Room insets and rescan timing were chosen to show two sweeps.

Run with --generate to replace the reference JSON and SVG. Without options,
replay the seeded course and check both files. Distances are in centimeters.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "002-xrp-steering"))
from steering import Steering
from survey_map import CM_PER_COUNT, SurveyMap


ROOM = [[-76, -64], [78, -64], [78, 19], [57, 19], [57, 46], [78, 46],
        [78, 92.6], [-76, 92.6], [-76, 55], [-62, 55], [-62, 29], [-76, 29]]
BIN = [[-14, 56.6], [14, 56.6], [14, 72.6], [-14, 72.6]]
WALLS = [(a, b) for path in (ROOM, BIN) for a, b in zip(path, path[1:] + path[:1])]
AXLE = 15.5
LIMIT = 150
STOP_CM = 35.
RAYS = range(-9, 10)
JSON_PATH = HERE / "irregular-room.json"
SVG_PATH = HERE / "irregular-room.svg"


def _ray(x, y, degrees):
    """First positive intersection with any axis-aligned surface."""
    angle = math.radians(degrees)
    dx, dy = math.sin(angle), math.cos(angle)
    distance = math.inf
    for (x1, y1), (x2, y2) in WALLS:
        if x1 == x2 and abs(dx) > 1e-12:
            d = (x1 - x) / dx
            if 0 < d < distance and min(y1, y2) <= y + dy*d <= max(y1, y2):
                distance = d
        elif y1 == y2 and abs(dy) > 1e-12:
            d = (y1 - y) / dy
            if 0 < d < distance and min(x1, x2) <= x + dx*d <= max(x1, x2):
                distance = d
    return distance, [x + dx*distance, y + dy*distance]


def _echo(x, y, heading):
    # Earliest return in the whole cone. Only its noisy distance reaches the
    # controller. The true point remains hidden from the map and the planner.
    return min((_ray(x, y, heading + offset) for offset in RAYS), key=lambda p: p[0])


class Planner:
    """Sweep, aim at the longest observed return, then rescan once after 4 advances."""
    def __init__(self):
        self.stage = "scan"
        self.sweeps = self.advances = 0
        self.start = self.goal = 0.
        self.samples = []

    def cue(self, bearing, cm):
        if self.stage == "advance" and self.advances >= 4 and self.sweeps == 1:
            self.stage, self.start, self.samples = "scan", bearing, []
        if self.stage == "scan":
            self.samples.append((cm, bearing))
            if abs(bearing - self.start) < 355:
                return 40 if self.sweeps == 0 else -40
            self.sweeps += 1
            self.goal = max(self.samples)[1]
            self.stage = "advance"
        error = (self.goal - bearing + 180) % 360 - 180
        # The nominal one-wheel step is about 9 degrees.
        return 0 if abs(error) < 5 else error


def _move(pose, counts, rng):
    x, y, heading = pose
    # Wheel encoders do not sense simulated tire slip.
    left, right = (n*CM_PER_COUNT*rng.uniform(.97, 1.) for n in counts)
    half = (left - right) / (2*AXLE)
    chord = (left + right) / 2 * (math.sin(half) / half if half else 1.)
    mid = math.radians(heading) + half
    return (x + chord*math.sin(mid), y + chord*math.cos(mid),
            heading + math.degrees(2*half))


def _gate(cm, vote, last):
    if cm <= STOP_CM:
        return "stop", "clearance"
    if not vote["qualified"] or vote["choice"] not in ("forward", "right", "left", "stop"):
        return "stop", "unqualified"
    if vote["choice"] == "stop":
        return "stop", "model_stop"
    if last:
        return "stop", "step_limit"
    return vote["choice"], "accepted"


def _wall_error(point):
    x, y = point
    return min(math.hypot(max(min(x1, x2) - x, 0, x - max(x1, x2)),
                          max(min(y1, y2) - y, 0, y - max(y1, y2)))
               for (x1, y1), (x2, y2) in WALLS)


def _metrics(trace, packet, distance):
    errors = [_wall_error(point) for point in packet["points"]]
    pose_errors = [math.dist(row["true_xy"], xy)
                   for row, xy in zip(trace, packet["path"], strict=True)]
    # Coverage counts sampled surface length seen by the sensor, including
    # the bin's hidden back surface in the denominator. Truth is for scoring only.
    covered = perimeter = 0.
    for a, b in WALLS:
        length = math.dist(a, b)
        perimeter += length
        n = math.ceil(length)
        for i in range(n):
            xy = [start + (end-start)*(i+.5)/n for start, end in zip(a, b)]
            if any(math.dist(xy, row["true_hit"]) <= 3 for row in trace):
                covered += length/n
    return dict(
        simulation_only=True, steps=len(trace), actions=dict(Counter(r["action"] for r in trace)),
        qualified=sum(r["qualified"] for r in trace), stop_reason=trace[-1]["reason"],
        min_echo_cm=min(row["cm"] for row in trace), true_travel_cm=distance,
        final_pose_error_cm=pose_errors[-1], max_pose_error_cm=max(pose_errors),
        median_hit_to_surface_cm=median(errors), max_hit_to_surface_cm=max(errors),
        bearing_bins_of_36=len({int((row["bearing"] % 360) // 10) for row in trace}),
        observed_boundary_cm=covered, total_boundary_cm=perimeter,
        boundary_coverage=covered/perimeter,
    )


def simulate(model=None, seed=12, max_steps=LIMIT):
    """Use only measured yaw, sonar and two reflectance values to choose motion."""
    if type(max_steps) is not int or not 1 <= max_steps <= LIMIT:
        raise ValueError("Expected a budget of 1 to 150 observations")
    if model is None:
        model = Steering.fit()
    rng, survey, planner = Random(seed), SurveyMap(), Planner()
    trace, counts = [], None
    pose = (0., 0., 0.)
    distance = 0.
    for step in range(max_steps):
        x, y, heading = pose
        ideal, hit = _echo(x, y, heading)
        cm = ideal + rng.uniform(-.15, .15)
        bearing = heading + .018*step + (rng.uniform(-.12, .12) if step else 0.)
        survey.observe(-bearing, cm, counts)
        row = dict(left=rng.uniform(.50, .52), right=rng.uniform(.55, .57), cm=cm)
        cue = planner.cue(bearing, cm)
        vote = model.decide(row, cue)
        action, reason = _gate(cm, vote, step == max_steps-1)
        trace.append(dict(step=step, **row, bearing=bearing, counts=counts,
                          stage=planner.stage, error_deg=cue, choice=vote["choice"],
                          qualified=vote["qualified"], slots=vote["slots"], action=action,
                          reason=reason, true_xy=[x, y], true_heading=heading, true_hit=hit))
        if action == "stop":
            break
        if action == "forward":
            planner.advances += 1
        counts = [rng.randint(73, 75) if bit else 0 for bit in vote["slots"][:2]]
        pose = _move(pose, counts, rng)
        distance += math.dist([x, y], pose[:2])
    packet = survey.packet()
    packet["source"] = "Simulation only"
    return dict(summary=_metrics(trace, packet, distance), map=packet, trace=trace,
                room=dict(outline=ROOM, bin=BIN), seed=seed, max_steps=max_steps,
                assumptions=dict(
                    units="cm, clockwise degrees, left/right encoder counts since prior frame",
                    ray_offsets_deg=list(RAYS), axle_cm=AXLE, nominal_wheel_cm=6,
                    counts_per_turn=585, clearance_cm=STOP_CM, slip_fraction=[0., .03],
                    active_counts=[73, 75],
                    design="The 73–75 counts per active wheel deliberately exceed physical "
                           "pulses. Room insets and rescan timing were tuned to illustrate "
                           "two sweeps and travel. This is a designed demonstration.",
                    yaw_drift_deg_per_step=.018, yaw_noise_deg=.12, range_noise_cm=.15,
                    coverage="Fraction of walls and bin perimeter within 3 cm of a true "
                             "return, sampled at segment midpoints spaced at most 1 cm.",
                    limitations="Ideal first echoes, no body footprint, braking, BLE delay "
                                "or missing echoes. All observations and motion are simulated."))


def render(run):
    """Plot truth and the independent center-ray estimate at the same scale."""
    m = run["summary"]
    out = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 910" width="1200" height="910">
<title>Simulation only · XRP sonar survey</title>
<desc>Simulated room and true echoes at left. Estimated track and projected echoes at right.
The gray outlines in both panels are simulated truth. Unobserved space is unknown.</desc>
<style>text{font:17px Helvetica,Arial,sans-serif;fill:#1a3b48}
.label{font-size:14px;letter-spacing:2px;font-weight:700;fill:#087166}
.title{font-size:33px;font-weight:700}.key{font-size:20px;font-weight:700}
.value{font-size:26px;font-weight:700}</style>
<rect width="1200" height="910" fill="#f8faf9"/>
<text x="40" y="38" class="label">SIMULATION ONLY   /   CADENCE + XRP</text>
<text x="40" y="82" class="title">How much of the room did sonar see?</text>
<text x="1160" y="42" text-anchor="end" class="label">ILLUSTRATIVE COURSE</text>
<text x="1160" y="78" text-anchor="end">73–75 counts per active wheel, larger than the physical pulses</text>''']
    for index, cx in enumerate((310, 890)):
        def xy(p):
            return cx + p[0]*3, 450 - p[1]*3

        def line(points):
            return " ".join(f"{x:.2f},{y:.2f}" for x, y in map(xy, points))

        title = "Estimated path and center-ray projections" if index else "True path and first returns"
        path = run["map"]["path"] if index else [r["true_xy"] for r in run["trace"]]
        hits = run["map"]["points"] if index else [r["true_hit"] for r in run["trace"]]
        out.append(f'<rect x="{cx-270}" y="107" width="540" height="574" fill="#e9f0f1"/>')
        out.append(f'<text x="{cx-250}" y="141" class="key">{title}</text>')
        for shape in ("outline", "bin"):
            fill = "#ffffff" if shape == "outline" else "#dce6e7"
            out.append(f'<polygon points="{line(run["room"][shape])}" fill="{fill}" '
                       'stroke="#8ca1ab" stroke-width="2"/>')
        if not index:
            out.append(f'<text x="{cx}" y="263" text-anchor="middle">Bin</text>')
        for point in hits:
            x, y = xy(point)
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6" fill="#1c6bc0" opacity=".75"/>')
        out.append(f'<polyline points="{line(path)}" fill="none" stroke="#08796b" stroke-width="3"/>')
        x, y = xy(path[-1])
        out.append(f'<circle cx="{cx}" cy="450" r="5" stroke="#08796b" stroke-width="3" fill="white"/>')
        out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="#ce501c"/>')
        out.append(f'<path d="M{cx-250} 665v-6h60v6" stroke="#1a3b48" fill="none"/>')
        out.append(f'<text x="{cx-180}" y="671">20 cm</text>')
    for x, color, label in ((40, "#8ca1ab", "Simulated surfaces"), (282, "#1c6bc0", "Sonar returns"),
                            (490, "#08796b", "Route from open circle"), (771, "#ce501c", "Stop")):
        out.append(f'<circle cx="{x+6}" cy="718" r="6" fill="{color}"/>')
        out.append(f'<text x="{x+22}" y="724">{label}</text>')
    out.append('<text x="1160" y="724" text-anchor="end">Starting direction is up</text>')
    for i, (value, label) in enumerate((
        (f'{m["steps"]}', "Observations"),
        (f'{m["boundary_coverage"]:.1%}', "Boundary coverage"),
        (f'{m["median_hit_to_surface_cm"]:.2f} cm', "Median surface error"),
        (f'{m["final_pose_error_cm"]:.2f} cm', "Final position error"),
    )):
        out.append(f'<text x="{40+i*290}" y="787" class="value">{value}</text>')
        out.append(f'<text x="{40+i*290}" y="817">{label}</text>')
    out.append('<text x="40" y="872">Coverage counts wall and bin perimeter within 3 cm '
               'of a true return. Gray outlines are shown for comparison only.</text></svg>')
    return "\n".join(out) + "\n"


def _rounded(value):
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, list):
        return [_rounded(x) for x in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Replace the reference JSON and SVG")
    generate = parser.parse_args().generate
    run = _rounded(simulate())
    data = json.dumps(run, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    for file, text in ((JSON_PATH, data), (SVG_PATH, render(run))):
        if generate:
            file.write_text(text, encoding="utf-8", newline="\n")
        elif file.read_text(encoding="utf-8") != text:
            raise ValueError(f"Simulation differs from {file.name}")
    print("Generated simulation." if generate else "Verified simulation.")
    print(json.dumps(run["summary"], indent=2))


if __name__ == "__main__":
    main()
