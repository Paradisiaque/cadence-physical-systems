"""Reconstruct the measured front echoes and estimated route in experiment 006.

Run python -B project.py beside the public trace.json. No device access.
Only polls have individual elapsed times. Each decision follows its matching
poll, with before and after readings kept in their recorded order.
"""
from collections import Counter
from html import escape
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "002-xrp-steering"))
from survey_map import CM_PER_COUNT, SurveyMap


def reconstruct(trace):
    """Project all readings, integrating each signed encoder change exactly once."""
    survey = SurveyMap()
    events = iter(trace["decisions"])
    pending = next(events, None)
    previous = trace["initial"]
    origin = trace["origin"]
    travel, order, markers = 0., [], []

    def observe(row, kind, counts=None):
        if not 2 <= row["cm"] <= 400:
            raise ValueError("Invalid front echo")
        survey.observe(row["yaw"] - origin, row["cm"], counts)
        order.append(kind)

    observe(previous, "initial")
    last = -1
    for poll in trace["polls"]:
        stamp = poll["elapsed_ms"]
        if stamp <= last or poll["counts"] != previous["counts"]:
            raise ValueError("Out-of-order poll or unexplained encoder movement")
        observe(poll, "poll")
        previous, last = poll, stamp
        if pending is None or pending["elapsed_ms"] != stamp:
            continue
        decision = pending
        pending = next(events, None)
        before, after = decision["before"], decision.get("after")
        if previous["counts"] != before["counts"]:
            raise ValueError("Encoder movement between poll and decision")
        observe(before, "before")
        previous = before
        delta = decision["counts"]
        if after is not None:
            if delta != [b-a for a, b in zip(before["counts"], after["counts"], strict=True)]:
                raise ValueError("Signed wheel counts disagree with the recorded response")
            observe(after, "after", delta)
            previous = after
            travel += abs(sum(delta))*CM_PER_COUNT/2
        elif any(delta) or decision["reason"] == "pulse":
            raise ValueError("Motion lacks an after-reading")
        kind = decision["choice"] if decision["reason"] == "pulse" else decision["reason"]
        markers.append((stamp, kind, survey.x, survey.y))
    if pending is not None:
        raise ValueError("Decision does not match a sensor poll")
    return dict(**survey.packet(), order=order, markers=markers, travel=travel)


INK, MUTED, GRID = "#17384a", "#496475", "#d7e4e8"
TEAL, BLUE, ORANGE, RED = "#007566", "#246aa6", "#bf5714", "#ad3758"


def render(trace):
    """Produce an annotated SVG for this specific trial from its public records."""
    data = reconstruct(trace)
    polls, markers = trace["polls"], data["markers"]
    counts = Counter(marker[1] for marker in markers)
    pulses = sum(d["reason"] == "pulse" for d in trace["decisions"])
    low = min(polls, key=lambda p: p["cm"])
    short = [p for p in polls if p["cm"] < 80]
    if len(short) != 1 or low != short[0] or counts["right"] != 3:
        raise ValueError("This annotated figure is specific to the 006 trial")
    index = polls.index(low)
    neighbors = polls[index-1]["cm"], polls[index+1]["cm"]
    unusual = [i for i, k in enumerate(data["order"]) if k == "poll"][index]
    near = data["points"][unusual]
    main = [p for i, p in enumerate(data["points"]) if i != unusual]
    right = [(x,y) for _, kind, x,y in markers if kind == "right"]
    out = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1080" viewBox="0 0 1200 1080">
<title>Cadence XRP · Recorded front ranges and estimated path</title>
<desc>{pulses} pulses gave about {data["travel"]:.2f} cm of estimated travel. All {len(data["points"])}
front echoes are projected. One poll reported {low["cm"]:.2f} cm at {low["elapsed_ms"]/1000:.2f} seconds.
The plotted points do not establish a physical surface.</desc>
<style>text{{font-family:Inter,Helvetica,Arial,sans-serif;font-variant-numeric:tabular-nums}}
.label{{font-weight:700;letter-spacing:1.5px}}</style>
<rect width="1200" height="1080" fill="#eef4f5"/>
<rect width="1200" height="123" fill="{INK}"/>
<rect x="25" y="144" width="563" height="482" rx="14" fill="#fff"/>
<rect x="610" y="144" width="565" height="482" rx="14" fill="#fff"/>
<rect x="25" y="647" width="1150" height="363" rx="14" fill="#fff"/>''']

    def label(x, y, value, size=16, color=INK, weight=400, align="start", tag=""):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{align}" class="{tag}">'
                   f'{escape(str(value))}</text>')

    def line(x, y, u, v, color=GRID, width=1):
        out.append(f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" '
                   f'stroke-width="{width}" fill="none"/>')

    def dot(x, y, color, radius=3, alpha=1):
        out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" '
                   f'fill="{color}" opacity="{alpha}"/>')

    def marker(x, y, kind):
        if kind == "forward":
            dot(x, y, TEAL, 4.3)
        elif kind == "right":
            out.append(f'<path d="M{x:.2f} {y-5:.2f}l5 5 -5 5 -5 -5Z" fill="{ORANGE}"/>')
        else:
            out.append(f'<rect x="{x-4:.2f}" y="{y-4:.2f}" width="8" height="8" fill="{INK}"/>')

    label(45, 42, "CADENCE   /   XRP     •     EXPERIMENT 006", 14, "#81dfcc", tag="label")
    label(45, 91, "Steering and front sonar", 36, "#ffffff", 700)
    for x, title, value in [(685, "PULSES", pulses), (837, "EST. TRAVEL", f'{data["travel"]:.2f} cm'),
                            (1055, "ECHOES", len(data["points"]))]:
        label(x, 44, title, 13, "#b8d3dd", tag="label")
        label(x, 90, value, 31, "#ffffff", 650)

    label(49, 182, "01   Estimated route", 23, INK, 700)
    label(49, 208, "Wheel counts and IMU yaw · centimeters from start", 15, MUTED)
    label(634, 182, "02   Front echo projections", 23, INK, 700)
    label(634, 208, "All observations · separate scale, cropped to the returns", 15, MUTED)
    # Both panels have equal x/y scales internally. They differ by a factor of 4.5.
    def axes(cx, scale, low_y, high_y, step_y, ticks):
        X = lambda v: cx + v*scale
        Y = lambda v: 547 - (v-low_y)*scale
        for v in range(low_y, high_y+1, step_y):
            line(X(ticks[0]), Y(v), X(ticks[-1]), Y(v))
            label(X(ticks[0])-11, Y(v)+5, v, 14, MUTED, align="end")
        for v in ticks:
            line(X(v), Y(low_y), X(v), Y(high_y), "#9eb9c4" if v == 0 else GRID)
            label(X(v), 572, f"{v:+}" if v else "0", 14, MUTED, align="middle")
        return X, Y

    X, Y = axes(208, 31, 0, 10, 2, [-4,-2,0,2,4])
    path = " ".join(f"{X(x):.2f},{Y(y):.2f}" for x,y in data["path"])
    out.append(f'<polyline points="{path}" stroke="{TEAL}" stroke-width="3" fill="none"/>')
    dot(X(0), Y(0), INK, 6)
    dot(X(0), Y(0), "#fff", 3)
    for _, kind, x, y in markers:
        if kind == "stop":
            # Stop shares the first pulse's pose. Place its marker on a leader.
            line(X(x)+9, Y(y), 349, Y(y), INK)
            marker(349, Y(y), kind)
            label(365, Y(y)+5, "Stop after pulse 1", 15, INK)
        else:
            marker(X(x), Y(y), kind)
    label(X(0)-12, Y(0)-5, "Start", 14, INK, 600, "end")
    line(X(data["x"])+9, Y(data["y"]), 352, 252, ORANGE)
    label(365, 252, "Final estimate", 17, INK, 700)
    label(365, 277, f'{data["y"]:.2f} cm ahead', 16, MUTED)
    label(365, 300, f'{data["x"]:.2f} cm right', 16, MUTED)
    label(365, 323, f'{data["bearing"]:.2f}° clockwise', 16, MUTED)
    line(X(right[0][0])+10, Y(right[0][1]), 352, 397, ORANGE)
    label(365, 396, "Two right pulses", 16, ORANGE, 650)
    label(365, 419, "A third ends the run.", 15, MUTED)
    label(49, 602, "Up is the starting direction. Right is positive x.", 15, MUTED)

    X, Y = axes(735, 310/45, 50, 95, 5, [-10,0,10,20])
    for x, y in main:
        dot(X(x), Y(y), BLUE, 3.15, .48)
    dot(X(near[0]), Y(near[1]), RED, 5.5)
    line(X(max(x for x,y in main))+9, Y(90.5), 893, 268, BLUE)
    label(905, 269, f"{len(main)} projected returns", 16, BLUE, 700)
    label(905, 293, f"{min(y for x,y in main):.2f}–{max(y for x,y in main):.2f} cm ahead", 16, MUTED)
    label(905, 342, "Each dot uses the beam", 16, MUTED)
    label(905, 364, "center and estimated pose.", 16, MUTED)
    label(905, 386, "A cluster cannot identify", 16, MUTED)
    label(905, 408, "a wall or object.", 16, MUTED)
    line(X(near[0])+10, Y(near[1]), 893, 494, RED)
    label(905, 495, "One shorter echo", 16, RED, 700)
    label(905, 519, f'{low["cm"]:.2f} cm from the robot', 16, MUTED)
    label(905, 541, f'{near[1]:.2f} cm ahead of start', 16, MUTED)
    kinds = Counter(data["order"])
    label(634, 602, f'1 initial  +  {kinds["poll"]} polls  +  {kinds["before"]} before  +  '
          f'{kinds["after"]} after. Distances in cm.', 15, MUTED)

    label(49, 687, "03   Range readings and decisions", 23, INK, 700)
    label(49, 713, "Dots show individual front sonar polls in cm. Symbols below show decision times.",
          15, MUTED)
    end = math.ceil(polls[-1]["elapsed_ms"]/5000)*5
    T = lambda ms: 89+ms/1000/end*1043
    R = lambda cm: 893-(cm-50)*3.42
    for v in (50,60,70,80,90):
        line(89,R(v),1132,R(v))
        label(76,R(v)+5,v,14,MUTED,align="end")
    for s in range(0,end+1,5):
        line(T(1000*s),741,T(1000*s),931)
        label(T(1000*s),953,f"{s} s",14,MUTED,align="middle")
    for p in polls:
        dot(T(p["elapsed_ms"]),R(p["cm"]),RED if p is low else BLUE,5 if p is low else 3)
    t = T(low["elapsed_ms"])
    line(t+9,R(low["cm"]),t+45,839,RED)
    out.append(f'<rect x="{t+50:.2f}" y="822" width="513" height="50" fill="#fff"/>')
    label(t+56,838,f'{low["cm"]:.2f} cm at {low["elapsed_ms"]/1000:.2f} s',17,RED,700)
    label(t+56,861,f"Adjacent polls measured {neighbors[0]:.2f} and {neighbors[1]:.2f} cm. Cause unknown.",15,MUTED)
    line(89,916,1132,916,"#afc6cd",1.5)
    for stamp, kind, _, _ in markers:
        marker(T(stamp),916,kind)
    for x, kind, name in [(90,"forward","forward pulses"), (309,"right","right pulses"),
                          (515,"stop","stop decision")]:
        marker(x,983,kind)
        label(x+15,988,f"{counts[kind]} {name}",15)
    label(1132,988,"Elapsed seconds",14,MUTED,align="end")
    label(46,1040,"Projection assumes 6 cm wheels, 585 counts per revolution, no slip and a sonar origin at the axle midpoint.",15,MUTED)
    label(46,1063,"Yaw drift, wheel slip and beam width can shift these estimates. No independent position or surface measurement was recorded.",15,MUTED)
    out.append("</svg>")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    source = json.loads((HERE / "trace.json").read_text(encoding="utf-8"))
    (HERE / "projection.svg").write_text(render(source), encoding="utf-8", newline="\n")
