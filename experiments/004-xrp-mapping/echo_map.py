"""Compare two projections of the same XRP sonar returns, entirely offline.

All IMU changes enter the first projection. The second accumulates signed
before-to-after yaw only for pulses with encoder motion, including coast.
This can suppress stationary drift but will also miss genuine motion between
pulses. Neither projection identifies reflectors or establishes free space.
"""
from collections import defaultdict
from itertools import pairwise
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "002-xrp-steering"))
from survey_map import SurveyMap


GAP_CM = 5.


def _bands(ranges):
    """A descriptive split at the largest adjacent gap of at least five cm."""
    groups, gaps = [[]], []
    for distance in sorted(ranges):
        if groups[-1] and distance - groups[-1][-1] >= GAP_CM:
            prev = groups[-1][-1]
            gaps.append(dict(low_cm=prev, high_cm=distance, width_cm=distance-prev))
            groups.append([])
        groups[-1].append(distance)
    split = None
    if gaps:
        widest = max(gaps, key=lambda g: g["width_cm"])
        split = (widest["low_cm"] + widest["high_cm"]) / 2
    clusters = [dict(count=len(g), min_cm=g[0], median_cm=median(g), max_cm=g[-1]) for g in groups]
    return clusters, gaps, split


def _frames(rows, feedback):
    """Yield (measured yaw, gated yaw, range, wheel deltas) in acquisition order."""
    events = {pulse["seq"]: pulse for pulse in feedback}
    if len(events) != len(feedback):
        raise ValueError("Duplicate pulse.")
    gated = 0.
    previous = None
    for entry in rows:
        row = entry["reading"]
        if previous is not None and row["counts"] != previous["counts"]:
            raise ValueError("Unexplained encoder change between polls.")
        yield row["yaw"], gated, row["cm"], None
        previous = row
        pulse = events.pop(entry["seq"], None)
        if pulse is None:
            continue
        before, after, counts = pulse["before"], pulse["after"], pulse["counts"]
        if (pulse["reading"] != row or row["counts"] != before["counts"]
                or len(counts) != 2 or counts != [a-b for a, b in zip(
                    after["counts"], before["counts"], strict=True)]):
            raise ValueError("Pulse does not match its poll or encoder deltas.")
        delta = after["yaw"] - before["yaw"]
        if not math.isclose(delta, pulse["yaw_delta"], abs_tol=1e-8):
            raise ValueError("Pulse yaw change disagrees with measured yaw.")
        yield before["yaw"], gated, before["cm"], None
        if any(counts):
            gated += delta
        yield after["yaw"], gated, after["cm"], counts
        previous = after
    if events:
        raise ValueError("Pulse without a matching poll.")


def _project(frames, column, split):
    survey = SurveyMap()
    origin = frames[0][column]
    bins = defaultdict(list)
    bearings = []
    for frame in frames:
        yaw, cm, counts = frame[column], frame[2], frame[3]
        survey.observe(yaw, cm, counts)
        heading = origin - yaw
        bearings.append(heading)
        if cm is not None:
            # Each 1-degree bin covers [center - 0.5, center + 0.5).
            bins[math.floor(heading + .5)].append(cm)
    by_angle = []
    for angle, values in sorted(bins.items()):
        near = sum(cm < split for cm in values) if split is not None else None
        by_angle.append(dict(bearing_deg=angle, count=len(values), near=near,
                             far=len(values)-near if near is not None else None,
                             min_cm=min(values), median_cm=median(values), max_cm=max(values)))
    return dict(packet=survey.packet(), bins=by_angle, final_bearing_deg=bearings[-1],
                bearing_range_deg=[min(bearings), max(bearings)])


def analyze(rows, feedback):
    """Return JSON-ready geometry and range statistics for a public study timeline.

    Poll readings and each pulse's two extra readings are retained, including
    repeats at the same pose. ranges_cm aligns with both packets' points.
    Missing echoes advance the pose but contribute no hit. With no gap above
    the cutoff, near/far counts are null because only one band was observed.
    """
    if not rows or any(a["seq"] >= b["seq"] for a, b in pairwise(rows)):
        raise ValueError("Expected a nonempty, ordered poll sequence.")
    frames = list(_frames(rows, feedback))
    ranges = [cm for _, _, cm, _ in frames if cm is not None]
    if not ranges or not all(type(cm) in (int, float) and 2 <= cm <= 400 for cm in ranges):
        raise ValueError("Expected valid sonar echoes between 2 and 400 cm.")
    clusters, gaps, split = _bands(ranges)
    near = sum(cm < split for cm in ranges) if split is not None else None
    return dict(
        samples=len(rows), pulses=len(feedback), echoes=len(ranges), missed=len(frames)-len(ranges),
        ranges_cm=ranges, clusters=clusters, gaps=gaps, gap_threshold_cm=GAP_CM, split_cm=split,
        near=near, far=len(ranges)-near if near is not None else None,
        yaw_change_outside_pulses_deg=frames[-1][0]-frames[0][0]-sum(p["yaw_delta"] for p in feedback),
        uncorrected=_project(frames, 0, split), gated=_project(frames, 1, split),
        interpretation=("Ranges are measured along the beam. Positions are projections from an "
                        "estimated axle midpoint. Bands do not identify or locate objects. "
                        "Unobserved space and floor clearance are unknown."),
    )


def _viewports(data):
    """Keep the same cm scale on both axes and in both panels."""
    points = [(*point, cm) for key in ("uncorrected", "gated")
              for point, cm in zip(data[key]["packet"]["points"], data["ranges_cm"], strict=True)]
    scale = 240 / max(3, math.ceil(max(abs(x) for x, _, _ in points) + .6))
    split = data["split_cm"]
    if split is not None:
        groups = [[y for _, y, cm in points if (cm >= split) == far] for far in (True, False)]
        centers = [round((min(group)+max(group))/2) for group in groups]
        if ((centers[0]-centers[1])*scale > 172 and
                all(abs(y-mid)*scale < 78 for group, mid in zip(groups, centers) for y in group)):
            return scale, [(258, 172, centers[0]), (462, 172, centers[1])]
    ys = [y for _, y, _ in points]
    return min(scale, 356/max(1, max(ys)-min(ys))), [(258, 376, (min(ys)+max(ys))/2)]


def _ticks(center, pixels, scale, spacing):
    """Grid ticks in cm, with space for the labels along the edges."""
    unit = 10 ** math.floor(math.log10(spacing / scale))
    step = next(unit*k for k in (1, 2, 5, 10) if unit*k*scale >= spacing-1e-9)
    radius = (pixels/2-7)/scale
    for index in range(math.ceil((center-radius)/step), math.floor((center+radius)/step)+1):
        yield index*step


def write_svg(analysis, path):
    """Write equally scaled, aligned views of both sets of projected returns."""
    scale, windows = _viewports(analysis)
    near, far = "#03776f", "#bb501e"
    split = analysis["split_cm"]
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="984" viewBox="0 0 1240 984"
font-family="Helvetica,Arial,sans-serif" font-size="16" fill="#203343">
<title>XRP sonar returns with two heading estimates</title>
<desc>Equal-scale projections of measured ranges. Positions are estimates. Blank space is unknown.</desc>
<rect width="1240" height="984" fill="#f3f5f3"/>''']
    styles = dict(kicker='font-size="14" font-weight="bold" letter-spacing="2" fill="#146963"',
                  title='font-size="38" font-weight="bold"', heading='font-size="23" font-weight="bold"',
                  small='font-size="14" fill="#4b616e"', note='fill="#425766"',
                  near=f'fill="{near}" font-weight="bold"', far=f'fill="{far}" font-weight="bold"')
    add = svg.append

    def label(x, y, text, style="note", anchor="start"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" {styles[style]} text-anchor="{anchor}">{text}</text>')

    label(40, 36, "XRP   /   SONAR SURVEY", "kicker")
    label(1200, 36, f'{analysis["samples"]} polls   ·   {analysis["pulses"]} pulses   ·   '
                    f'{analysis["echoes"]} returns', anchor="end")
    label(40, 87, "Two heading estimates for the same sonar returns", "title")
    ranges = analysis["ranges_cm"]
    if split is None:
        label(40, 132, f"One range band   ·   {min(ranges):.2f}–{max(ranges):.2f} cm", "near")
    else:
        low = max(cm for cm in ranges if cm < split)
        high = min(cm for cm in ranges if cm >= split)
        label(40, 132, f'Near   ·   {analysis["near"]} returns   ·   {min(ranges):.2f}–{low:.2f} cm', "near")
        label(456, 132, f'Far   ·   {analysis["far"]} returns   ·   {high:.2f}–{max(ranges):.2f} cm', "far")
        label(1200, 132, f"Gap between bands   {high-low:.2f} cm", anchor="end")

    bins = sorted({r["bearing_deg"] for k in ("uncorrected", "gated") for r in analysis[k]["bins"]})
    for x, key, title in [(40, "uncorrected", "All IMU yaw changes"),
                          (630, "gated", "Yaw during encoder motion")]:
        view = analysis[key]
        cx = x + 306
        add(f'<rect x="{x}" y="164" width="570" height="682" rx="14" fill="white"/>')
        label(x+24, 204, title, "heading")
        label(x+24, 234, f'Final bearing {view["final_bearing_deg"]:+.2f}°   ·   '
                         f'{len(view["bins"])} occupied 1° bins')
        for top, height, center in windows:
            middle = top+height/2
            add(f'<rect x="{cx-240}" y="{top}" width="480" height="{height}" fill="#f2f6f7"/>')
            for tick in _ticks(0, 480, scale, 54):
                px = cx + tick*scale
                color = "#8da8b2" if not tick else "#d9e4e7"
                add(f'<path d="M{px:.2f} {top}v{height}" stroke="{color}"/>')
                if top+height == 634:
                    label(px, 657, f"{tick:g}", "small", "middle")
            for tick in _ticks(center, height, scale, 33):
                py = middle-(tick-center)*scale
                add(f'<path d="M{cx-240} {py:.2f}h480" stroke="#d9e4e7"/>')
                label(cx-10-240, py+5, f"{tick:g}", "small", "end")
            for (dx, dy), cm in zip(view["packet"]["points"], ranges, strict=True):
                py = middle-(dy-center)*scale
                if top <= py <= top + height:
                    color = far if split is not None and cm >= split else near
                    add(f'<circle cx="{cx+dx*scale:.2f}" cy="{py:.2f}" r="3.1" '
                        f'fill="{color}" fill-opacity=".52"/>')
        if len(windows) == 2:
            label(cx, 451, "Intermediate interval omitted", "small", "middle")
        label(cx, 684, "Lateral position (cm)   ·   positive to the right", "small", "middle")
        add(f'<path d="M{x+24} 701h522" stroke="#dae3e5"/>')
        label(x+24, 728, "Return counts by heading   ·   positive clockwise", "small")
        by_angle = {b["bearing_deg"]: b for b in view["bins"]}
        if len(bins) <= 10:
            label(x+24, 759, "Bearing", "small")
            labels = [("count", "All", "near")] if split is None else [
                ("near", "Near", "near"), ("far", "Far", "far")]
            for i, (_, name, style) in enumerate(labels):
                label(x+24, 790+29*i, name, style)
            for i, degree in enumerate(bins):
                col = x+98+448*(i+.5)/len(bins)
                label(col, 759, f"{degree:+d}°" if degree else "0°", "small", "middle")
                for j, (field, _, style) in enumerate(labels):
                    label(col, 790+29*j, by_angle.get(degree, {}).get(field, "–"), style, "middle")
        else:
            low, high = view["bearing_range_deg"]
            label(x+24, 770, f"Heading span   {low:+.2f}° to {high:+.2f}°")
            label(x+24, 805, "See the accompanying data for all 1° counts.", "small")

    label(40, 882, "These close-ups show forward position vertically and lateral position horizontally, in cm from the starting axle midpoint.")
    drift = analysis["yaw_change_outside_pulses_deg"]
    label(40, 914, f"Yaw outside pulse windows was {drift:+.2f}° (positive counterclockwise). The right panel omits this change, which may include drift or motion.")
    label(40, 946, "Dots are projections along the beam. Sonar ranges alone cannot identify or locate objects or establish clear floor.")
    add("</svg>")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
