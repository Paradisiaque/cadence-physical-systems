"""Moving XRP sonar survey in cm. The initial heading is up and +x is right.

The IMU supplies unwrapped, counterclockwise yaw in degrees. Wheel deltas
span the same two stationary observations, including coast. Assume constant
curvature, nominal 60 mm wheels, 585 counts per turn and no slip. The sonar
offset from the axle is unknown, so each return is projected along the beam
center from the estimated axle midpoint. Drift, slip and beam width can shift
hits. Unobserved space is unknown and the map cannot authorize a movement.
"""
from html import escape
import math
from pathlib import Path


CM_PER_COUNT = math.pi * 6 / 585


def _finite(value):
    return type(value) in (float, int) and -math.inf < value < math.inf


class SurveyMap:
    def __init__(self):
        self.x = self.y = self.bearing = 0.
        self._yaw = None
        self._path = [[0., 0.]]
        self._points = []

    def observe(self, yaw, cm, counts=None):
        """Use no counts for the initial pose. A missing echo still updates the pose."""
        if not _finite(yaw):
            raise ValueError("Expected a finite IMU yaw.")
        if counts is None:
            counts = (0, 0)
        if (not isinstance(counts, (tuple, list)) or len(counts) != 2
                or any(type(n) is not int or abs(n) > 2**31 for n in counts)):
            raise ValueError("Expected two signed encoder deltas.")
        if self._yaw is None and any(counts):
            raise ValueError("Observe the stationary origin before the first movement.")
        try:
            yaw = float(yaw)
        except OverflowError as exc:
            raise ValueError("IMU yaw outside the numeric range.") from exc
        turn = 0. if self._yaw is None else self._yaw - yaw
        if not math.isfinite(turn):
            raise ValueError("Invalid yaw change.")
        distance = sum(counts) * CM_PER_COUNT / 2
        if distance:
            # Integrate the arc as short chords, even when yaw crosses a full
            # revolution. The mean counts give arc length, not chord length.
            steps = min(72, max(1, math.ceil(abs(turn) / 10)))
            half = math.radians(turn / steps) / 2
            chord = distance / steps * (math.sin(half) / half if half else 1.)
            for i in range(steps):
                heading = math.radians(self.bearing) + (2*i + 1) * half
                self.x += chord * math.sin(heading)
                self.y += chord * math.cos(heading)
                self._path.append([self.x, self.y])
        self._yaw = yaw
        self.bearing = (self.bearing + turn) % 360
        if _finite(cm) and 2 <= cm <= 400:
            heading = math.radians(self.bearing)
            self._points.append([self.x + cm*math.sin(heading), self.y + cm*math.cos(heading)])

    def packet(self):
        """Return an independent JSON snapshot. Past hits stay in their original frame."""
        return dict(x=self.x, y=self.y, bearing=self.bearing,
                    path=[p.copy() for p in self._path], points=[p.copy() for p in self._points])


def write_svg(packet, path):
    """Write a standalone, equally scaled map. Set packet['source'] to label the run."""
    x, y, bearing = packet["x"], packet["y"], packet["bearing"]
    route, hits = packet["path"], packet["points"]
    positions = [*route, *hits, (x, y)]
    if not route or not _finite(bearing) or not all(
        _finite(a) and _finite(b) for a, b in positions
    ):
        raise ValueError("Expected a finite survey packet with an initial pose.")
    xs, ys = zip(*positions)
    # Reserve a margin for the pose arrow in the 708 × 576 px plot.
    scale = min(620 / max(20, max(xs)-min(xs)), 488 / max(20, max(ys)-min(ys)))
    ox = 394 - (max(xs)+min(xs))*scale/2
    oy = 408 + (max(ys)+min(ys))*scale/2
    base = 10 ** math.floor(math.log10(72/scale))
    unit = next(base*n for n in (1, 2, 5, 10) if base*n*scale >= 72)
    spacing = unit*scale
    source = escape(" ".join(str(packet.get("source") or "Source unspecified").split())[:48])
    svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="780" viewBox="0 0 1100 780">
<title>XRP sonar survey · {source}</title>
<desc>Estimated route and sonar returns. The initial direction is up. Blank space is unknown.</desc>
<style>
text {{font-family:Inter,Helvetica,Arial,sans-serif; fill:#19333a; font-size:17px}}
.title {{font-size:36px; font-weight:700}} .label {{font-size:13px; letter-spacing:1.8px; font-weight:700; fill:#49646b}}
.note {{font-size:15px; fill:#49646b}} .value {{font-size:21px; font-weight:600}}
</style>
<rect width="1100" height="780" fill="#f8faf9"/>
<text x="40" y="49" class="label">XRP  /  SONAR</text>
<text x="40" y="92" class="title">Survey map</text>
<text x="1060" y="49" text-anchor="end" class="label">SOURCE</text>
<text x="1060" y="87" text-anchor="end" class="value">{source}</text>
<rect x="40" y="120" width="708" height="576" fill="#edf2f2"/>
<g stroke="#dbe5e5">"""]
    for i in range(math.ceil((40-ox)/spacing), math.floor((748-ox)/spacing)+1):
        svg.append(f'<path d="M{ox+i*spacing:.2f} 120v576"/>')
    for i in range(math.ceil((120-oy)/spacing), math.floor((696-oy)/spacing)+1):
        svg.append(f'<path d="M40 {oy+i*spacing:.2f}h708"/>')
    svg.append('</g><g fill="#2069ac" opacity=".85">')
    for a, b in hits:
        svg.append(f'<circle cx="{ox+a*scale:.2f}" cy="{oy-b*scale:.2f}" r="3.8"/>')
    line = " ".join(f"{ox+a*scale:.2f},{oy-b*scale:.2f}" for a, b in route)
    svg.append(f"""</g>
<polyline points="{line}" fill="none" stroke="#00796c" stroke-width="4" stroke-linejoin="round"/>
<circle cx="{ox:.2f}" cy="{oy:.2f}" r="7" fill="white" stroke="#00796c" stroke-width="3"/>
<g transform="translate({ox+x*scale:.2f} {oy-y*scale:.2f}) rotate({bearing:.3f})">
  <circle r="20" fill="#fff" fill-opacity=".72"/>
  <path d="M0 -19 L12 12 L0 7 L-12 12 Z" fill="#db581f" stroke="white" stroke-width="2"/>
</g>
<path d="M40 729v9h{spacing:.2f}v-9" stroke="#19333a" fill="none" stroke-width="2"/>
<text x="{55+spacing:.2f}" y="742">{unit:g} cm</text>
<text x="748" y="742" class="note" text-anchor="end">Up is the initial direction</text>
<text x="790" y="145" class="label">ESTIMATED POSE</text>""")
    for i, (name, value) in enumerate((("X", f"{x:.1f} cm"), ("Y", f"{y:.1f} cm"),
                                       ("Bearing", f"{round(bearing, 1)%360:.1f}°"))):
        at = 192 + i*44
        svg.append(f'<text x="790" y="{at}">{name}</text>'
                   f'<text x="1060" y="{at}" text-anchor="end" class="value">{value}</text>')
    svg.append(f"""<text x="790" y="311" class="note">Clockwise from the start</text>
<path d="M790 342h270 M790 571h270" stroke="#cbd9d9"/>
<text x="790" y="383" class="label">MAP KEY</text>
<circle cx="803" cy="423" r="6" fill="white" stroke="#00796c" stroke-width="3"/>
<text x="830" y="429">Start</text>
<path d="M791 461h24" stroke="#00796c" stroke-width="4"/>
<text x="830" y="467">Estimated route</text>
<path d="M803 488l8 18-8-3-8 3Z" fill="#db581f"/>
<text x="830" y="505">Latest pose</text>
<circle cx="803" cy="537" r="4" fill="#2069ac"/>
<text x="830" y="543">Sonar returns ({len(hits)})</text>
<text x="790" y="614" class="value">Blank space is unknown</text>
<text x="790" y="647" class="note">Wheel slip, gyro drift and sensor</text>
<text x="790" y="670" class="note">offset can shift these estimates.</text>
</svg>""")
    Path(path).write_text("\n".join(svg), encoding="utf-8")
