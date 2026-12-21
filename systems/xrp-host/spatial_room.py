"""Seeded, offline XRP room for short-pulse spatial learning.

Coordinates in cm, x right and y forward. Heading increases clockwise from
+y and stays unwrapped. The scoring surface (pose, rectangles, clearance,
collision) is separate from the seven fields exposed by sense(). All room
and noise distributions are synthetic. Turns pool the five responses from
004. Forward travel uses the total of 006's single [12, 23] observation,
with randomized imbalance in either direction rather than a fixed bend.
"""
from math import cos, degrees, hypot, inf, pi, radians, sin
from random import Random


RADIUS = 11.0
AXLE = 15.5
CM_PER_COUNT = 6 * pi / 585
MAX_ECHO = 200.0
# Active wheel counts and absolute yaw change in degrees.
TURNS = ((16, 1.26470), (18, 1.2617547), (19, 2.4307203), (17, 1.47438), (13, 1.0684376))


def _layout(rng):
    """Solid walls, a front reflector, two side obstacles and a distant block."""
    boxes = [[-144, -84, 144, -80], [-144, 200, 144, 204],
             [-144, -80, -140, 200], [140, -80, 144, 200]]
    front = rng.uniform(58.25 + RADIUS, 99.75)
    half = rng.uniform(18, 33)
    # Cover the entire initial ±9° cone even at the longest starting range.
    center = rng.uniform(-half + 17, half - 17)
    boxes.append([center-half, front, center+half, front+rng.uniform(18, 36)])
    for side in (-1, 1):
        near = rng.uniform(80, 96)
        far = near + rng.uniform(20, 35)
        y = rng.uniform(-50, 108)
        a, b = sorted((near*side, far*side))
        boxes.append([a, y, b, y+rng.uniform(24, 52)])
    x = rng.uniform(-32, 32)
    y = rng.uniform(161, 173)
    half = rng.uniform(16, 38)
    boxes.append([x-half, y, x+half, y+rng.uniform(12, 23)])
    return boxes


def _ray(boxes, x, y, angle):
    """Nearest nonnegative ray entry using the x and y slabs of each box."""
    dx, dy = sin(angle), cos(angle)
    ix = 1/dx if abs(dx) > 1e-12 else None
    iy = 1/dy if abs(dy) > 1e-12 else None
    best = inf
    for a, b, c, d in boxes:
        if ix is None:
            if not a <= x <= c:
                continue
            lo, hi = -inf, inf
        else:
            lo, hi = (a-x)*ix, (c-x)*ix
            if lo > hi:
                lo, hi = hi, lo
        if iy is None:
            if not b <= y <= d:
                continue
        else:
            start, end = (b-y)*iy, (d-y)*iy
            if start > end:
                start, end = end, start
            lo, hi = max(lo, start), min(hi, end)
        lo = max(lo, 0.)
        if lo <= hi and lo < best:
            best = lo
    return best


class Room:
    def __init__(self, seed):
        rng = Random(seed)
        self.rectangles = _layout(rng)
        self.x = self.y = self.heading = 0.
        self.collision = False
        self._counts = [0, 0]
        # Polling more often must not change the next motor response.
        self._motion = Random(rng.getrandbits(64))
        self._noise = Random(rng.getrandbits(64))
        self._floor = rng.uniform(.49, .57), rng.uniform(.54, .62)
        self._trim = rng.uniform(-.45, .45)
        self._drift = rng.uniform(-.0025, .0025)
        self._ticks = 0

    def clearance(self):
        """Signed distance from the circular hull to the nearest solid, for scoring."""
        best = inf
        for a, b, c, d in self.rectangles:
            u = max(a-self.x, self.x-c)
            v = max(b-self.y, self.y-d)
            dist = hypot(max(u, 0), max(v, 0)) + min(max(u, v), 0)
            best = min(best, dist)
        return best - RADIUS

    def sense(self):
        """One forward sonar return, noisy reflectance and IMU, and signed counters.

        The unknown sonar offset is approximated by the axle midpoint. Seven
        rays span ±9°. A distant reflection is occasionally selected at an edge.
        """
        rng = self._noise
        rays = [_ray(self.rectangles, self.x, self.y, radians(self.heading+i))
                for i in range(-9, 10, 3)]
        echoes = [r for r in rays if r <= MAX_ECHO]
        cm = None
        if echoes:
            near = min(echoes)
            far = [r for r in echoes if r > near + 10]
            distance = min(far) if far and rng.random() < .08 else near
            cm = min(MAX_ECHO, max(0., distance + rng.uniform(-.16, .16)))
        return dict(cm=cm, yaw=-self.heading+self._drift*self._ticks+rng.uniform(-.04, .04),
                    left=self._floor[0]+rng.uniform(-.004, .004),
                    right=self._floor[1]+rng.uniform(-.004, .004),
                    counts=self._counts.copy(), powered=True, button=False)

    def step(self, action):
        """Simulate one 100 ms command. Contact ends the episode and latches False."""
        if action not in ("forward", "left", "right", "stop"):
            raise ValueError("Unknown simulated command")
        if self.collision or self.clearance() <= 0:
            self.collision = True
            return False
        self._ticks += 1
        if action == "stop":
            return True
        rng = self._motion
        if action == "forward":
            mean = rng.uniform(15, 20)
            skew = rng.uniform(-5.5, 5.5) + self._trim
            left, right = round(mean+skew), round(mean-skew)
            turn = (left-right)*CM_PER_COUNT/AXLE
        else:
            count, angle = rng.choice(TURNS)
            active = count + rng.randint(-2, 2)
            left, right = (0, active) if action == "left" else (active, 0)
            turn = radians(angle)*(left-right)/count*rng.uniform(.90, 1.10)
        self._counts[0] += left
        self._counts[1] += right
        travel = (left+right)*CM_PER_COUNT*.5*rng.uniform(.92, 1.02)
        half = turn/2
        chord = travel*sin(half)/half if half else travel
        mid = radians(self.heading) + half
        self.x += chord*sin(mid)
        self.y += chord*cos(mid)
        self.heading += degrees(turn)
        self.collision = self.clearance() <= 0
        return not self.collision
