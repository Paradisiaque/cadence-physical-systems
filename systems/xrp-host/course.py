"""A virtual XRP following a tape stripe with a separate, synthetic-lesson Pilot.

The trajectory is integrated from the model's choices. It is a demonstration on
one designed course, not a measurement of physical navigation or sensor accuracy.
No serial connection, physical controller, or lab lessons are used here.

World axes are in cm. (x, y) is the drive axle midpoint. Positive y is forward
at heading 0. Heading is in radians, increasing clockwise toward positive x.
"""

from math import cos, pi, sin, sqrt, tan
from tempfile import TemporaryDirectory

from pilot import Pilot, allowed, evaluate

DT = 0.25
AXLE_WIDTH = 15.5
LINE_OFFSET = 9.8
LINE_SPACING = 2.8
SONAR_OFFSET = 11.2
TAPE_WIDTH = 4.5
BARRIER_X = 15.0
BARRIER_Y = 84.4
TARGET_WIDTH = 8.0
BACK_WALL_Y = BARRIER_Y + 30
START_Y = -84.4
END_Y = 64.4
# Assumed no-slip wheel velocities (cm/s), not measured commands or encoders.
WHEEL_SPEEDS = {
    "forward": (14, 14),
    "left": (0, 10),
    "right": (10, 0),
    "stop": (0, 0),
    "signal": (0, 0),
}


def _demo_brain():
    """Teach the same CPU network as the lab, with synthetic examples only."""
    labels = {
        "stop": (0.10, 0.10),
        "forward": (0.85, 0.85),
        "left": (0.85, 0.10),
        "right": (0.10, 0.85),
        "signal": (0.85, 0.85),
    }
    samples = [
        {"left": left, "right": right, "cm": distance, "action": action}
        for action, (left, right) in labels.items()
        for distance in ((20,) if action == "signal" else (31, 40, 60))
    ]
    with TemporaryDirectory(prefix="cadence-course-") as tmp:
        demo = Pilot(tmp)
        # teach() refits from the seed on the whole balanced batch each time.
        # Stage the first twelve examples to train once for all thirteen.
        demo.examples.extend(samples[:-1])
        demo.teach(samples[-1], samples[-1]["action"])
        return demo.brain


def _stripe_x(y):
    # 125 cm of bends with flat lead-in and run-out sections.
    u = max(-1.0, min(1.0, (y + 12.1) / 62.5))
    return -15.0 * sin(1.5 * pi * u)


def _line_value(x, y, heading, lateral):
    sx = x + LINE_OFFSET * sin(heading) + lateral * cos(heading)
    sy = y + LINE_OFFSET * cos(heading) - lateral * sin(heading)
    # Approximate perpendicular distance to the local tangent of the tape.
    slope = _stripe_x(sy + 0.5) - _stripe_x(sy - 0.5)
    distance = abs(sx - _stripe_x(sy)) / sqrt(1 + slope**2)
    # Linear response across a 5 mm sensor footprint straddling an edge.
    coverage = min(1.0, max(0.0, 0.5 + (TAPE_WIDTH / 2 - distance) / 0.50))
    return 0.10 + 0.75 * coverage


def _range(x, y, heading):
    # Ideal ray, no beam spread, blind zone, reflections or echo noise.
    hit_x = x + tan(heading) * (BARRIER_Y - y)
    plane = BARRIER_Y if abs(hit_x - BARRIER_X) <= TARGET_WIDTH / 2 else BACK_WALL_Y
    return (plane - y) / cos(heading) - SONAR_OFFSET


def _advance(x, y, heading, left_cm, right_cm):
    """Exact constant-velocity differential drive integration over one tick."""
    turn = (left_cm - right_cm) / AXLE_WIDTH
    arc = (left_cm + right_cm) / 2
    chord = arc * sin(turn / 2) / (turn / 2) if turn else arc
    return (
        x + chord * sin(heading + turn / 2),
        y + chord * cos(heading + turn / 2),
        heading + turn,
    )


def simulate():
    """Return (isolated Cadence brain, pre-action frames, tape centerline).

    Each frame contains the predicted label and virtual wheel travel over the
    next 250 ms. Signal indicates a virtual arm request, not a servo measurement.
    A terminal choice keeps both wheels still while the model is sampled for
    another five ticks. Stop early if the result fails the lab's distance gate.
    """
    brain = _demo_brain()
    track = []
    for i in range(301):
        y = START_Y + (END_Y - START_Y) * i / 300
        track.append([_stripe_x(y), y])

    x, y, heading = _stripe_x(START_Y), START_Y, 0.0
    frames = []
    stationary = 0
    for _ in range(100):
        row = {
            "x": x,
            "y": y,
            "heading": heading,
            "left": _line_value(x, y, heading, -LINE_SPACING / 2),
            "right": _line_value(x, y, heading, LINE_SPACING / 2),
            "cm": _range(x, y, heading),
            "powered": False,
            "button": False,
            "simulated": True,
            "barrier_x": BARRIER_X,
            "barrier_y": BARRIER_Y,
            "dt": DT,
        }
        decision = evaluate(brain, row)
        choice = decision["choice"]
        if not decision["qualified"] or not allowed(choice, row):
            raise RuntimeError("Virtual course produced an unqualified or out-of-range action.")
        left_speed, right_speed = WHEEL_SPEEDS[choice]
        left_cm, right_cm = left_speed * DT, right_speed * DT
        row.update(
            choice=choice,
            signal=choice == "signal",
            wheel_left_cm=left_cm,
            wheel_right_cm=right_cm,
        )
        frames.append(row)
        x, y, heading = _advance(x, y, heading, left_cm, right_cm)
        stationary = stationary + 1 if left_cm == right_cm == 0 else 0
        if stationary == 6:
            break
    return brain, frames, track
