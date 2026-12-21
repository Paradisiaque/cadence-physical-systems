"""Offline front-range rehearsal. No device connection, commands or persistent training.

Each heading has a stationary target at the specified initial sonar distance.
Turns are idealized 90° pivots in place after stopping. There is no simulation
of turning clearance, missed obstacles, traction or the shape of an actual room.
"""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from math import exp, isfinite
from random import Random
from tempfile import TemporaryDirectory

from sensor_stream import Stream


DT = .2  # seconds per simulated observation
TAU = .22  # assumed velocity response time in seconds, including coast
MAX_FRAMES = 64  # per heading
HOLD_FRAMES = 6


def simulate(targets=(18., 21., 16.), *, speed=1.8, missing_echo=None, seed=12):
    """Return a bounded trace. Only the tracking stream's Approach advances the model."""
    if not (1 <= len(targets) <= 4 and all(isfinite(d) and 2.1 <= d < 400 for d in targets)
            and isfinite(speed) and 0 < speed <= 10):
        raise ValueError("Use one to four front targets and a positive simulated speed up to 10 cm/s.")
    rng = Random(seed)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    legs, trace = [], []
    with TemporaryDirectory() as folder, closing(Stream(folder, tracking=True)) as stream:
        for index, start in enumerate(targets):
            if index:
                stream.gap()  # a new view cannot teach the outcome of the previous heading
                now += timedelta(seconds=1)
            distance, velocity, held = start, 0., 0
            status = "frame limit"
            for tick in range(1, MAX_FRAMES + 1):
                frame = len(trace) + 1
                now += timedelta(seconds=DT)
                echo = None if frame == missing_echo else distance + rng.uniform(-.08, .08)
                packet = dict(cm=echo, left=.517, right=.572, frame=frame, time=now.isoformat(),
                              age_ms=10, connected=True, powered=True, button=False, stand=False,
                              transport="ble")
                try:
                    result = stream.accept(packet)
                except ValueError:
                    if echo is not None:
                        raise
                    stream.gap()
                    result = dict(proposal="Stop", forecast=None, correct=None)
                proposal = result["proposal"]
                trace.append(dict(heading_deg=90*index, actual_cm=distance, echo_cm=echo,
                                  proposal=proposal, forecast=result["forecast"], correct=result["correct"]))
                if proposal == "Stop":
                    status = "missing echo" if echo is None else "below 10 cm"
                    break
                held = held + 1 if proposal == "Hold" else 0
                # Exact integral of dv/dt = (requested - v) / TAU for this interval.
                requested = speed if proposal == "Approach" else 0.
                next_v = requested + (velocity - requested) * exp(-DT / TAU)
                distance -= requested*DT + (velocity - next_v)*TAU
                velocity = next_v
                if held >= HOLD_FRAMES and velocity < .02:
                    status = "held"
                    break
            # Zero requested velocity on every exit. Include the entire remaining coast.
            distance -= velocity * TAU
            if status == "held" and not 10 <= distance <= 12:
                status = "outside band after coast"
            legs.append(dict(heading_deg=90*index, frames=tick, status=status, start_cm=start,
                             final_cm=round(distance, 4),
                             overshoot_cm=round(max(0., min(start, 10.) - distance), 4)))
            if status != "held":
                break
        scores = [r["correct"] for r in trace if r["correct"] is not None]
        return dict(simulated=True, sample_seconds=DT, speed_cm_s=speed, lag_seconds=TAU,
                    frames=len(trace), updates=stream.updates, scored=len(scores), correct=sum(scores),
                    headings=legs, trace=trace)


if __name__ == "__main__":
    report = simulate()
    report.pop("trace")
    print(json.dumps(report, indent=2, allow_nan=False))
