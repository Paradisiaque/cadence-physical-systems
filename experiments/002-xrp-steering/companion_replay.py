"""Rebuild three simulated Cadence examples. Run python -B companion_replay.py.

Only the two floor lessons below came from a robot. All motion, feedback,
runtime sensor packets and servo gestures in this replay are simulated.
No stored weights, local lab folders, hardware modules or services are needed.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from cadence_xrp import XRPBrain
from cadence_xrp.offline import demo
import course
import range_rehearsal
import sensor_stream


# Two power-off examples from the floor profile on December 20, 2026.
# Only the measured reflectance pair, distance in cm and teacher label are used.
FLOOR_LESSONS = (
    dict(left=.5658112, right=.6148834, cm=18.2646, action="stop"),
    dict(left=.5557861, right=.601944, cm=43.04124, action="forward"),
)


def stripe():
    brain, frames, _ = course.simulate()
    final = frames[-1]
    return dict(
        neurons=brain.connectome.n, directed_synapses=len(brain.connectome.pre),
        frames=len(frames), simulated_seconds=sum(r["dt"] for r in frames),
        actions=dict(Counter(r["choice"] for r in frames)),
        max_horizontal_offset_cm=round(max(abs(r["x"] - course._stripe_x(r["y"]))
                                           for r in frames), 4),
        final_sonar_cm=round(final["cm"], 4),
        signal_held_six_frames=len(frames) >= 6 and all(
            r["signal"] and r["wheel_left_cm"] == r["wheel_right_cm"] == 0
            for r in frames[-6:]),
    )


def five_actions():
    _, report = demo()
    # Exclude wall-clock latency. The five lesson poses repeat with synthetic
    # wheel changes and previous-action inputs, not independent physical trials.
    for row in report["results"]:
        del row["settle_ms"]
        row["slots"] = list(row["slots"])
    report["matched"] = sum(r["qualified"] and r["expected"] == r["choice"]
                            for r in report["results"])
    return report


def _range_run(speed, basis):
    # simulate() creates a new temporary database for each speed. A paired score
    # compares the previous forecast with this echo, never across a heading gap.
    with patch.object(sensor_stream, "SOURCE", basis):
        run = range_rehearsal.simulate(speed=speed, seed=12)
    trace = run.pop("trace")
    changes = []
    for previous, current in zip(trace, trace[1:]):
        if current["correct"] is None:
            continue
        if previous["heading_deg"] != current["heading_deg"]:
            raise ValueError("A forecast crossed a change of heading.")
        if sensor_stream.front_band(previous["echo_cm"]) != sensor_stream.front_band(current["echo_cm"]):
            changes.append(current["correct"])
    run.update(repeat_correct=run["scored"] - len(changes),
               band_changes=len(changes), correct_on_changes=sum(changes))
    return run


def replay():
    # Stream loads its initial checkpoint by path. Redirect only this offline
    # process to a fresh two-lesson fit and restore the module setting on exit.
    with TemporaryDirectory(prefix="cadence-replay-") as folder:
        basis = Path(folder)/"floor.npz"
        XRPBrain.fit(FLOOR_LESSONS).save(basis)
        ranges = [_range_run(speed, basis) for speed in (1.8, 10.)]
    return dict(simulated=True, stripe=stripe(), five_actions=five_actions(), range=ranges)


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
