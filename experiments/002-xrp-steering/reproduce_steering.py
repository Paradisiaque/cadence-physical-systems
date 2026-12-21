"""Reproduce experiment 002 offline. Only --generate writes published artifacts."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import companion_replay
import explore_sim
import replay_physical
from steering import Steering
from steering_study import study, training_rows
from survey_map import write_svg


ROOT = Path(__file__).resolve().parent
RAW = ("raw/preflight.csv", "raw/ble-preview.csv", "raw/turns.json")
JSON_FILES = ("simulation/lessons.json", "simulation/results.json", "simulation/course.json",
              "simulation/missed-echo.json", "summary.json")
MAPS = ("simulation/course-map.svg", "physical-map.svg")
SEED = 12
MISSED_ECHO = 8
REL_TOL, ABS_TOL = 1e-7, 1e-9


def _rebuild():
    model = Steering.fit()
    layout = model.brain.describe()["layout"]
    network = {k: layout[k] for k in ("inputs", "senses", "modules", "observers",
                                      "slots", "neurons", "synapses")}
    network.update(seed=layout["composition"]["seed"], updates=model.brain.learner.updates)
    lessons = training_rows()
    grid, rows = study(model)
    course = explore_sim.simulate(model, seed=SEED)
    missed = explore_sim.simulate(model, seed=SEED, missed_echo_at=MISSED_ECHO)
    last = missed["trace"][-1]
    if (last["step"] != MISSED_ECHO or last["cm"] is not None or last["choice"] is not None
            or last["action"] != "stop" or last["reason"] != "missing_or_invalid_echo"):
        raise ValueError("Missing echo failed to stop the simulated course before inference")
    physical, packet = replay_physical.replay(model)
    summary = dict(
        steering_network=network,
        simulation=dict(training_rows=len(lessons), study=grid, course=course["metrics"],
                        missed_echo=missed["metrics"], companions=companion_replay.replay()),
        physical=dict(**physical, map=packet),
    )
    return dict(zip(JSON_FILES, (lessons, rows, course, missed, summary), strict=True))


def _read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def _write(name, value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    (ROOT / name).write_text(text + "\n", encoding="utf-8", newline="\n")


def _hashes():
    # Only explicitly named, sanitized data and derived artifacts belong here.
    return {name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (*RAW, *JSON_FILES, *MAPS)}


def _manifest(summary):
    physical = summary["physical"]
    return dict(
        id="002-xrp-steering", creator="Paradisiaque", version="1.0.0",
        data_license="CC-BY-4.0",
        software=dict(python=f"{sys.version_info.major}.{sys.version_info.minor}",
                      cadence_net=version("cadence-net"), numpy=version("numpy"), backend="cpu"),
        units=dict(
            left_right="Normalized reflectance in [0, 1].",
            distance="Centimeters for sonar, map coordinates and path. Speeds in cm/s.",
            angle="Degrees. Positive yaw is counterclockwise. Positive bearing, goal and "
                  "steering error are clockwise. Maps start facing +y with +x to the right.",
            counts="Signed left and right encoder increments. Nominal 585 per 6 cm wheel turn.",
            slots="Binary left wheel, right wheel and arm, in that order.",
            timing="Relative milliseconds for physical data. Simulated time is in seconds.",
            accuracy="Fraction correct. Balanced accuracy is the mean of per-class recalls.",
        ),
        conditions=dict(
            physical=dict(
                platform="XRP", transport=physical["transport"], power="battery",
                session=physical["context"]["session"], limits=physical["limits"],
                forward_cm=physical["forward"]["range_cm"],
                forward_max_alignment_deg=physical["forward"]["max_alignment_deg"],
                observations=physical["observations"],
                timing="limit_ms is the nominal request. drive_max_ms is the separate "
                       "acceptance limit for the board interval through shutdown.",
            ),
            steering=summary["steering_network"],
            grid_shuffle_seed=summary["simulation"]["study"]["shuffle_seed"],
            simulation=dict(seed=SEED, room_cm=explore_sim.ROOM_CM, axle_cm=explore_sim.AXLE_CM,
                            clearance_cm=explore_sim.CLEARANCE_CM,
                            targets_deg=list(explore_sim.TARGETS_DEG),
                            missing_echo_zero_based_step=MISSED_ECHO),
        ),
        provenance=dict(
            physical="Sanitized Bluetooth preview, preflight and survey records. Five "
                     "preview observations each have three hypothetical cues. The 20 "
                     "preflight rows retain sensors only. Two turn decisions have board "
                     "responses. The host withheld forward before a third vote.",
            redactions="Removed identifiers, absolute timestamps, board ticks, absolute "
                       "IMU yaw and unrelated hashes. Preview and preflight each use "
                       "their own relative origin. Survey readings continue preflight.",
            checkpoint_sha256=physical["checkpoint_sha256"],
            replay="The digest identifies the recorded steering checkpoint. The public "
                   "replay refits synthetic lessons and checks behavior. It cannot "
                   "authenticate the original recording or establish checkpoint identity.",
            maps="SurveyMap uses nominal wheel geometry, no slip and a sonar origin at "
                 "the estimated axle midpoint. No external pose measurements were made.",
            simulation="The steering grid, room, fault injection and companion trajectories "
                       "are synthetic. The range companion starts from two measured floor "
                       "examples embedded in companion_replay.py.",
        ),
        verification=dict(float_rel_tol=REL_TOL, float_abs_tol=ABS_TOL),
        sha256=_hashes(),
    )


def _compare(expected, actual, key):
    """Exact structure, labels, booleans and counts. Tolerate numerical roundoff."""
    if type(expected) is type(actual):
        if isinstance(expected, dict) and expected.keys() == actual.keys():
            for name in expected:
                _compare(expected[name], actual[name], f"{key}.{name}")
            return
        if isinstance(expected, list) and len(expected) == len(actual):
            for index, value in enumerate(expected):
                _compare(value, actual[index], f"{key}[{index}]")
            return
        if isinstance(expected, float):
            if math.isfinite(actual) and math.isclose(expected, actual,
                                                      rel_tol=REL_TOL, abs_tol=ABS_TOL):
                return
        elif expected == actual:
            return
    if isinstance(expected, (list, dict)):
        raise ValueError(f"{key} has a different structure")
    raise ValueError(f"{key} differs, expected {expected!r}, obtained {actual!r}")


def generate():
    """Explicitly replace the derived files, leaving all three raw inputs intact."""
    outputs = _rebuild()
    (ROOT / "simulation").mkdir(exist_ok=True)
    for name, value in outputs.items():
        _write(name, value)
    summary = outputs["summary.json"]
    write_svg(outputs["simulation/course.json"]["map"], ROOT / MAPS[0])
    write_svg(summary["physical"]["map"], ROOT / MAPS[1])
    _write("manifest.json", _manifest(summary))
    return summary


def verify():
    """Check published bytes first, then independently recompute every JSON artifact."""
    manifest = _read("manifest.json")
    _compare(manifest["sha256"], _hashes(), "manifest.sha256")
    outputs = _rebuild()
    for name, actual in outputs.items():
        _compare(_read(name), actual, name)
    summary = outputs["summary.json"]
    # The recorded package versions describe the generating environment.
    metadata = _manifest(summary)
    metadata["software"] = manifest["software"]
    _compare(manifest, metadata, "manifest")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help=(
        "Replace the derived JSON, SVG and manifest files from the existing public raw data."))
    generate_files = parser.parse_args().generate
    summary = generate() if generate_files else verify()
    simulation, physical = summary["simulation"], summary["physical"]
    grid, course = simulation["study"], simulation["course"]
    votes = physical["summary"]
    print("Generated experiment 002." if generate_files else "Verified experiment 002.")
    print(f"Simulation matched {grid['correct']}/{grid['total']} grid labels. "
          f"The course ended after {course['steps']} observations ({course['stop_reason']}).")
    print(f"Physical replay matched {votes['matched']}/{votes['archived_votes']} archived "
          f"votes with {votes['returned_turns']} returned turns. Forward was withheld.")


if __name__ == "__main__":
    main()
