"""Offline audit of a Bluetooth preview and one supervised steering survey.

The archive has votes for the preview and the two requested turns. Preflight
retained only sensors, so its left/right checks are fresh evaluations. A
matching replay cannot authenticate a log, a device or the checkpoint bytes.
No hardware access or local XRP configuration is needed.
"""
import csv
from itertools import groupby
import json
import math
from pathlib import Path

from survey_map import SurveyMap


RAW = Path(__file__).resolve().parent / "raw"
GOALS = (-10, 10, 0)
ACTIONS = ("left", "right", "forward")
SLOTS = ([0, 1, 0], [1, 0, 0], [1, 1, 0])
PULSE = dict(effort_limit_pct=28, limit_ms=100, coast_ms=160, max_pulses=3)
FLOOR = dict(left=[.47581, .63577], right=[.52196, .68192], cm=[40, 100])
FORWARD_CM = [40, 49.039]
ALIGNMENT_DEG = 2
DRIVE_MAX_MS = 120


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _rows(name):
    with (RAW / name).open(encoding="utf-8", newline="") as stream:
        # CSV numbers and booleans use JSON syntax. Keep the two text fields.
        return [{k: v if k in ("transport", "choice") else json.loads(v)
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def _observe(row):
    _check(row["powered"] is True and math.isfinite(row["yaw_deg"])
           and all(lo <= row[key] <= hi for key, (lo, hi) in FLOOR.items()),
           "Invalid power, relative yaw or calibrated floor observation")
    if "counts" in row:
        _check(row["button"] is False and type(row["elapsed_ms"]) is int
               and len(row["counts"]) == 2 and all(type(n) is int for n in row["counts"]),
               "Invalid survey sensor packet")


def _vote(model, row, phase, error, logged=None):
    actual = model.decide({k: row[k] for k in FLOOR}, error)
    for vote in (actual,) if logged is None else (actual, logged):
        _check(vote["qualified"] is True and vote["choice"] == ACTIONS[phase]
               and vote["slots"] == SLOTS[phase] and all(type(b) is int for b in vote["slots"])
               and 0 <= vote["residual"] <= vote["tolerance"] == .0003
               and type(vote["steps"]) is int and vote["steps"] > 0,
               f"Expected qualified {ACTIONS[phase]} vote with matching slots")
    if logged is not None:
        # Wall-clock latency is machine-dependent. Allow small solver differences
        # across CPUs as long as both settlements meet the same tolerance.
        _check(actual["steps"] == logged["steps"] and 0 < logged["settle_ms"] < math.inf,
               "Inconsistent settlement record")


def _preview(model):
    votes = _rows("ble-preview.csv")
    frames = []
    for elapsed, group in groupby(votes, key=lambda v: v["elapsed_ms"]):
        frame = list(group)
        _check(len(frame) == 3 and (elapsed > frames[-1] if frames else elapsed == 0),
               "Expected three hypothetical cues per preview observation")
        for i, row in enumerate(frame):
            _observe(row)
            _check(row["transport"] == "ble" and row["level"] is True
                   and row["dispatched"] is False and row["hypothetical_goal_deg"] == GOALS[i]
                   and all(row[k] == frame[0][k] for k in ("left", "right", "cm", "yaw_deg")),
                   "Inconsistent or dispatched preview")
            row["slots"] = [row[k + "_slot"] for k in ("left", "right", "arm")]
            _vote(model, row, i, GOALS[i], row)
        frames.append(elapsed)
    _check(len(frames) == 5, "Expected five preview observations")
    return dict(frames=len(frames), votes=len(votes), matched=len(votes), dispatched=0,
                goals_deg=list(GOALS), choices=list(ACTIONS))


def _preflight(model, initial):
    rows = _rows("preflight.csv")
    _check(len(rows) == 20 and rows[0]["elapsed_ms"] == rows[0]["yaw_deg"] == 0,
           "Expected 20 preflight readings with a relative origin")
    previous = -1
    for row in rows:
        row["counts"] = [row.pop("left_counts"), row.pop("right_counts")]
        _observe(row)
        _check(previous < row["elapsed_ms"] and row["counts"] == [0, 0]
               and abs(row["yaw_deg"]) <= .6 and abs(row["cm"] - rows[0]["cm"]) <= 3,
               "Preflight was not stationary")
        previous = row["elapsed_ms"]
        for phase in (0, 1):
            _vote(model, row, phase, GOALS[phase])
    _check(previous < initial["elapsed_ms"] and initial["counts"] == [0, 0]
           and abs(initial["yaw_deg"] - rows[-1]["yaw_deg"]) <= 1
           and abs(initial["cm"] - rows[-1]["cm"]) <= 3, "Setup changed after preflight")
    ranges = [row["cm"] for row in rows]
    return dict(frames=len(rows), recomputed_checks=2 * len(rows), logged_votes=0,
                elapsed_ms=previous, range_cm=[min(ranges), max(ranges)])


def _turn(model, move, phase, origin, reading, survey):
    before, after = move["before"], move["after"]
    for row in (reading, before, after):
        _observe(row)
    # IMU yaw is counterclockwise. Bearing and goals are clockwise.
    bearing = origin - reading["yaw_deg"]
    error = GOALS[phase] - bearing
    _check(move["reading"] == reading and move["phase"] == phase
           and move["goal_deg"] == GOALS[phase]
           and math.isclose(move["error_deg"], error, abs_tol=1e-9)
           and (error <= -5 if phase == 0 else error >= 5), "Incorrect turn heading or cue")
    _vote(model, reading, phase, move["error_deg"], move["decision"])
    _check(before["counts"] == reading["counts"]
           and 0 <= before["elapsed_ms"] - reading["elapsed_ms"] < 600
           and abs(before["yaw_deg"] - reading["yaw_deg"]) <= .6
           and abs(before["cm"] - reading["cm"]) <= 3
           and all(abs(before[k] - reading[k]) <= .05 for k in ("left", "right")),
           "Scene changed before turn")
    duration = move["drive_ms"]
    _check(move["reason"] == "pulse" and move["outcome"] == "Returned"
           and type(duration) is int and 0 < duration <= DRIVE_MAX_MS
           and after["elapsed_ms"] - before["elapsed_ms"] >= duration + PULSE["coast_ms"],
           "Inconsistent pulse outcome or timing")
    counts = [end - start for start, end in zip(before["counts"], after["counts"])]
    yaw = after["yaw_deg"] - before["yaw_deg"]
    active, passive = counts[1 - phase], counts[phase]
    _check(move["counts"] == counts and all(type(n) is int for n in move["counts"])
           and 3 <= active < 60 and abs(passive) <= 5 and active > abs(passive),
           "Signed encoder response does not match the commanded wheel")
    _check(math.isclose(move["yaw_delta"], yaw, abs_tol=1e-9)
           and .25 <= (yaw if phase == 0 else -yaw) <= 8, "Incorrect signed yaw response")
    survey.observe(before["yaw_deg"], before["cm"])
    survey.observe(after["yaw_deg"], after["cm"], counts)
    return dict(**move["decision"], goal_deg=move["goal_deg"], error_deg=move["error_deg"],
                counts=counts, yaw_delta=move["yaw_delta"], drive_ms=duration,
                outcome=move["outcome"], reason=move["reason"], matched=True)


def _forward(data, final, origin):
    # The host tested this envelope before requesting a third steering vote.
    alignment = abs(final["yaw_deg"] - origin)
    in_range = FORWARD_CM[0] <= final["cm"] <= FORWARD_CM[1]
    aligned = alignment <= ALIGNMENT_DEG
    _check(data["hold"] == "Forward withheld. Range or alignment outside calibration."
           and not (in_range and aligned), "Forward hold inconsistent with application guard")
    return dict(withheld=True, cm=final["cm"], range_cm=FORWARD_CM, in_range=in_range,
                alignment_deg=alignment, max_alignment_deg=ALIGNMENT_DEG, aligned=aligned,
                reason=data["hold"], requested_vote=False, dispatched=False)


def replay(model):
    """Recheck the archived votes, measured response and host veto. Return report and map."""
    data = json.loads((RAW / "turns.json").read_text(encoding="utf-8"))
    _check(data["transport"] == "ble" and data["profile"] == "floor"
           and data["wheel_ports"] == {"left": 3, "right": 2}
           and data["approved"] == "steering survey" and data["training"] is False
           and data["stand"] is False and data["outcome"] == "Survey finished"
           and all(data[k] == v for k, v in PULSE.items()) and len(data["moves"]) == 2,
           "Unexpected survey metadata, limits or number of pulses")
    preview = _preview(model)
    row = data["moves"][0]["reading"]
    preflight = _preflight(model, row)
    origin = row["yaw_deg"]
    survey = SurveyMap()
    survey.observe(origin, row["cm"])
    moves = []
    for phase, move in enumerate(data["moves"]):
        moves.append(_turn(model, move, phase, origin, row, survey))
        row = move["after"]  # This becomes the next reading without an extra sample.
    forward = _forward(data, row, origin)
    packet = dict(survey.packet(), source="Bluetooth XRP · measured echoes, estimated path")
    observations = dict(preflight=preflight["frames"], preview=preview["frames"],
                        survey=len(packet["points"]))
    observations["total"] = sum(observations.values())
    report = dict(
        checkpoint_sha256=data["checkpoint_sha256"], transport=data["transport"],
        context=data["context"], units=data["reference"], observations=observations,
        limits=dict(**PULSE, drive_max_ms=DRIVE_MAX_MS, floor=FLOOR),
        preflight=preflight, preview=preview, moves=moves, forward=forward,
        summary=dict(archived_votes=preview["votes"] + len(moves),
                     matched=preview["matched"] + len(moves), returned_turns=len(moves),
                     final_bearing_deg=packet["bearing"], forward_dispatched=False),
    )
    return report, packet


if __name__ == "__main__":
    from steering import Steering

    print(json.dumps(replay(Steering.fit())[0], indent=2, allow_nan=False))
