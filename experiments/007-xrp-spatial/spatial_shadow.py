"""Offline comparisons at the recorded decision times in experiment 006.

The two copies observe the same recorded motion regardless of their proposals.
There is no physical interface and no prediction of alternate movement outcomes.
"""
from copy import deepcopy
from math import cos, dist, isclose, radians, sin

from cadence_xrp.spatial import SpatialBrain, ACTIONS, CM_PER_COUNT, weights


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _counts(rows, key):
    return {name: sum(row[key] == name for row in rows) for name in ACTIONS}


def _reference_step(x, y, heading, delta):
    """Independent constant-curvature integration using the response interval."""
    start, end = map(radians, heading)
    half = (end-start)/2
    center = sum(delta)*CM_PER_COUNT/2
    chord = center*sin(half)/half if half else center
    bearing = (start+end)/2
    return x + chord*sin(bearing), y + chord*cos(bearing)


def evaluate(policy: SpatialBrain, trace_dict):
    """Compare persistent and current-return-only sheets on the same BLE trace.

    Observe the initial reading, each poll and every immediate before/after
    packet once. Evaluate at decision polls before feeding either response.
    Both copies retain the measured odometry. No label is a model input.
    """
    polls, events = trace_dict["polls"], trace_dict["decisions"]
    _check(trace_dict["transport"] == "ble" and len(polls) == 106 and len(events) == 18,
           "Expected experiment 006 with 106 polls and 18 decisions")
    remembered, current = deepcopy(policy), deepcopy(policy)
    remembered.reset()
    current.reset()
    original = weights(policy.brain)
    copies = (remembered, current)
    _check(all(not len(p.hits()) and p.previous is None for p in copies),
           "Spatial state did not reset")

    def observe(row):
        # Whitelist just the readings. In particular, no proposal, reward,
        # decision number, range prediction or reference position enters either copy.
        sample = {k: row[k] for k in ("left", "right", "cm", "yaw", "counts")}
        a = remembered.observe(sample)
        b = current.observe(sample, forget=True)
        _check(a[:5] == b[:5] and remembered.pose == current.pose,
               "Paired observations differ outside the memory inputs")
        return a[5:] != b[5:]

    origin, previous = trace_dict["origin"], trace_dict["initial"]
    _check(isclose(origin, previous["yaw"], abs_tol=1e-9), "Unexpected heading origin")
    observe(previous)
    rows = []
    x = y = travel = 0.
    last_time = -1
    responses = 0
    for seq, poll in enumerate(polls, 1):
        _check(poll["seq"] == seq and poll["elapsed_ms"] > last_time
               and poll["counts"] == previous["counts"], "Unexpected poll order or motion")
        changed = observe(poll)
        previous, last_time = poll, poll["elapsed_ms"]
        if len(rows) == len(events) or events[len(rows)]["seq"] != seq:
            continue

        # Query both policies first, then inspect recorded choices and outcomes.
        first, second = remembered.decide(), current.decide()
        event = events[len(rows)]
        _check(event["elapsed_ms"] == last_time and event["choice"] in ACTIONS,
               "Decision does not match this poll")
        rows.append(dict(
            seq=seq, elapsed_ms=last_time, cm=poll["cm"], recorded=event["choice"],
            with_memory=first, current_only=second, memory_input_differs=changed,
            hit_cells=len(remembered.hits()), current_only_cells=len(current.hits()),
        ))
        before, after, delta = event["before"], event["after"], event["counts"]
        _check(before["counts"] == poll["counts"], "Unexplained motion before response")
        observe(before)
        previous = before
        if after is None:
            _check(delta == [0, 0] and event["reason"] in ("stop", "hold"),
                   "Motion missing its outcome")
            continue
        _check(event["reason"] == "pulse" and
               delta == [b-a for a, b in zip(before["counts"], after["counts"], strict=True)],
               "Inconsistent recorded pulse response")
        observe(after)
        previous = after
        responses += 1
        x, y = _reference_step(x, y, (origin-before["yaw"], origin-after["yaw"]), delta)
        travel += abs(sum(delta))*CM_PER_COUNT/2

    _check(len(rows) == len(events) and responses == 17, "Missing decisions or pulse responses")
    _check(all(weights(p.brain) == original for p in (*copies, policy)),
           "Shadow evaluation changed model weights")
    reference = [x, y, origin-previous["yaw"]]
    position_difference = dist(remembered.pose[:2], reference[:2])
    angle_difference = abs(remembered.heading-reference[2])
    _check(position_difference < 1e-8 and angle_difference < 1e-8
           and isclose(trace_dict["travel_cm"], travel, abs_tol=1e-8),
           "Pose estimate disagrees with the recorded odometry")
    low = min(polls, key=lambda row: row["cm"])
    return dict(
        source="Experiment 006 Bluetooth recording", offline=True,
        polls=len(polls), decisions=len(rows), responses=responses,
        observations=1+len(polls)+len(rows)+responses,
        minimum_poll=dict(seq=low["seq"], elapsed_ms=low["elapsed_ms"], cm=low["cm"]),
        recorded_actions=_counts(rows, "recorded"),
        with_memory_actions=_counts(rows, "with_memory"),
        current_only_actions=_counts(rows, "current_only"),
        memory_input_differences=sum(row["memory_input_differs"] for row in rows),
        choice_differences=sum(row["with_memory"] != row["current_only"] for row in rows),
        hit_cells=len(remembered.hits()), current_only_cells=len(current.hits()),
        outside=remembered.outside, end_pose=remembered.pose, reference_pose=reference,
        position_difference_cm=position_difference, heading_difference_deg=angle_difference,
        estimated_travel_cm=travel, comparisons=rows,
        units="Pose is x right and y forward in cm, then clockwise degrees from the initial heading.",
        interpretation="Current-only clears the sheet before every reading. Both policies follow "
                       "the recorded inputs. The reference uses the same encoders and IMU. "
                       "Agreement checks reconstruction only. Proposed actions were never sent.",
    )
