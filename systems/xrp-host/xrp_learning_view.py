"""Reproduce one completed full-network lesson for the camera. Read-only."""

from datetime import datetime, timedelta
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from balance import TOLERANCE, effort, target
from cadence_xrp.wheel_effort import decode_trim
from pilot import DATA
from wheel_learning import PORTS
from xrp_trace import checkpoint_frame
from xrp_view_data import _row


def _require(ok):
    if not ok:
        raise ValueError("Unverified full-network lesson.")


def _verify_readout(saved, graph, trace):
    # Independently decode the three active-minus-inactive motor margins
    # from the *actual* final state of the reset observation.
    start, size = next((i, n) for label, i, n in graph["groups"] if label == "motor")
    _require(size == 6)
    pairs = np.array(trace["states"][-1][start:start + size]).reshape(3, 2)
    margins = (pairs[:, 1] - pairs[:, 0]).tolist()
    _require(saved["choice"] == trace["choice"] == "forward"
             and saved["slots"] == trace["slots"] == [1, 1, 0]
             and all(type(i) is int for i in saved["slots"])
             and saved.get("qualified", True) is True and trace["qualified"] is True
             and saved.get("steps", trace["steps"]) == trace["steps"]
             and saved.get("tolerance", trace["tolerance"]) == trace["tolerance"]
             and saved["residual"] == trace["residual"]
             and saved["margins"] == margins and type(saved["trim"]) is int
             and saved["trim"] == decode_trim(margins))


def _memory_summary(stand, record, previous):
    # Only show a window that matches five consecutive hardware measurements.
    # Never infer history from the proposals, or expose the command journal.
    from memory_learning import summary, window

    step, memory = record["step"], record["memory"]
    log = [json.loads(line) for line in (stand.parent / "steps.jsonl").read_text().splitlines()]
    _require(len(memory) == 5 and log.count(step) == 1)
    stop = log.index(step) + 1
    _require(stop >= 5 and window(log[:stop]) == memory)
    for raw in log[stop-5:stop]:
        _require(raw["outcome"] == "Command finished" and "error" not in raw
                 and raw["stand"] is True and raw["approved"] == "forward"
                 and raw["wheel_ports"] == PORTS and raw["effort_pct"] == effort(raw["trim"])
                 and raw["duration_ms"] == 100 and raw["coast_ms"] == 160)
    if record["origin"] == "live":
        _require(step["memory_mode"] is True and previous["memory"][1:] == memory[:-1])
    else:
        _require(step["fixed_baseline"] is True and record["id"] == "run-000001")
    result = summary(memory)
    _require(record["evidence"] == result and record["target"] == result["target"]
             and (not result["limited"] or record["next"] is None))
    return {key: result[key] for key in ("left_ahead", "right_ahead", "comparable",
                                         "cue_counts", "target", "limited")}


def _verify_trial(record, previous, window=None):
    step = record["step"]
    counts = step["delta_encoder_counts"]
    trim = step.get("trim", 0)
    expected = window["target"] if window else target(counts, trim)
    applied = effort(trim)
    _require(record["origin"] in ("recorded", "live")
             and step["stand"] is True and step["wheel_ports"] == PORTS
             and step["approved"] == "forward" and step["outcome"] == "Command finished"
             and "error" not in step and step["decision"]["qualified"] is True
             and step["decision"]["choice"] == "forward"
             and step["after"]["powered"] is True and step["after"]["button"] is False
             and record["effort"] == applied and all(type(v) is int for v in record["effort"])
             and record.get("target", expected) == expected)
    if record["origin"] == "live":
        _require(previous and step["full_run"] == previous["id"]
                 and step["effort_pct"] == applied == previous["next"]
                 and step["duration_ms"] == 100 and step["coast_ms"] == 160)
    else:
        _require(trim == 0)
    gap = abs(counts[0] - counts[1])
    if record["next"] is not None:
        _require(record["after"]["trim"] == expected
                 and (window is not None or expected != trim or gap <= TOLERANCE)
                 and record["next"] == effort(expected)
                 and all(type(v) is int for v in record["next"]))
        if "checks" in record:
            for action in ("stop", "forward"):
                check = record["checks"][action]
                _require(check["passed"] == check["total"] > 0)
    _require(datetime.fromisoformat(record["time"]).utcoffset() == timedelta(0)
             and type(record["learn_ms"]) in (int, float)
             and 0 < record["learn_ms"] < math.inf)
    if window:
        from memory_learning import memory_cue
        cue = _row(memory_cue(record["memory"], step["after"]))
        _require(cue["delta_encoder_counts"] == window["cue_counts"])
        return cue
    return _row(dict(step["after"], delta_encoder_counts=counts, previous="forward"))


def _packet(stand, runs, memory_runs=()):
    use_memory = bool(memory_runs)
    full = runs
    if use_memory:
        _require(full and all(p.name == f"run-{i:06d}" for i, p in enumerate(full, 1)))
        runs = memory_runs
    _require(all(p.name == f"run-{i:06d}" for i, p in enumerate(runs, 1)))
    run = runs[-1]
    record = json.loads((run / "update.json").read_text())
    _require(record["id"] == run.name)
    previous = None
    parent = stand.parent / "full" / "offline" / "stand" / "brain.npz"
    if len(runs) > 1 or use_memory:
        prior = runs[-2] if len(runs) > 1 else full[-1]
        previous = json.loads((prior / "update.json").read_text())
        _require(previous["id"] == prior.name and previous["sha256"] == record["parent_sha256"])
        parent = prior / "candidate.npz"
    window = _memory_summary(stand, record, previous) if use_memory else None
    cue = _verify_trial(record, previous, window)
    old_graph, old_trace = checkpoint_frame(parent, record["parent_sha256"], cue)
    graph, trace = checkpoint_frame(run / "candidate.npz", record["sha256"], cue)
    _verify_readout(record["before"], old_graph, old_trace)
    _verify_readout(record["after"], graph, trace)
    old, new = np.asarray(old_graph["edges"]), np.asarray(graph["edges"])
    _require(old_graph["groups"] == graph["groups"] and np.array_equal(old[:, :2], new[:, :2]))
    delta = new[:, 2] - old[:, 2]
    changed = int(np.count_nonzero(delta))
    _require(np.isfinite(delta).all() and record.get("changed", changed) == changed)
    counts = record["step"]["delta_encoder_counts"]
    info = {key: record[key] for key in ("id", "origin", "time", "effort", "next", "learn_ms")}
    info.update(counts=counts, gap=abs(counts[0] - counts[1]), tolerance=TOLERANCE,
                changed=changed, delta=delta.tolist())
    if use_memory:
        info.update(study="memory", memory_summary=window,
                    memory=[{key: item[key] for key in ("trim", "delta_encoder_counts")}
                            for item in record["memory"]])
    label = "Recorded · Wheel lesson" if record["origin"] == "recorded" else "Live · Wheel lesson"
    frame = dict(trace, frame=run.name, row=cue, time=record["time"], label=label)
    return dict(source="xrp", mode="learning", profile="stand",
                graph=graph, frames=[frame], learning=info)


def learning_packet(stand=DATA / "stand"):
    """Only complete, matching snapshots can supply a trace. Never fall back to older data."""
    try:
        stand = Path(stand)
        runs = sorted((stand / "full-learning").glob("run-*"))
        memory_runs = sorted((stand / "memory-learning").glob("run-*"))
        if not runs:
            return dict(source="xrp", mode="learning", message="Waiting for the first full XRP lesson.")
        return _packet(stand, runs, memory_runs)
    except (KeyError, ValueError, OSError, RuntimeError, OverflowError, TypeError, IndexError,
            StopIteration, AttributeError, BadZipFile, EOFError):
        return dict(source="xrp", mode="learning",
                    message="Could not verify the latest full XRP wheel lesson.")
