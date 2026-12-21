"""Attended one-pulse wheel study for the full three-slot XRPBrain.

The only motor settings accepted here come from the settled full graph, with
an independent check against the one-step teacher. This module has no USB API.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from balance import (_now, _pose, _proposal, _read, _require, _steps, _verified,
                     effort, target)
from cadence_xrp import XRPBrain, OUTPUTS
from cadence_xrp.wheel_effort import readout, teach_effort
from pilot import DATA, Pilot
import preflight
from wheel_learning import PORTS, _digest


def _base(pilot):
    return pilot.folder.parent / "full" / "offline" / "stand" / "brain.npz"


def _root(pilot):
    return pilot.folder / "full-learning"


def _history(pilot):
    return [_read(d/"update.json") for d in sorted(_root(pilot).glob("run-*"))]


def _source(pilot, history):
    if not history:
        return _base(pilot)
    return _root(pilot) / f"run-{len(history):06d}" / "candidate.npz"


def _cue(step, row=None):
    return dict(step["after"] if row is None else row,
                previous="forward", delta_encoder_counts=step["delta_encoder_counts"])


def _forward(answer):
    return (answer["qualified"] is True and answer["choice"] == "forward"
            and answer["slots"] == [1,1,0] and 0 <= answer["residual"] <= answer["tolerance"])


def _checks(pilot, model):
    """Recheck each saved pose from rest. No optimization on these frames."""
    result = {}
    for action in ("stop", "forward"):
        report = _read(preflight.path(pilot, action))
        rows = report["readings"]
        passed = 0
        for row in rows:
            answer = readout(model, row)
            passed += int(answer["choice"] == action and tuple(answer["slots"]) == OUTPUTS[action])
        _require(len(rows) == passed and passed >= preflight.NEEDED, "Failed "+action+" retention.")
        result[action] = dict(passed=passed, total=len(rows))
    return result


def _check_profile(pilot):
    _require(pilot.folder.name == "stand" and preflight.profile(pilot)
             and all(preflight.verified(pilot, strict=True).values()),
             "Both raised poses must be verified.")
    _require(preflight.identity(pilot) == _read(pilot.folder/"first-trial.json")["raised_checkpoint"],
             "The original raised profile changed.")


def _commit(pilot, history, step, origin):
    _verified(pilot, step)
    _require(not any(r["step"]["time"] == step["time"] for r in history), "Duplicate pulse.")
    previous = _source(pilot, history)
    digest = _digest(previous)
    if history:
        _require(digest == history[-1]["sha256"], "Starting weights changed.")
    model = XRPBrain.load(previous)
    prior = model.brain.brain.weights.copy()
    cue = _cue(step)
    trim = step.get("trim", 0)
    direction = target(step["delta_encoder_counts"], trim)
    lesson = teach_effort(model, cue, direction)
    learned_at = _now()
    after = lesson["after"]
    _require(_forward(after), "Expected both wheel slots active and servo inactive.")
    proposed = _proposal(step["delta_encoder_counts"], trim, after["trim"])
    directory = _root(pilot)
    directory.mkdir(exist_ok=True)
    name = f"run-{len(history)+1:06d}"
    with TemporaryDirectory(dir=directory) as staging:
        checkpoint = Path(staging)/"candidate.npz"
        model.save(checkpoint)
        saved = XRPBrain.load(checkpoint)
        replay = readout(saved, cue)
        _require(replay["margins"] == after["margins"] and _forward(replay),
                 "Full readout changed on reload.")
        checks = _checks(pilot, saved)
        delta = saved.brain.brain.weights - prior
        _require(delta.shape == (8176,) and np.isfinite(delta).all(), "Invalid synaptic deltas.")
        changed = int(np.count_nonzero(delta))
        result = dict(**lesson, id=name, time=_now(), learned_at=learned_at,
                      origin=origin, step=step, effort=effort(trim), next=proposed,
                      baseline=preflight.identity(pilot), sha256=_digest(checkpoint),
                      parent_sha256=digest, checks=checks, changed=changed,
                      increased=int(np.count_nonzero(delta>0)), decreased=int(np.count_nonzero(delta<0)),
                      max_abs=float(np.max(np.abs(delta))))
        (Path(staging)/"update.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        Path(staging).rename(directory/name)
    return result


def seed(pilot):
    """Replay the two confirmed equal-effort observations once. No motion."""
    _check_profile(pilot)
    log, history = _steps(pilot), _history(pilot)
    for i in range(2):
        trial = _read(pilot.folder/f"trial-{i+2:03d}.json")
        step = trial["completed_attempt"]
        _require(trial["trial"] == i+2 and trial["checkpoint"] == preflight.identity(pilot)
                 and trial["requested_duration_ms"] == 100 and trial["post_zero_wait_ms"] == 160
                 and trial["requested_effort"] == [.28,.28] and log.count(step) == 1
                 and step.get("trim",0) == 0 and trial["wheel_ports"] == PORTS
                 and trial["operator_observation"].startswith("Both wheels turned forward and stopped"),
                 "Unverified equal-effort trial.")
        if len(history) > i:
            _require(history[i]["step"] == step and history[i]["origin"] == "recorded",
                     "Different seed data.")
        else:
            history.append(_commit(pilot,history,step,"recorded"))
    return history


class FullWheelStudy:
    """One full-model proposal and one verified transition while holding motion.lock."""
    full_readout = True

    def __init__(self, pilot):
        _check_profile(pilot)
        self.pilot = pilot
        self.log, self.history = _steps(pilot), _history(pilot)
        self.base = preflight.identity(pilot)
        _require(len(self.history) >= 2, "Prepare the two recorded lessons first.")
        digest = _digest(_base(pilot))
        for i,r in enumerate(self.history):
            step = r["step"]
            _verified(pilot, step)
            _require(r["id"] == f"run-{i+1:06d}" and r["baseline"] == self.base
                     and r["parent_sha256"] == digest and r["effort"] == effort(step.get("trim",0))
                     and r["origin"] == ("recorded" if i<2 else "live")
                     and self.log.count(step) == 1, "Broken study history.")
            digest = _digest(_root(pilot)/r["id"]/"candidate.npz")
            _require(digest == r["sha256"], "Changed full checkpoint.")
        last = self.history[-1]
        self.step = last["step"]
        _require(self.log[-1] == self.step, "Review intervening commands first.")
        self.run = last["id"]
        self.model = XRPBrain.load(_source(pilot, self.history))
        _checks(pilot, self.model)
        result = readout(self.model, _cue(self.step))
        self.trim = result["trim"]
        self.effort = _proposal(self.step["delta_encoder_counts"], self.step.get("trim",0), self.trim)
        _require(_forward(result) and self.effort is not None and self.effort == last["next"]
                 and result["margins"] == last["after"]["margins"],
                 "Full model disagrees with the bounded correction or reached its limit.")
        self.session = self.armed = None
        self.consumed = False

    def _decision(self, row):
        _pose(self.pilot, row)
        answer = readout(self.model, _cue(self.step,row))
        _require(_forward(answer) and answer["trim"] == self.trim and self.effort == effort(self.trim),
                 "Full model did not confirm the same Forward effort. No command.")
        return answer

    def begin(self, session, preview, requested, ports):
        _require(self.session is None and session and ports == PORTS and requested == "forward"
                 and all(s.get("session") != session for s in self.log),
                 "Unexpected approval or repeated session.")
        self.preview = self._decision(preview)
        self.session = session
        self.started = _now()

    def verify_armed(self, row):
        # No disk access, tracing or training inside the board's 400 ms window.
        _require(self.session and self.armed is None, "Unexpected arm event.")
        self.armed = self._decision(row)
        self.row = dict(row)
        return self.armed

    def finish(self, entry):
        _require(self.session and self.armed and not self.consumed, "No outstanding action.")
        self.consumed = True
        _require(entry.get("session") == self.session and entry.get("full_run") == self.run
                 and entry.get("row") == self.row and entry.get("full_decision") == self.armed
                 and entry.get("trim") == self.trim and entry.get("effort_pct") == self.effort
                 and entry.get("duration_ms") == 100 and entry.get("coast_ms") == 160
                 and self.started <= entry["time"] <= entry["returned_at"] <= _now()
                 and _steps(self.pilot) == self.log+[entry]
                 and preflight.identity(self.pilot) == self.base and _history(self.pilot) == self.history,
                 "Missing or mismatched outcome.")
        _check_profile(self.pilot)
        return _commit(self.pilot,self.history,entry,"live")


if __name__ == "__main__":
    import argparse
    import fcntl
    parser=argparse.ArgumentParser(description="Prepare the full XRP wheel study without a device.")
    parser.add_argument("--seed", action="store_true", required=True)
    parser.parse_args()
    with (DATA/"motion.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for run in seed(Pilot(DATA/"stand")):
            print(run["id"],run["effort"],run["step"]["delta_encoder_counts"],"→",run["next"],
                  "changed",run["changed"],"checks",run["checks"])
