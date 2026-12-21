"""Five measured movements guide supervised wheel learning. No hardware I/O.

Only the separate memory study reads this window. The full-network weights
start at the last reviewed full lesson, then evolve on a private branch.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import preflight
from balance import TOLERANCE, _now, _pose, _read, _require, _steps, _verified, effort
from cadence_xrp import XRPBrain
from cadence_xrp.wheel_effort import readout, teach_effort
from full_learning import (FullWheelStudy, _check_profile, _checks, _forward,
                           _history, _source)
from pilot import Pilot, DATA
from wheel_learning import PORTS, _digest, score

WINDOW = 5
QUORUM = 3


def summary(memory):
    """Three leads outside tolerance at the same effort, or hold.

    Keep the five most recent physical outcomes, even when effort changes.
    An unmatched setting occupies a place but cannot vote. Round the mean
    of the eligible encoder pairs to the nearest count, halves upward.
    """
    _require(len(memory) == WINDOW, "Need exactly five measured movements.")
    for item in memory:
        score(item["delta_encoder_counts"])
        effort(item["trim"])
    trim = memory[-1]["trim"]
    pairs = [m["delta_encoder_counts"] for m in memory if m["trim"] == trim]
    n = len(pairs)
    left = sum(l-r > TOLERANCE for l, r in pairs)
    right = sum(r-l > TOLERANCE for l, r in pairs)
    requested = trim + int(right >= QUORUM) - int(left >= QUORUM)
    limited = not -2 <= requested <= 2
    return dict(left_ahead=left, right_ahead=right, comparable=n,
                cue_counts=[(2*sum(axis)+n)//(2*n) for axis in zip(*pairs)],
                target=trim if limited else requested, limited=limited)


def memory_cue(memory, row):
    return dict(row, previous="forward", delta_encoder_counts=summary(memory)["cue_counts"])


def window(steps):
    result = [{k: s[k] for k in ("session", "delta_encoder_counts", "trim")}
              for s in steps[-WINDOW:]]
    _require(len(result) == WINDOW and all(r["session"] for r in result)
             and len({r["session"] for r in result}) == WINDOW, "Invalid window sessions.")
    return result


def _root(p):
    return p.folder/"memory-learning"


def _runs(p):
    folders = sorted(_root(p).glob("run-*"))
    _require(all(path.name == f"run-{i:06d}" for i, path in enumerate(folders, 1)),
             "Missing memory update.")
    return [_read(path/"update.json") for path in folders]


def _approval(p, step, approval):
    _verified(p, step)
    _pose(p, approval["preview"])
    _require(approval["mode"] == "stand" and approval["requested"] == "forward"
             and approval["phase"] == "typed approval, pending USER"
             and approval["time"] < step["time"] <= step["returned_at"]
             and step["session"] and step["effort_pct"] == effort(step["trim"])
             and step["duration_ms"] == 100 and step["coast_ms"] == 160
             and all(approval[k] == step[k] for k in
                     ("wheel_ports","trim","effort_pct","duration_ms","coast_ms","session")),
             "Wrong settings or unmatched operator approval.")


def _observed(p, n, step, approval):
    path = p.folder/f"trial-{n:03d}.json"
    _require(path.is_file(), f"Verify movement and power off for trial {n:03d} first.")
    trial = _read(path)
    event = trial["viewer_event"]
    off = trial["post_trial_usb"]
    _require(trial["trial"] == n and trial["checkpoint"] == preflight.identity(p)
             and trial["wheel_ports"] == PORTS and trial["completed_attempt"] == step
             and trial["approval"] == approval and trial["requested_duration_ms"] == 100
             and trial["post_zero_wait_ms"] == 160
             and trial["requested_effort"] == [v/100 for v in step["effort_pct"]]
             and trial["operator_observation"] == "Both wheels turned forward and stopped, power off"
             and event["phase"] == "finished" and event["session"] == step["session"]
             and event["issued_at"] == step["time"] and event["counts"] == step["delta_encoder_counts"]
             and len(off) == 3 and off[0]["frame"] < off[1]["frame"] < off[2]["frame"]
             and all(s["powered"] is False and s["button"] is False and s["connected"] is True
                     and s["stand"] is True and 0 <= s["age_ms"] < 500 and s["time"] > step["returned_at"]
                     for s in off), "Review operator report and power-off readings.")
    return trial


def _prefix(path, n):
    return sha256(b"".join(path.read_bytes().splitlines(keepends=True)[:n])).hexdigest()


def _review(p, steps, *, allow_latest=False):
    """Require the reviewed prefix and one approval per later command, in order."""
    _check_profile(p)
    d = p.folder
    review = _read(d/"memory-review.json")
    plan = _read(d/"fixed-28-plan.json")
    journal = d/"approvals.jsonl"
    approvals = [json.loads(line) for line in journal.read_text().splitlines()]
    start, na = review["steps"], review["approvals"]
    _require(start == plan["steps_before"] + 3 and na == plan["approvals_before"] + 3
             and plan["trials"] == list(range(start-3, start)) and plan["learning"] is False
             and plan["effort_pct"] == [28,28] and plan["powered_ms"] == 100
             and plan["coast_ms"] == 160 and plan["tolerance_counts"] == TOLERANCE
             and review["plan_sha256"] == _digest(d/"fixed-28-plan.json")
             and review["steps_sha256"] == _prefix(d.parent/"steps.jsonl", start)
             and review["approvals_sha256"] == _prefix(journal, na)
             and len(steps) >= start and len(approvals)-na == len(steps)-start,
             "Unreviewed or missing command or approval.")
    for file, digest in plan["model_files"].items():
        _require(_digest(d.parent/file) == digest, "Original model changed.")
    for file in ("cadence_xrp/xrp_step.py", "cadence_xrp/attended.py"):
        _require(_digest(Path(__file__).parent/file) == plan["source_files"][file],
                 "Motor driver or interlocks changed.")
    history = _history(p)
    parent = _source(p, history)
    _require(history[-1]["id"] == review["full_run"]
             and _digest(parent) == history[-1]["sha256"] == review["parent_sha256"]
             and [r["step"] for r in history[-2:]] == steps[start-WINDOW:start-3],
             "Original lessons no longer match the reviewed prefix.")
    for i in range(start-WINDOW, len(steps)):
        step, ap = steps[i], approvals[na+i-start]
        _approval(p, step, ap)
        _require(sum(s.get("session") == step["session"] for s in steps) == 1
                 and sum(a.get("session") == step["session"] for a in approvals) == 1
                 and steps[i-1]["returned_at"] < ap["time"], "Duplicate or unordered outcome.")
        if i < start:
            _require(_digest(d/f"trial-{i:03d}.json") == review["trials"][str(i)],
                     "Changed reviewed trial.")
        if i < start or i < len(steps)-1 or not allow_latest:
            trial = _observed(p, i, step, ap)
            if i in plan["trials"]:
                _require(trial["plan_sha256"] == review["plan_sha256"]
                         and trial["unchanged_full_checkpoint_sha256"] == review["parent_sha256"]
                         and trial["learning"] is False and step["trim"] == 0
                         and step["fixed_baseline"] is True and ap["fixed_baseline"] is True,
                         "Invalid fixed baseline.")
        if i >= start:
            _require(step["memory_mode"] is True and ap["memory_mode"] is True
                     and ap["full_run"] == step["full_run"]
                     and ap["full_preview"] == step["full_preview"]
                     and all(_forward(a) and a["trim"] == step["trim"]
                             for a in (step["full_preview"], step["full_decision"])),
                     "Unrelated or mismatched command after the review.")
    return start, parent


def _lesson(p, parent, steps, number, destination):
    step, memory = steps[-1], window(steps)
    evidence = summary(memory)
    cue = memory_cue(memory, step["after"])
    model = XRPBrain.load(parent)
    prior = model.brain.brain.weights.copy()
    lesson = teach_effort(model, cue, evidence["target"])
    learned = _now()
    after = lesson["after"]
    _require(_forward(after), "Pose no longer qualified.")
    proposal = None
    if not evidence["limited"] and after["trim"] == evidence["target"]:
        proposal = effort(after["trim"])
    model.save(destination)
    saved = XRPBrain.load(destination)
    result = readout(saved, cue)
    _require(_forward(result) and result["margins"] == after["margins"], "Reload failed.")
    checks = _checks(p, saved)
    delta = saved.brain.brain.weights - prior
    _require(delta.shape == (8176,) and np.isfinite(delta).all(), "Invalid weights.")
    return dict(**lesson, id=f"run-{number:06d}", time=_now(), learned_at=learned,
                origin="recorded" if number == 1 else "live", step=step,
                effort=effort(step["trim"]), next=proposal, memory=memory, evidence=evidence,
                baseline=preflight.identity(p), parent_sha256=_digest(parent),
                sha256=_digest(destination), checks=checks,
                changed=int(np.count_nonzero(delta)), increased=int(np.count_nonzero(delta>0)),
                decreased=int(np.count_nonzero(delta<0)), max_abs=float(np.max(np.abs(delta))))


def _commit(p, parent, steps, number):
    root = _root(p)
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        record = _lesson(p, parent, steps, number, stage/"candidate.npz")
        _require(_steps(p) == steps, "Journal changed during lesson.")
        (stage/"update.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        stage.rename(root/record["id"])
    return record


def seed(p):
    """One lesson from the reviewed window. Never rewrite an existing run."""
    steps = _steps(p)
    start, parent = _review(p, steps)
    _require(len(steps) == start and not _runs(p), "Memory already started or log changed.")
    return _commit(p, parent, steps, 1)


def replay(p, *, require_observation=False):
    """Reconstruct the private branch in temporary storage, including every weight."""
    steps = _steps(p)
    start, parent = _review(p, steps, allow_latest=not require_observation)
    records = _runs(p)
    _require(len(records) == 1+len(steps)-start, "Unreviewed movement or missing memory run.")
    for i, record in enumerate(records):
        seq = steps[:start+i]
        if i:
            before = records[i-1]
            _require(seq[-1]["full_run"] == before["id"] and seq[-1]["effort_pct"] == before["next"],
                     "Proposal not used.")
        candidate = _root(p)/f"run-{i+1:06d}"/"candidate.npz"
        _require(_digest(candidate) == record["sha256"], "Changed memory model.")
        with TemporaryDirectory() as tmp:
            rebuilt = Path(tmp)/"candidate.npz"
            other = _lesson(p, parent, seq, i+1, rebuilt)
            for key, value in other.items():
                if key in ("learned_at","learn_ms","time","sha256"):
                    continue
                if key in ("before","after"):
                    value = dict(value, settle_ms=record[key]["settle_ms"])
                _require(record[key] == value, "Inconsistent replay of "+key)
            with np.load(candidate) as a, np.load(rebuilt) as b:
                _require(set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files),
                         "Different model arrays on replay.")
        parent = candidate
    return records


class MemoryStudy(FullWheelStudy):
    """Use the same two full-model votes and one-shot approvals as FullWheelStudy."""
    memory_mode = True

    def __init__(self, pilot):
        self.pilot, self.log = pilot, _steps(pilot)
        self.history = replay(pilot, require_observation=True)
        self.base = preflight.identity(pilot)
        last = self.history[-1]
        self.step, self.run, self.memory = last["step"], last["id"], last["memory"]
        self.effort = last["next"]
        self.trim = summary(self.memory)["target"]
        _require(self.log == _steps(pilot) and self.step == self.log[-1]
                 and self.effort == effort(self.trim), "No approved memory proposal. Review required.")
        self.path = _root(pilot)/self.run/"candidate.npz"
        self.model = XRPBrain.load(self.path)
        result = self._decision(self.step["after"])
        _require(result["margins"] == last["after"]["margins"], "Different settled prediction.")
        self.session = self.armed = None
        self.consumed = False

    def _decision(self, row):
        _pose(self.pilot, row)
        answer = readout(self.model, memory_cue(self.memory, row))
        _require(_forward(answer) and answer["trim"] == self.trim and self.effort == effort(self.trim),
                 "Memory proposal changed. No command.")
        return answer

    def finish(self, entry):
        _require(self.session and self.armed and not self.consumed, "No outstanding action.")
        self.consumed = True
        steps = _steps(self.pilot)
        _require(entry.get("session") == self.session and entry.get("full_run") == self.run
                 and entry.get("row") == self.row and entry.get("full_decision") == self.armed
                 and entry.get("full_preview") == self.preview
                 and entry.get("trim") == self.trim and entry.get("effort_pct") == self.effort
                 and self.started <= entry["time"] <= entry["returned_at"] <= _now()
                 and steps == self.log+[entry] and _runs(self.pilot) == self.history
                 and preflight.identity(self.pilot) == self.base
                 and _digest(self.path) == self.history[-1]["sha256"], "Mismatched live outcome.")
        _review(self.pilot, steps, allow_latest=True)
        return _commit(self.pilot, self.path, steps, len(self.history)+1)


if __name__ == "__main__":
    import argparse
    import fcntl
    parser = argparse.ArgumentParser(description="Offline XRP five-movement study")
    parser.add_argument("--seed", action="store_true", help="Create the recorded starting lesson once.")
    args = parser.parse_args()
    with (DATA/"motion.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = Pilot(DATA/"stand")
        if args.seed:
            seed(pilot)
        for item in replay(pilot):
            print(item["id"], item["origin"], item["evidence"], "next", item["next"], item["checks"])
