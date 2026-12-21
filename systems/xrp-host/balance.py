"""Cadence wheel trim on the raised rig. No USB, driver or automatic dispatch.

Each measured transition is one supervised correction. Input = both signed
count changes and the trim actually applied. Output = next absolute trim.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from cadence import Brain, PopulationCode

import preflight
from brain_trace import graph, trace_encoded
from pilot import Pilot, DATA, create_brain, valid
from pose_guard import bounds_for
from wheel_learning import PORTS, score, _digest

CUE = PopulationCode([(0,120), (0,120), (-2,2)], per=10)
LEVELS = (-2, -1, 0, 1, 2)
LABELS = tuple(map(str, LEVELS))
TOLERANCE = 2


def effort(trim):
    """Integer percentage points. Never increase either side above the tested drive."""
    if type(trim) is not int or trim not in LEVELS:
        raise ValueError("Invalid trim.")
    return [28 + min(trim, 0), 28 - max(trim, 0)]


def target(counts, trim):
    """Teacher for the next short pulse. Stay within one percentage point."""
    score(counts)  # same positive integer quality limits as the first reward test
    effort(trim)
    left, right = counts
    if abs(left-right) <= TOLERANCE:
        return trim
    return max(-2, min(2, trim + (1 if right > left else -1)))


def _require(condition, reason):
    if not condition:
        raise ValueError("Balance check failed. " + reason)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(file):
    return json.loads(file.read_text())


def _steps(pilot):
    return [json.loads(line) for line in (pilot.folder.parent/"steps.jsonl").read_text().splitlines()]


def _pose(pilot, row):
    _require(valid(row) and row["powered"] is True and row["button"] is False
             and 35 <= row["cm"] <= 55, "Invalid powered frame.")
    bounds_for(pilot.examples, row, "forward")


def _verified(pilot, step):
    _require(step["stand"] is True and step["approved"] == "forward" and
             step["outcome"] == "Command finished" and "error" not in step and
             step["wheel_ports"] == PORTS and step["servo_port"] == step["degrees"] == 0 and
             step["decision"]["qualified"] is True and step["decision"]["choice"] == "forward",
             "Not a confirmed raised Forward step.")
    for key in ("row","before","after"):
        _pose(pilot, step[key])
    score(step["delta_encoder_counts"])


def _predict(model, point):
    start = perf_counter()
    choice = LABELS[int(model.predict(CUE(point))[0])]
    ms = (perf_counter()-start)*1000
    result = model.last_settlement
    _require(result["qualified"] and 0 <= result["max_residual"] <= result["tolerance"],
             "Cadence did not settle.")
    return dict(choice=choice, qualified=True, residual=result["max_residual"],
                steps=result["steps"], budget=result["budget"],
                tolerance=result["tolerance"], settle_ms=ms)


def _runs(stand):
    return sorted((stand/"balance").glob("run-*"))


def _history(stand):
    return [_read(d/"update.json") for d in _runs(stand)]


def _load(stand, history):
    if not history:
        return create_brain()
    folder = stand/"balance"/history[-1]["id"]
    path = folder/"candidate.npz"
    _require(_digest(path) == history[-1]["sha256"], "Checkpoint changed.")
    return Brain.load(path, backend="cpu")


def _train(model, history, point):
    """Rehearse recent examples, giving the latest result at least half the weight."""
    points = [r["point"] for r in history[-7:]] + [point]
    points += [point] * len(points)
    X = CUE(points)
    y = np.array([LEVELS.index(target(p[:2], p[2])) for p in points])
    before = _predict(model, point)
    for iteration in range(1, 65):
        report = model.lesson(X, y)
        _require(report["accepted"] and report["qualified"], "Lesson refused.")
        after = _predict(model, point)
        if iteration >= 2 and int(after["choice"]) == LEVELS[y[-1]]:
            break
    return before, after, iteration


def _proposal(counts, trim, choice):
    if choice != target(counts, trim):
        return None
    if choice == trim and abs(counts[0]-counts[1]) > TOLERANCE:
        return None  # At a limit, with a gap still outside tolerance. Review first.
    return effort(choice)


def _commit(pilot, step, trim, origin, history):
    _verified(pilot, step)
    stand = pilot.folder
    _require(all(r["step"]["time"] != step["time"] for r in history), "Repeated pulse.")
    counts = step["delta_encoder_counts"]
    point = [*counts, trim]
    model = _load(stand, history)
    start = perf_counter()
    before, after, epochs = _train(model, history, point)
    elapsed = (perf_counter()-start)*1000
    name = f"run-{len(history)+1:06d}"
    dst = stand/"balance"/name
    dst.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        path = Path(tmp)/"candidate.npz"
        model.save(path)
        saved = Brain.load(path, backend="cpu")
        _require(_predict(saved, point)["choice"] == after["choice"], "Reload mismatch.")
        record = dict(id=name, time=_now(), origin=origin, step=step, point=point,
                      effort=effort(trim), target=target(counts, trim), before=before,
                      after=after, next=_proposal(counts,trim,int(after["choice"])),
                      epochs=epochs, learn_ms=elapsed, sha256=_digest(path),
                      parent=history[-1]["sha256"] if history else None,
                      baseline=preflight.identity(pilot))
        (Path(tmp)/"update.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
        Path(tmp).rename(dst)  # Publish the model and report together. Never overwrite a run.
    return record


def seed(pilot):
    """Use only the two matched 28/28 trials with operator-confirmed forward motion."""
    _require(pilot.folder.name == "stand" and all(preflight.verified(pilot,strict=True).values()),
             "Verify the raised policy first.")
    log = _steps(pilot)
    history = _history(pilot.folder)
    for i in range(2):
        trial = _read(pilot.folder/f"trial-{i+2:03d}.json")
        step = trial["completed_attempt"]
        _require(trial["trial"] == i+2 and trial["checkpoint"] == preflight.identity(pilot)
                 and trial["requested_duration_ms"] == 100 and trial["post_zero_wait_ms"] == 160
                 and trial["requested_effort"] == [.28,.28] and log.count(step) == 1
                 and trial["operator_observation"].startswith("Both wheels turned forward and stopped"),
                 "Missing verified source trial.")
        if len(history) > i:
            _require(history[i]["step"] == step and history[i]["origin"] == "recorded",
                     "Different seed data.")
        else:
            history.append(_commit(pilot,step,0,"recorded",history))
    return history


class BalanceStudy:
    """One approved adjustment, then one measured lesson, under the motion lock."""
    full_readout = False

    def __init__(self, pilot):
        _require(pilot.folder.name == "stand" and preflight.profile(pilot)
                 and all(preflight.verified(pilot, strict=True).values()),
                 "Need both verified raised poses.")
        self.pilot = pilot
        self.history = _history(pilot.folder)
        _require(len(self.history) >= 2, "Seed the trim model offline first.")
        self.base = preflight.identity(pilot)
        self.log = _steps(pilot)
        _require(self.history[-1]["step"] == self.log[-1], "Review the intervening action.")
        for i,r in enumerate(self.history):
            _require(r["id"] == f"run-{i+1:06d}" and r["baseline"] == self.base
                     and r["parent"] == (self.history[i-1]["sha256"] if i else None)
                     and r["step"] in self.log and r["point"][:2] == r["step"]["delta_encoder_counts"]
                     and r["point"][2] == r["step"].get("trim",0)
                     and r["effort"] == effort(r["point"][2]), "Inconsistent learning history.")
            _verified(pilot, r["step"])
        last = self.history[-1]
        model = _load(pilot.folder,self.history)
        self.trim = int(_predict(model, last["point"])["choice"])
        self.effort = _proposal(last["point"][:2], last["point"][2], self.trim)
        _require(self.effort is not None and self.effort == last["next"],
                 "Unconfirmed proposal or trim limit reached. Review the result.")
        self.run = last["id"]
        self.session = None
        self.consumed = False

    def begin(self, session, preview, requested, ports):
        _require(requested == "forward" and ports == PORTS and self.session is None and session
                 and all(row.get("session") != session for row in self.log)
                 and self.effort == effort(self.trim), "Unexpected or repeated action.")
        _pose(self.pilot,preview)
        self.session = session
        self.started = _now()

    def finish(self, entry):
        _require(self.session and not self.consumed, "No outstanding action.")
        self.consumed = True
        _require(entry.get("session") == self.session and entry.get("balance_run") == self.run
                 and entry.get("trim") == self.trim and entry.get("effort_pct") == self.effort
                 and entry.get("duration_ms") == 100 and entry.get("coast_ms") == 160
                 and self.started <= entry["time"] <= entry["returned_at"] <= _now()
                 and _steps(self.pilot) == self.log+[entry] and preflight.identity(self.pilot) == self.base
                 and _history(self.pilot.folder) == self.history, "Missing or mismatched action.")
        return _commit(self.pilot, entry, self.trim, "live", self.history)


def latest_packet(stand):
    """Serialize real directed effective weight changes after a complete update."""
    history = _history(stand)
    if not history:
        return dict(source="balance", message="Waiting for the first wheel lesson.")
    last = history[-1]
    old, new = _load(stand,history[:-1]), _load(stand,history)
    for attr in ("pre","post"):
        _require(np.array_equal(getattr(old.connectome,attr),getattr(new.connectome,attr)),
                 "Edge topology changed.")
    delta = new.brain.weights - old.brain.weights
    point = last["point"]
    decision = last["after"]
    frame = dict(frame=last["id"],**decision,
                 **trace_encoded(new, CUE(point), decision, LABELS))
    result = dict(id=last["id"], origin=last["origin"], time=last["time"], counts=point[:2],
                  effort=last["effort"], next=last["next"], trim=point[2],
                  choice=int(decision["choice"]), gap=abs(point[0]-point[1]),
                  tolerance=TOLERANCE, changed=int(np.count_nonzero(delta)), delta=delta.tolist(),
                  learn_ms=last["learn_ms"],
                  history=[dict(counts=h["point"][:2],effort=h["effort"]) for h in history])
    return dict(source="balance", graph=graph(new), frames=[frame], balance=result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Offline trim model. No robot connection.")
    parser.add_argument("--seed", action="store_true")
    args = parser.parse_args()
    if args.seed:
        seed(Pilot(DATA/"stand"))
    data = latest_packet(DATA/"stand")
    print({k:v for k,v in data.get("balance", data).items() if k!="delta"})
