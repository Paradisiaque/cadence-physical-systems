"""Reproduce an encoder update without USB. Write only to a temporary directory."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from cadence import Brain
from pilot import ACTIONS, DATA, ENCODER, Pilot, evaluate, features
from preflight import identity, path
from wheel_learning import _changes, _digest, score


def require(ok, detail):
    if not ok:
        raise ValueError(f"Replay mismatch in {detail}")


def replay(pilot, number=1):
    if number < 1:
        raise ValueError("Select a positive run number.")
    root = pilot.folder / "wheel-learning"
    run = root / f"run-{number:06d}"
    record = json.loads((run / "feedback.json").read_text())
    step = record["step"]
    candidate = run / "candidate.npz"
    previous = (root / f"run-{number-1:06d}" / "candidate.npz" if number > 1
                else pilot.checkpoint(len(pilot.examples)))
    require(identity(pilot) == record["baseline"], "driving policy")
    require(_digest(previous) == record["parent_sha256"], "starting checkpoint")
    require(_digest(candidate) == record["candidate_sha256"], "saved checkpoint")
    for file, expected in ((pilot.folder.parent / "steps.jsonl", step),
                           (pilot.folder / "approvals.jsonl", None)):
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        row, = [r for r in rows if r.get("session") == record["session"]]
        if expected is None:
            require(row["preview"] == record["preview"] and row["requested"] == step["approved"],
                    "approval")
        else:
            require(row == expected and row["outcome"] == "Command finished", "command log")
    stamp = datetime.fromisoformat
    require(stamp(record["sampled_at"]) <= stamp(step["time"]) <= stamp(step["returned_at"])
            <= stamp(record["learned_at"]), "trial chronology")
    require(evaluate(pilot.brain, step["row"])["choice"] == step["approved"], "controller choice")
    brain = Brain.load(previous, backend="cpu")
    cue = ENCODER(features(record["preview"]))
    require(float(brain.value(cue)[0]) == record["value_before"], "initial value")
    action = ACTIONS[int(brain.act(cue, greedy=False)[0])]
    require(action == record["sampled_action"] == step["approved"] == "forward"
            and brain.pending_feedback, "eligible action")
    reward = score(step["delta_encoder_counts"])
    require(reward == record["reward"], "encoder reward")
    report = brain.learn([reward], [True], ENCODER(features(step["after"])))
    require(report == record["learning"] and not brain.pending_feedback, "Cadence update")
    with TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "replayed.npz"
        brain.save(rebuilt)
        with np.load(rebuilt) as a, np.load(candidate) as b:
            require(set(a.files) == set(b.files), "checkpoint schema")
            for name in a.files:
                require(np.array_equal(a[name], b[name]), name)
        require(_changes(previous, rebuilt) == record["changes"], "parameter changes")
    require(float(brain.value(cue)[0]) == record["value_after"], "final value")
    for label, check in record["checks"].items():
        source = path(pilot, label)
        require(_digest(source) == record["verification_sha256"][label], "pose recordings")
        rows = json.loads(source.read_text())["readings"]
        hits = sum(evaluate(brain, r)["choice"] == label for r in rows)
        require(hits == check["passed"] == check["total"] == len(rows), label)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int, nargs="?", default=1)
    results = replay(Pilot(DATA / "stand"), parser.parse_args().run)
    print("Checkpoint reproduced exactly. Encoder counts", results["step"]["delta_encoder_counts"])
    print("Reward", results["reward"], "value", results["value_before"], "→", results["value_after"])
    print("Saved pose checks", results["checks"])
