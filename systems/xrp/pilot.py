"""Small CPU Cadence policy. Read-only inference, explicit supervised demonstrations."""

import json
import math
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from cadence import Brain, PopulationCode

DATA = Path(__file__).resolve().parent / "data"
ACTIONS = ("stop", "forward", "left", "right", "signal")
ENCODER = PopulationCode([(0, 1), (0, 1), (0, 60)], per=10)
KEYS = ("left", "right", "cm")


def features(row):
    return [row[k] for k in KEYS]


def valid(row):
    return all(
        type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi
        for x, (lo, hi) in zip(features(row), ((0, 1), (0, 1), (2, 400)))
    )


def allowed(action, row):
    if not valid(row) or action not in ACTIONS:
        return False
    if action == "signal":
        return 15 <= row["cm"] <= 25
    return action == "stop" or row["cm"] > 30


def create_brain():
    return Brain.compose(
        inputs=ENCODER.inputs,
        actions=len(ACTIONS),
        modules=(24,),
        backend="cpu",
        seed=12,
        recall=False,
        learning_qualified=True,
        learning_nudged_steps=1024,
    )


def evaluate(brain, row):
    result = {
        "choice": None,
        "qualified": False,
        "steps": None,
        "budget": None,
        "residual": None,
        "tolerance": None,
        "settle_ms": None,
    }
    if not valid(row):
        return result
    start = perf_counter()
    choice = None
    try:
        choice = ACTIONS[int(brain.predict(ENCODER(features(row)))[0])]
    except RuntimeError:
        # A refused settlement never reuses the previous proposal.
        pass
    info = brain.last_settlement or {}
    residual = float(info.get("max_residual", math.inf))
    tolerance = float(info.get("tolerance", 0))
    ok = bool(
        choice
        and info.get("qualified")
        and math.isfinite(residual)
        and 0 <= residual <= tolerance
        and tolerance > 0
    )
    return {
        "qualified": ok,
        "choice": choice if ok else None,
        "steps": info.get("steps"),
        "budget": info.get("budget"),
        "residual": residual if math.isfinite(residual) else None,
        "tolerance": tolerance,
        "settle_ms": round((perf_counter() - start) * 1000, 3),
    }


class Pilot:
    def __init__(self, folder=DATA):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.labels = self.folder / "lessons.json"
        self.examples = (
            json.loads(self.labels.read_text()) if self.labels.exists() else []
        )
        self.brain = self.restore() if self.examples else create_brain()

    def checkpoint(self, n):
        return self.folder / f"brain-{n}.npz"

    def restore(self):
        return Brain.load(self.checkpoint(len(self.examples)), backend="cpu")

    def counts(self):
        counter = Counter(e["action"] for e in self.examples)
        return {action: counter[action] for action in ACTIONS}

    def teach(self, row, action):
        if not allowed(action, row):
            raise ValueError(
                "Use over 30 cm for driving, 15–25 cm for Signal, or choose Stop."
            )
        entry = {k: row[k] for k in KEYS}
        entry.update(action=action, time=row.get("time"), before=row.get("choice"))
        examples = self.examples + [entry]
        # Rehearse recent examples of every label, giving each represented class equal total weight.
        replay = []
        for a in ACTIONS:
            replay.extend([e for e in examples if e["action"] == a][-12:])
        counts = Counter(e["action"] for e in replay)
        X = ENCODER([features(e) for e in replay])
        y = np.array([ACTIONS.index(e["action"]) for e in replay])
        weights = np.array(
            [len(replay) / (len(counts) * counts[e["action"]]) for e in replay]
        )
        # Start each fit from the same seed so the first label cannot dominate later classes.
        candidate = create_brain()
        for epoch in range(120):
            report = candidate.lesson(X, y, weights=weights)
            if not report["qualified"] or not report["accepted"]:
                raise RuntimeError("Cadence refused this lesson.")
            if (
                epoch >= 29
                and epoch % 10 == 9
                and np.array_equal(candidate.predict(X), y)
            ):
                break
        accuracy = float(np.mean(candidate.predict(X) == y))
        after = evaluate(candidate, row)
        entry.update(after=after["choice"], replay_accuracy=accuracy)
        n = len(examples)
        candidate.save(self.checkpoint(n))
        tmp = self.labels.with_suffix(".tmp")
        tmp.write_text(json.dumps(examples, indent=2, allow_nan=False))
        os.replace(tmp, self.labels)
        self.brain = candidate
        self.examples = examples
        return after, accuracy
