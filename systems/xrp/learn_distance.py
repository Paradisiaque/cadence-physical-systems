"""A separate real-data lesson. This model never requests an actuator."""

import csv
import json
from statistics import median

import numpy as np
from cadence import Brain, PopulationCode

from inspect_data import EXPERIMENT

from .pilot import DATA

RAW = EXPERIMENT / "raw"

RUNS = ("usb-20261219-153354.csv", "target-20261219-153640.csv")
CODE = PopulationCode([(0, 60)], per=10)
LABELS = ("Near", "Far")
MODEL = DATA / "distance.npz"


def read_run(name):
    with (RAW / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 60 or not all(
        r["powered"] == "False" and r["qualified"] == "True" for r in rows
    ):
        raise ValueError("Use the two 60-frame stationary runs")
    return [float(r["cm"]) for r in rows]


def fit():
    DATA.mkdir(exist_ok=True)
    values = [read_run(run) for run in RUNS]
    train = CODE([[x] for v in values for x in v[:30]])
    test = CODE([[x] for v in values for x in v[30:]])
    y = np.repeat([0, 1], 30)
    b = Brain.compose(
        inputs=CODE.inputs,
        actions=2,
        modules=(16,),
        backend="cpu",
        seed=12,
        recall=False,
        learning_qualified=True,
        learning_nudged_steps=1024,
    )
    baseline = b.predict(test)
    for step in range(300):
        result = b.lesson(train, y)
        if not result["qualified"] or not result["accepted"]:
            raise RuntimeError("Unqualified lesson")
        if step % 10 == 9 and np.array_equal(b.predict(train), y):
            break
    after = b.predict(test)
    summary = {
        "labels_by_recording": dict(zip(RUNS, LABELS)),
        "median_cm": [median(v) for v in values],
        "train": "First 30 frames of each recording. Range only.",
        "lessons": step + 1,
        "evaluation": "Last 30 frames of each recording. Same two setups, correlated frames.",
        "frames": len(y),
        "before_correct": int(np.sum(baseline == y)),
        "after_correct": int(np.sum(after == y)),
        "qualified": bool(b.last_settlement["qualified"]),
        "confusion_actual_rows_predicted_columns": [
            np.bincount(after[y == a], minlength=2).tolist() for a in (0, 1)
        ],
        "limitation": "Two distance clusters only. A threshold also separates them. No independent navigation trial.",
    }
    b.save(MODEL)
    if not np.array_equal(Brain.load(MODEL, backend="cpu").predict(test), after):
        raise RuntimeError("Checkpoint verification failed.")
    (DATA / "distance-report.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def classify(model, cm):
    if model is None or cm is None or not 2 <= cm <= 400:
        return None
    try:
        i = model.predict(CODE([cm]))[0]
        return LABELS[i] if model.last_settlement["qualified"] else None
    except RuntimeError:
        return None


if __name__ == "__main__":
    print(json.dumps(fit(), indent=2))
