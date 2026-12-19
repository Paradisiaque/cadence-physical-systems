"""Check the three original XRP recordings with Python's standard library only."""

import csv
import json
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median

EXPERIMENT = Path(__file__).resolve().parent / "experiments" / "001-xrp-distance"
FIELDS = [
    "time",
    "left",
    "right",
    "cm",
    "powered",
    "button",
    "qualified",
    "choice",
    "steps",
    "budget",
    "residual",
    "tolerance",
    "settle_ms",
]


def load_runs(root=EXPERIMENT):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    runs = []
    previous = None
    for meta in manifest["runs"]:
        path = root / "raw" / meta["file"]
        if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            expected = FIELDS + (["proximity"] if meta["placement"] == "fresh" else [])
            if reader.fieldnames != expected:
                raise ValueError(f"Unexpected columns for {path.name}")
            rows = list(reader)
        if len(rows) != meta["rows"]:
            raise ValueError(f"Missing or extra frames in {path.name}")
        for index, row in enumerate(rows, 1):
            time = datetime.fromisoformat(row["time"])
            if time.utcoffset() != timedelta(0) or (previous and time <= previous):
                raise ValueError(f"Unexpected timestamp in {path.name}, frame {index}")
            previous = time
            if not (
                row["powered"] == row["button"] == "False"
                and 0 <= float(row["left"]) <= 1
                and 0 <= float(row["right"]) <= 1
                and 2 <= float(row["cm"]) <= 400
                and 0 < int(row["steps"]) <= int(row["budget"])
                and 0 < float(row["settle_ms"]) < float("inf")
                and (row["qualified"] == "True")
                == (0 <= float(row["residual"]) <= float(row["tolerance"]))
            ):
                raise ValueError(f"Unexpected state in {path.name}, frame {index}")
        runs.append(rows)
    return runs


def summarize(runs):
    near, far, fresh = [[float(r["cm"]) for r in rows] for rows in runs]
    train = set(near[:30] + far[:30])
    midpoint = (median(near[:30]) + median(far[:30])) / 2
    rows = [r for run in runs for r in run]
    return {
        "frames": len(rows),
        "stationary_placements": len(runs),
        "median_cm": [median(v) for v in [near, far, fresh]],
        "distinct_distances_by_placement": [len(set(v)) for v in [near, far, fresh]],
        "qualified_navigation_frames": sum(r["qualified"] == "True" for r in rows),
        "median_navigation_ms": round(median(float(r["settle_ms"]) for r in rows), 6),
        "same_position_checks_with_seen_range": sum(
            d in train for d in near[30:] + far[30:]
        ),
        "recorded_fresh_near": sum(r["proximity"] == "Near" for r in runs[2]),
        "threshold_cm": round(midpoint, 6),
        "threshold_same_position_correct": sum(x < midpoint for x in near[30:])
        + sum(x >= midpoint for x in far[30:]),
        "threshold_fresh_near": sum(x < midpoint for x in fresh),
    }


if __name__ == "__main__":
    print(json.dumps(summarize(load_runs()), indent=2))
