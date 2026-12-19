"""Re-score the archived USB frames with the saved distance network. No USB or training."""

import csv
import json
from collections import Counter
from statistics import median

from cadence import Brain

from .learn_distance import MODEL, RAW, RUNS, classify
from .pilot import DATA

TEST_RUN = "target-20261219-153818.csv"


def replay():
    model = Brain.load(MODEL, backend="cpu")
    frames = []
    names = ("Initial position", "Farther target", "Fresh check")
    for index, name in enumerate((*RUNS, TEST_RUN)):
        with (RAW / name).open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 60:
            raise ValueError("Missing frames in " + name)
        for row in rows:
            label = classify(model, float(row["cm"]))
            if row.get("proximity") and row["proximity"] != label:
                raise ValueError("Refit prediction differs from USB log")
            if row["powered"] != "False":
                raise ValueError("Expected a stationary recording")
            frame = {
                k: float(row[k])
                for k in ("cm", "left", "right", "settle_ms", "residual", "tolerance")
            }
            frame.update(
                steps=int(row["steps"]),
                budget=int(row["budget"]),
                qualified=row["qualified"] == "True",
                choice=row["choice"],
                powered=False,
                button=row["button"] == "True",
                proximity=label,
                position=names[index],
                frame=len(frames) + 1,
            )
            frames.append(frame)
        print(
            names[index],
            median(r["cm"] for r in frames[-60:]),
            "cm",
            dict(Counter(r["proximity"] for r in frames[-60:])),
        )
    print(
        sum(r["qualified"] for r in frames),
        "settled. Median",
        round(median(r["settle_ms"] for r in frames), 6),
        "ms",
    )
    return frames


if __name__ == "__main__":
    path = DATA / "recordings.json"
    path.write_text(json.dumps(replay(), allow_nan=False) + "\n")
