"""Record 60 distinct observation frames from the local bench, with no teaching."""

import csv
import json
from datetime import datetime
from statistics import median
from time import monotonic, sleep
from urllib.request import urlopen

from .pilot import DATA


def capture():
    keys = [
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
        "proximity",
    ]
    DATA.mkdir(exist_ok=True)
    path = DATA / datetime.now().strftime("target-%Y%m%d-%H%M%S.csv")
    rows = []
    last = None
    deadline = monotonic() + 35
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        while len(rows) < 60 and monotonic() < deadline:
            with urlopen("http://127.0.0.1:8791/state", timeout=3) as response:
                row = json.load(response)
            if not row["connected"]:
                raise RuntimeError(row["message"])
            if row["powered"]:
                raise RuntimeError("Turn motor power off before capture.")
            if row["frame"] != last:
                last = row["frame"]
                writer.writerow({k: row[k] for k in keys})
                rows.append(row)
            sleep(0.14)
    if len(rows) != 60:
        raise RuntimeError(
            f"Partial capture in {path.name}. Got {len(rows)} of 60 frames."
        )
    print(path)
    print(
        len(rows),
        "samples",
        sum(r["qualified"] for r in rows),
        "qualified",
        sum(r["powered"] for r in rows),
        "powered",
    )
    for k in ("left", "right", "cm", "steps", "residual", "settle_ms"):
        vals = [r[k] for r in rows if r[k] is not None]
        if vals:
            print(k, min(vals), median(vals), max(vals))


if __name__ == "__main__":
    capture()
