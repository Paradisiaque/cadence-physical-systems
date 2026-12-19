"""Rebuild experiment 001 on CPU without opening a serial port or contacting the lab."""

import json

from inspect_data import EXPERIMENT, load_runs, summarize
from systems.xrp.learn_distance import fit
from systems.xrp.pilot import DATA, create_brain, evaluate
from systems.xrp.replay import replay


def verify():
    runs = load_runs()
    expected = json.loads((EXPERIMENT / "summary.json").read_text())
    if summarize(runs) != expected:
        raise ValueError("Recorded metrics or the threshold baseline changed")
    print("Verified all three CSVs and the training-only threshold comparison.")
    print(
        f"Threshold {expected['threshold_cm']:.4f} cm, "
        f"{expected['threshold_same_position_correct']}/60 same-position checks, "
        f"{expected['threshold_fresh_near']}/60 fresh Near calls."
    )

    # The original navigation model had no lessons. Use one prediction per row as recorded.
    navigation = create_brain()
    count = 0
    for rows in runs:
        for row in rows:
            inputs = {k: float(row[k]) for k in ("left", "right", "cm")}
            result = evaluate(navigation, inputs)
            if (
                not result["qualified"]
                or result["choice"] != row["choice"]
                or result["steps"] != int(row["steps"])
                or result["budget"] != int(row["budget"])
            ):
                raise ValueError(
                    f"Navigation replay diverged at {row['time']}: {result}"
                )
            count += 1
    print(f"Navigation replay matched {count}/180 choices, sweeps and qualifications.")
    print(
        f"Recorded median {expected['median_navigation_ms']} ms. Timing is host-specific."
    )

    original = json.loads((EXPERIMENT / "original-fit.json").read_text())
    refit = fit()
    if original != refit:
        raise ValueError(f"Distance refit differs from published report: {refit}")
    print(
        f"Distance model matched the original {refit['lessons']} lessons. "
        f"Same-position checks {refit['before_correct']}/60 before and {refit['after_correct']}/60 after."
    )
    frames = replay()
    if any(r["proximity"] is None for r in frames):
        raise ValueError("At least one distance classification did not qualify")
    # This file is generated locally to populate the optional observation dashboard.
    (DATA / "recordings.json").write_text(json.dumps(frames, allow_nan=False) + "\n")
    print(
        "Reproduced experiment 001, including all 60 live classifications at the third placement."
    )


if __name__ == "__main__":
    verify()
