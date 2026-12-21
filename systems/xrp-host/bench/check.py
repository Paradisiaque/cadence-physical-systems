"""Offline consistency check for the public pulse table. Standard library only."""
import json
from pathlib import Path


COUNTS = ((0, 35), (36, 47), (34, 38), (34, 31), (45, 44), (35, 35), (47, 42),
          (38, 42), (37, 47), (47, 46), (35, 35), (47, 47), (49, 49), (12, 23), (34, 43))


def unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate field")
    return row


def check(rows):
    if not isinstance(rows, list) or len(rows) != len(COUNTS):
        raise ValueError("Expected 15 completed pulses")
    gaps = []
    for i, (row, counts) in enumerate(zip(rows, COUNTS), 1):
        expected = dict(index=i, surface="floor" if i == 14 else "raised",
                        action="forward", ports=[1, 2] if i == 1 else [3, 2],
                        effort_pct={4: [28, 27], 8: [27, 28]}.get(i, [28, 28]),
                        duration_ms=100, delta_encoder_counts=list(counts), outcome="finished")
        # Compare JSON types as well as values. In Python, True == 1.
        if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Unexpected fields or measurements at row {i}")
        if 2 <= i <= 13:
            left, right = row["delta_encoder_counts"]
            gaps.append(abs(left-right))
    return len(gaps), sum(g <= 2 for g in gaps), gaps.count(0)


if __name__ == "__main__":
    data = Path(__file__).with_name("pulses.json").read_text(encoding="utf-8")
    n, close, equal = check(json.loads(data, object_pairs_hook=unique))
    print(f"Verified 15 completed pulses. Of {n} raised calibration runs after rewiring, "
          f"{close} finished within two counts and {equal} matched exactly.")
