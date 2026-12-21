"""Rebuild the next-range forecast chronologically, with no live sensor connection.

Only reflectance and sonar enter the model. A frame's forecast targets the next
observation in the same segment. The score at this frame belongs to the previous
forecast. A gap discards that outstanding forecast without scoring or teaching it.
"""
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "002-xrp-steering"))

from cadence_xrp import XRPBrain
from companion_replay import FLOOR_LESSONS
import sensor_stream
from study_range import StudyRange


_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)  # Arbitrary anchor for relative times.
_FIELDS = ("band", "forecast", "predicted", "repeat", "frozen", "correct", "updates", "segment")
_VOTES = dict(online="predicted", frozen="frozen", repeat="repeat")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _frame(record, index, previous):
    seq, elapsed, stamp = record["seq"], record["elapsed_ms"], record["stamp_us"]
    _check(type(seq) is int and seq == index, "out-of-order sequence")
    _check(_number(elapsed) and elapsed >= 0 and type(stamp) is int,
           "invalid relative time")
    if previous is None:
        _check(stamp == 0, "expected first stamp_us to be zero")
    else:
        _check(stamp > previous["stamp_us"] and elapsed > previous["elapsed_ms"],
               "non-increasing observation times")
    reading = record["reading"]
    counts = reading["counts"]
    _check(reading["powered"] is True and reading["button"] is False
           and _number(reading["yaw"]) and type(counts) is list and len(counts) == 2
           and all(type(n) is int for n in counts), "invalid sensor packet")
    when = _EPOCH + timedelta(microseconds=stamp)
    return dict(frame=seq, time=when.isoformat(), age_ms=0, connected=True, stand=False,
                transport="ble", powered=reading["powered"], button=reading["button"],
                left=reading["left"], right=reading["right"], cm=reading["cm"])


def _verify(logged, current, weight_count):
    for key in _FIELDS:
        value = logged[key]
        _check(type(value) is type(current[key]) and value == current[key], f"mismatched {key}")
    interval = logged["interval_ms"]
    if current["interval_ms"] is None:
        _check(interval is None, "interval_ms must be absent on segment starts")
    else:
        _check(_number(interval) and math.isclose(interval, current["interval_ms"],
                                                 rel_tol=0, abs_tol=1e-8),
               "mismatched interval_ms")
    # Count nonzero changes independently. A different platform may round a tiny
    # delta to zero. Update events and all three categorical forecasts must agree.
    changed = logged["changed"]
    _check(type(changed) is int and 0 <= changed <= weight_count
           and bool(changed) == bool(current["changed"]), "invalid changed-weight event")


def _scores(rows):
    total = len(rows)
    scores = {}
    for name, field in _VOTES.items():
        correct = sum(row[field] == row["band"] for row in rows)
        scores[name] = dict(correct=correct, total=total, accuracy=correct / total if total else None)
    return scores


def analyze(records):
    """Replay the published timeline without using its forecasts as model inputs.

    changed_weights sums per-frame counts. A weight can contribute repeatedly.
    The difference list records any variation between these counts across fits.
    No absolute timestamp, lab checkpoint or weight digest is required.
    """
    _check(type(records) is list and records, "expected a nonempty observation timeline")
    rows, differences = [], []
    with TemporaryDirectory(prefix="cadence-range-") as folder:
        basis = Path(folder) / "floor.npz"
        XRPBrain.fit(FLOOR_LESSONS).save(basis)
        with patch.object(sensor_stream, "SOURCE", basis), closing(StudyRange(folder)) as study:
            weight_count = study.brain.brain.weights.size
            previous = None
            for index, record in enumerate(records):
                try:
                    frame = _frame(record, index, previous)
                    current = study.accept(frame)
                    logged = record["forecast"]
                    _verify(logged, current, weight_count)
                    if logged["changed"] != current["changed"]:
                        differences.append(dict(seq=index, recorded=logged["changed"],
                                                replayed=current["changed"]))
                    rows.append(current)
                    previous = record
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"Invalid range observation {index}: {exc}") from exc
            origin = study.origin_cm

    scored = [row for row in rows if row["predicted"] is not None]
    transitions = [row for row in scored if row["repeat"] != row["band"]]
    bands = Counter(str(row["band"]) for row in rows)
    return dict(
        total=len(rows), origin_cm=origin, thresholds_cm=[origin - 2, origin - 1],
        bands={str(i): bands[str(i)] for i in range(3)},
        segments=rows[-1]["segment"], gaps=rows[-1]["segment"] - 1,
        scored=len(scored), transitions=len(transitions), updates=rows[-1]["updates"],
        changed_weights=sum(record["forecast"]["changed"] for record in records),
        changed_weight_differences=differences,
        scores=_scores(scored), transition_scores=_scores(transitions),
    )
