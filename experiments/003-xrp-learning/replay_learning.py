"""Offline verification of a chronological sequence of completed XRP pulses.

The recorded weight digests must form a continuous chain. A fresh CPU fit can
have different floating-point bytes, so the replay compares predictions,
settlements and weight change counts independently of digest equality. Chain
continuity does not authenticate a recording or recover an omitted final pulse.
"""
from collections import Counter
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "002-xrp-steering"))

from steering import Steering
from yaw_study import YawStudy


_HASHES = ("before_sha256", "after_sha256", "frozen_sha256")
_VOTES = {"online": "prediction", "frozen": "frozen", "repeat": "repeat", "rule": "rule"}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _close(a, b):
    return _number(a) and _number(b) and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-6)


def _counts(values):
    return type(values) is list and len(values) == 2 and all(type(n) is int for n in values)


def _sensors(row):
    _check(row["powered"] is True and row["button"] is False and _counts(row["counts"])
           and all(_number(row[k]) for k in ("left", "right", "cm", "yaw"))
           and 0 <= row["left"] <= 1 and 0 <= row["right"] <= 1 and 2 <= row["cm"] <= 400,
           "invalid sensor reading")


def _settlement(row, prefix=""):
    residual, tolerance = row[prefix + "residual"], row[prefix + "tolerance"]
    _check(_number(residual) and _number(tolerance) and 0 <= residual <= tolerance
           and tolerance > 0 and type(row[prefix + "steps"]) is int and row[prefix + "steps"] > 0,
           "invalid solver settlement")


def _match(record, replayed):
    for key, expected in replayed.items():
        if key in _HASHES or key == "settle_ms":
            continue
        actual = record[key]
        if type(expected) is float:
            same = _close(actual, expected)
        else:
            same = type(actual) is type(expected) and actual == expected
        _check(same, f"mismatched {key}")


def _pulse(record, model, study):
    reading = record["reading"]
    _sensors(reading)
    error = record["error_deg"]
    _check(_number(error) and -180 <= error <= 180, "invalid bearing cue")
    cue = {key: reading[key] for key in ("left", "right", "cm")}
    decision = record["decision"]
    _check(decision["qualified"] is True and decision["choice"] in ("left", "right", "forward")
           and type(decision["slots"]) is list and all(type(n) is int for n in decision["slots"])
           and _number(decision["settle_ms"]) and decision["settle_ms"] >= 0,
           "invalid steering vote")
    _settlement(decision)
    _match(decision, model.decide(cue, error))

    # Forecast from the original cue before reading any movement outcome.
    prediction = study.predict(cue, error)
    _check(prediction["qualified"], "replayed prediction did not settle")
    learning = record["learning"]
    _settlement(learning)
    _settlement(learning, "frozen_")
    _match(learning, prediction)

    before, after = record["before"], record["after"]
    _sensors(before)
    _sensors(after)
    _check(record["reason"] == "pulse" and _number(record["drive_ms"]) and record["drive_ms"] > 0,
           "incomplete pulse")
    _check(reading["counts"] == before["counts"] and _counts(record["counts"])
           and record["counts"] == [a-b for a, b in zip(after["counts"], before["counts"])],
           "inconsistent encoder deltas")
    delta = after["yaw"] - before["yaw"]
    _check(_close(record["yaw_delta"], delta), "inconsistent signed yaw change")
    result = study.observe(delta)
    _match(learning, result)
    return result


def _verify_chain(learning, previous, frozen):
    for key in _HASHES:
        _check(re.fullmatch("[0-9a-f]{64}", learning[key]), f"invalid {key}")
    if frozen is None:
        frozen = previous = learning["frozen_sha256"]
    _check(learning["frozen_sha256"] == frozen and learning["before_sha256"] == previous,
           "broken recorded weight chain")
    _check((learning["after_sha256"] != previous) == (learning["changed_weights"] > 0),
           "recorded hash transition disagrees with weight changes")
    return learning["after_sha256"], frozen


def _score(rows, key):
    available = [row for row in rows if row[key] is not None]
    correct = sum(row[key] == row["actual"] for row in available)
    return dict(correct=correct, total=len(available),
                accuracy=correct/len(available) if available else None)


def analyze(records):
    """Verify feedback dictionaries in poll order and return a JSON-ready summary.

    A poll without a pulse has no feedback record. Poll numbers may skip, but
    each completed pulse must appear exactly once. Repeat is scored only when a
    prior accepted observation exists. Any failed verification raises ValueError.
    """
    _check(type(records) is list and records, "expected a nonempty list of completed pulses")
    model = Steering.fit()
    study = YawStudy(model)
    rows, actions = [], Counter()
    previous = frozen = None
    seq = 0
    for index, record in enumerate(records, 1):
        try:
            _check(type(record["seq"]) is int and record["seq"] > seq, "polls out of order")
            seq = record["seq"]
            result = _pulse(record, model, study)
            previous, frozen = _verify_chain(record["learning"], previous, frozen)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid feedback record {index}: {exc}") from exc
        actions[record["decision"]["choice"]] += 1
        rows.append(result)

    return dict(
        total=len(rows), qualified=sum(row["qualified"] for row in rows),
        accepted=sum(row["accepted"] for row in rows),
        changed_updates=sum(row["changed_weights"] > 0 for row in rows),
        changed_weights=sum(row["changed_weights"] for row in rows),
        actions=dict(actions), outcomes=dict(Counter(row["actual"] for row in rows)),
        scores={name: _score(rows, key) for name, key in _VOTES.items()},
        initial_sha256=frozen, final_sha256=previous, frozen_sha256=frozen, hash_chain_verified=True,
    )
