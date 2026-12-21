"""Reproduce the synthetic steering study in memory, without XRP hardware.

The test set measures agreement with a hand-written labeling rule on a finite
grid. No observations come from a physical navigation run.
"""
from collections import Counter
from itertools import product
from random import Random

import numpy as np

from steering import _ACTIONS, _encode, _lessons


_CLASSES = ("left", "right", "forward", "stop")
_SHUFFLE_SEED = 187


def training_rows():
    """Recover the raw feature grid and copy the targets and weights used by fit."""
    # _lessons returns encoded inputs. Check the raw coordinates against those
    # inputs so a changed training grid cannot silently mislabel the export.
    samples = [(.55, .60, cm, angle) for cm, angle in
               product((20, 35, 40, 60), (-90, -5, -2, 0, 2, 5, 90))]
    encoded, targets, weights = _lessons()
    for name, values in _encode(samples).items():
        if not np.array_equal(values, encoded[name]):
            raise ValueError("Raw training coordinates differ from the fitted steering lessons.")
    return [
        dict(left=left, right=right, cm=cm, error_deg=angle, label=_ACTIONS[tuple(slots)],
             slots=slots.tolist(), weight=float(weight))
        for (left, right, cm, angle), slots, weight in zip(samples, targets, weights, strict=True)
    ]


def _cases():
    # Reproduce test_steering.py's full Cartesian grid and mixed presentation order.
    floors = list(product((.47581, .63577), (.52196, .68192))) + [(.51, .56)]
    distances = (2, 19.6, 34.8, 35, 40, 41.5, 56.1, 99.7, 150, 400)
    angles = (-180, -20, -12, -8, -5, -2, 0, 2, 5, 8, 12, 20, 180)
    cases = list(product(floors, distances, angles))
    Random(_SHUFFLE_SEED).shuffle(cases)
    return cases


def _label(cm, angle):
    if cm <= 35:
        return "stop"
    if angle <= -5:
        return "left"
    if angle >= 5:
        return "right"
    return "forward"


def _score(expected, predicted):
    """Rows are reference labels. Refused decisions count as errors."""
    matrix = {label: dict.fromkeys((*_CLASSES, "unqualified"), 0) for label in _CLASSES}
    for label, choice in zip(expected, predicted, strict=True):
        matrix[label][choice] += 1
    correct = sum(matrix[label][label] for label in _CLASSES)
    recall = [matrix[label][label] / sum(matrix[label].values()) for label in _CLASSES]
    return dict(correct=correct, accuracy=correct/len(expected),
                balanced_accuracy=sum(recall)/len(recall)), matrix


def study(model):
    """Return summary and individual trials in test order, excluding elapsed times.

    Accuracy is a fraction over all trials. Balanced accuracy averages recall
    across the four reference classes, giving each class equal weight.
    """
    rows = []
    for (left, right), cm, angle in _cases():
        vote = model.decide(dict(left=left, right=right, cm=cm), angle)
        rows.append(dict(
            left=left, right=right, cm=cm, error_deg=angle,
            expected=_label(cm, angle), actual=vote["choice"], slots=vote.get("slots"),
            qualified=vote["qualified"] is True and vote["choice"] in _CLASSES,
            steps=vote.get("steps"), residual=vote.get("residual"), tolerance=vote.get("tolerance"),
        ))

    expected = [row["expected"] for row in rows]
    predicted = [row["actual"] if row["qualified"] else "unqualified" for row in rows]
    scores, matrix = _score(expected, predicted)
    majority = Counter(row["label"] for row in training_rows()).most_common(1)[0][0]
    constant, _ = _score(expected, [majority] * len(rows))
    # The rule itself generates the reference labels, so a perfect match is tautological.
    rule, _ = _score(expected, expected)
    summary = dict(
        total=len(rows), **scores, qualified=sum(row["qualified"] for row in rows),
        confusion=matrix, shuffle_seed=_SHUFFLE_SEED,
        baselines=dict(
            constant=dict(choice=majority, **constant),
            label_rule=dict(**rule, description=(
                "This rule generates the labels. Stop at or below 35 cm. Otherwise turn "
                "left at -5 degrees or less, right at +5 degrees or more, else go forward."
            )),
        ),
        held_out=("Five synthetic floor pairs are absent from training. Some ranges and angles "
                  "overlap training. The grid tests agreement with the label rule only."),
        ambiguous=("The grid excludes 35 < cm < 40 and 2 < abs(error_deg) < 5. "
                   "Behavior in those intervals is unscored."),
    )
    return summary, rows
