"""Predict measured yaw direction with two independent copies of Cadence.

Both copies inherit the trained steering graph. The added yaw slot starts with
zero incoming weights and no yaw lessons. Cadence selects the first index for
an exact tie, so the frozen comparator initially and ordinarily says "still".
Only the online copy gets a lesson, after the forecast and measurement. Its
other three slots have OPEN targets. Shared features of this copy can change,
so its checkpoint is for studying outcomes only. There is no actuator I/O.
"""
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from math import isfinite

import numpy as np
from cadence.learning import OPEN

from cadence_xrp.guards import valid
from steering import _encode


_YAW = ("still", "left", "right")
_THRESHOLD_DEG = .25


def _digest(brain):
    """SHA-256 of the graph's synaptic weight array in C order."""
    return sha256(brain.brain.weights.tobytes()).hexdigest()


def _finite(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def _forecast(brain, inputs):
    brain.reset()
    try:
        outputs = brain.predict(inputs)
    except RuntimeError:
        return None
    report = brain.last_settlement or {}
    residual, tol = report.get("max_residual"), report.get("tolerance")
    steps = report.get("steps")
    if (report.get("qualified") is not True or not _finite(residual) or not _finite(tol)
            or tol <= 0 or not 0 <= residual <= tol or type(steps) is not int or steps < 1
            or outputs.shape != (1, 4) or outputs[0, 3] not in (0, 1, 2)):
        return None
    return _YAW[int(outputs[0, 3])], steps, residual, tol


class YawStudy:
    """Forecast one pulse at a time. Positive measured yaw is counterclockwise.

    The requested bearing uses Steering's clockwise sign convention. The goal
    rule predicts a turn for errors of 5 degrees or larger in magnitude. Repeat
    is unavailable until the first accepted observation. Neither baseline
    supplies a training target.
    """

    def __init__(self, model):
        source = model.brain
        if (tuple(source.learner.slot_sizes) != (2, 2, 2) or not source.learner.config.qualified
                or source.learner.updates < 1 or not np.isfinite(source.brain.weights).all()):
            raise ValueError("Expected a trained, qualified steering graph.")
        # grow() carries the source construction seed and returns an independent graph.
        self._brain = source.grow(slots=(2, 2, 2, 3))
        self._frozen = deepcopy(self._brain)
        self._previous = None
        self._pending = None

    def predict(self, row, error_deg):
        """Record a prediction before measurement. Only qualified pairs can learn."""
        if self._pending is not None:
            raise RuntimeError("Observe or discard the pending prediction first.")
        record = dict(prediction=None, frozen=None, repeat=self._previous, rule=None,
                      qualified=False, steps=None, residual=None, tolerance=None,
                      before_sha256=_digest(self._brain), frozen_sha256=_digest(self._frozen))
        if (not isinstance(row, Mapping) or not valid(row) or not _finite(error_deg)
                or not -180 <= error_deg <= 180):
            return record
        inputs = _encode([(row["left"], row["right"], row["cm"], error_deg)])
        current = _forecast(self._brain, inputs)
        frozen = _forecast(self._frozen, inputs)
        if current is None or frozen is None:
            return record
        record.update(prediction=current[0], steps=current[1], residual=current[2],
                      tolerance=current[3], frozen=frozen[0], frozen_steps=frozen[1],
                      frozen_residual=frozen[2], frozen_tolerance=frozen[3], qualified=True,
                      rule="left" if error_deg <= -5 else "right" if error_deg >= 5 else "still")
        self._pending = (record.copy(), inputs)
        return record

    def discard(self):
        """Cancel an unmatched forecast when a pulse or its measurement is skipped."""
        self._pending = None

    def observe(self, delta_deg):
        """Consume one pending prediction and teach only its measured yaw category."""
        if self._pending is None:
            raise RuntimeError("A qualified prediction is required before observing yaw.")
        record, inputs = self._pending
        self._pending = None
        record.update(actual=None, delta_deg=None, correct=None, frozen_correct=None,
                      repeat_correct=None, rule_correct=None, accepted=False,
                      after_sha256=record["before_sha256"], changed_weights=0)
        if not _finite(delta_deg):
            return dict(record, reason="invalid_yaw")
        actual = ("left" if delta_deg >= _THRESHOLD_DEG else
                  "right" if delta_deg <= -_THRESHOLD_DEG else "still")
        record.update(actual=actual, delta_deg=delta_deg, correct=record["prediction"] == actual,
                      frozen_correct=record["frozen"] == actual, rule_correct=record["rule"] == actual,
                      repeat_correct=None if record["repeat"] is None else record["repeat"] == actual)

        # Stage the lesson on a copy so an unqualified phase or a non-finite
        # weight cannot change either comparator or the next prediction.
        candidate = deepcopy(self._brain)
        candidate.reset()
        labels = np.array([[OPEN, OPEN, OPEN, _YAW.index(actual)]])
        try:
            report = candidate.lesson(inputs, labels, record_demo=False)
        except RuntimeError:
            return dict(record, reason="lesson_refused")
        if (report.get("qualified") != 1 or report.get("accepted") != 1
                or not np.isfinite(candidate.brain.weights).all()):
            return dict(record, reason="lesson_refused")
        changed = np.count_nonzero(candidate.brain.weights != self._brain.brain.weights)
        self._brain = candidate
        self._previous = actual
        return dict(record, accepted=True, reason="accepted", after_sha256=_digest(candidate),
                    changed_weights=int(changed))

    def save(self, path):
        """Save just the online four-slot Cadence brain for offline analysis."""
        return self._brain.save(path)
