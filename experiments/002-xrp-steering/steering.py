"""Independent Cadence steering proposals from a floor reading and a relative goal.

Positive angular error is clockwise. Training uses synthetic, labeled observations.
This module has no hardware access. A settled proposal is not permission to move.
"""
from collections import Counter
from collections.abc import Mapping
from itertools import product
from math import isfinite
from time import perf_counter

import numpy as np
from cadence import Brain, PopulationCode

from cadence_xrp.guards import valid
from cadence_xrp.network import OUTPUTS


_ACTIONS = {slots: name for name, slots in OUTPUTS.items() if name != "signal"}
_SENSES = {"floor": 16, "sonar": 14, "goal": 16}
_FLOOR = PopulationCode([(0, 1), (0, 1)], per=8)
# Fine resolution near the clearance and alignment transitions. The wide codes
# remain sensitive across the physical ranges even when the fine codes saturate.
_NEAR = PopulationCode([(33, 42)], per=10)
_RANGE = PopulationCode([(2, 400)], per=4)
_ALIGNMENT = PopulationCode([(-6, 6)], per=12)
_BEARING = PopulationCode([(-180, 180)], per=4)


def _encode(samples):
    """Rows contain only measured left reflectance, right reflectance, cm and goal error."""
    x = np.asarray(samples, dtype=float)
    cm, degrees = x[:, 2:3], x[:, 3:4]
    return {
        "floor": .2 * _FLOOR(x[:, :2]),
        "sonar": np.hstack((_NEAR(cm), .1 * _RANGE(cm))),
        "goal": np.hstack((_ALIGNMENT(degrees), .1 * _BEARING(degrees))),
    }


def _lessons():
    # Only supervised examples encode action labels. No class is assigned to
    # intermediate distances (35, 40) or angular magnitudes (2, 5).
    turns = [(-90, "left"), (-5, "left"), (-2, "forward"), (0, "forward"),
             (2, "forward"), (5, "right"), (90, "right")]
    samples, targets = [], []
    for cm, (degrees, direction) in product((20, 35, 40, 60), turns):
        samples.append((.55, .60, cm, degrees))
        targets.append(OUTPUTS["stop" if cm <= 35 else direction])
    counts = Counter(targets)
    weights = np.array([len(targets) / (len(counts) * counts[t]) for t in targets])
    return _encode(samples), np.array(targets), weights


class Steering:
    """A full Cadence graph with independent left wheel, right wheel and arm slots."""

    def __init__(self, brain):
        self.brain = brain

    @classmethod
    def fit(cls):
        brain = Brain.compose(
            senses=_SENSES, modules=(32, 24), observers=(8,), actions=6, slots=(2, 2, 2),
            backend="cpu", seed=12, teaching="normalized", learning_qualified=True,
            learning_nudged_steps=1024, learning_tolerance=.0003, learning_surprise=False,
            working_memory_amplitude=.03, history_amplitude=.03, recall_amplitude=.03,
        )
        observations, labels, weights = _lessons()
        for _ in range(100):
            report = brain.lesson(observations, labels, weights=weights)
            if not report["qualified"] or not report["accepted"]:
                raise RuntimeError("Cadence refused a steering lesson.")
        if not np.array_equal(brain.predict(observations), labels):
            raise RuntimeError("Steering fit failed to reproduce the synthetic lessons.")
        brain.reset()
        return cls(brain)

    def save(self, path):
        return self.brain.save(path)

    @classmethod
    def load(cls, path):
        brain = Brain.load(path, backend="cpu")
        layout = brain.describe()["layout"]
        if (layout.get("senses") != {"floor": [0, 16], "sonar": [16, 30], "goal": [30, 46]}
                or layout["modules"] != [32, 24] or layout["observers"] != [8]
                or layout["slots"] != [2, 2, 2] or not brain.learner.config.qualified
                or brain.learner.config.tolerance != .0003 or brain.learner.updates < 1
                or not np.isfinite(brain.brain.weights).all()):
            raise ValueError("Incompatible Cadence steering checkpoint.")
        brain.reset()
        return cls(brain)

    def reset(self):
        self.brain.reset()

    def decide(self, row, error_deg):
        """Take a fresh, memory-independent reading and expose the solver's actual choice."""
        result = dict(choice=None, slots=None, qualified=False, residual=None,
                      steps=None, tolerance=None, settle_ms=None)
        self.reset()
        if (not isinstance(row, Mapping) or not valid(row)
                or type(error_deg) not in (int, float) or not -180 <= error_deg <= 180):
            return result
        inputs = _encode([(row["left"], row["right"], row["cm"], error_deg)])
        start = perf_counter()
        try:
            raw = self.brain.predict(inputs)
        except RuntimeError:
            # A refused settlement has no new motor output.
            return result
        result["settle_ms"] = round((perf_counter() - start) * 1000, 3)
        report = self.brain.last_settlement or {}
        residual, tolerance = report.get("max_residual"), report.get("tolerance")
        if (report.get("qualified") is not True or residual is None or tolerance is None
                or not isfinite(tolerance) or tolerance <= 0 or not 0 <= residual <= tolerance
                or raw.shape != (1, 3) or not np.isin(raw, [0, 1]).all()):
            return result
        slots = [int(bit) for bit in raw[0]]
        # The arm is always outside this policy's scope, including an arm-only vote.
        choice = _ACTIONS.get(tuple(slots))
        result.update(choice=choice, slots=slots, qualified=choice is not None,
                      steps=int(report["steps"]), residual=float(residual), tolerance=float(tolerance))
        return result
