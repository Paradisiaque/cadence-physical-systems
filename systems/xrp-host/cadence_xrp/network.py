"""One Cadence graph, three actuator slots. No serial or movement code."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from cadence import Brain, PopulationCode

from .guards import ACTIONS, allowed, features, valid

# Positive effort on the opposite wheel steers. A signal never drives a wheel.
OUTPUTS = {
    "stop": (0, 0, 0),
    "forward": (1, 1, 0),
    "left": (0, 1, 0),
    "right": (1, 0, 0),
    "signal": (0, 0, 1),
}
_CHOICE = {bits: name for name, bits in OUTPUTS.items()}
_SENSES = {"floor": 20, "sonar": 10, "imu": 6, "encoders": 2, "command": 6, "available": 2}
_POSE = PopulationCode([(0, 1), (0, 1), (0, 60)], per=10)


def encode(row):
    """Encode one reading. Absent historical channels differ from measured zeros."""
    if not isinstance(row, Mapping) or not valid(row):
        raise ValueError("Invalid reflectance or distance.")
    pose = _POSE(features(row))
    imu = row.get("imu")
    delta = row.get("delta_encoder_counts")
    if imu is not None and (
        not isinstance(imu, (list, tuple)) or len(imu) != 6 or
        any(type(v) not in (int, float) or not math.isfinite(v) for v in imu)
    ):
        raise ValueError("Expected six finite IMU axes in g and degrees/s.")
    if delta is not None and (
        not isinstance(delta, (list, tuple)) or len(delta) != 2 or
        any(type(v) is not int or abs(v) > 2**31 for v in delta)
    ):
        raise ValueError("Expected two signed encoder changes.")
    previous = row.get("previous")
    angle = row.get("commanded_degrees")
    if previous is not None and previous not in ACTIONS:
        raise ValueError("Unknown previous action.")
    if previous == "signal":
        if type(angle) is not int or not 70 <= angle <= 110:
            raise ValueError("A signal needs the actual commanded angle.")
    elif angle is not None:
        raise ValueError("Only a signal has a servo target.")
    return {
        "floor": pose[:, :20], "sonar": pose[:, 20:],
        "imu": np.clip(np.array([imu or [0]*6]) / [4, 4, 4, 500, 500, 500], -1, 1),
        "encoders": np.clip(np.array([delta or [0, 0]]) / 585, -1, 1),
        "command": .25 * np.array([[float(previous == a) for a in ACTIONS] + [(angle or 0)/180]]),
        "available": np.array([[float(imu is not None), float(delta is not None)]]),
    }


def _compose():
    return Brain.compose(
        senses=_SENSES, modules=(32, 24), observers=(8,), actions=6, slots=(2, 2, 2),
        backend="cpu", seed=12, learning_qualified=True, learning_nudged_steps=1024,
        learning_tolerance=.0003, learning_surprise=False, working_memory_amplitude=.03,
        history_amplitude=.03, recall_amplitude=.03,
    )


@dataclass(frozen=True)
class Decision:
    """Qualified describes numerical settlement. Even a settled choice can be refused."""
    choice: str | None
    slots: tuple[int, int, int] | None
    qualified: bool
    reason: str
    steps: int | None = None
    residual: float | None = None
    tolerance: float | None = None
    settle_ms: float | None = None


class XRPBrain:
    """Supervised weights with continuing, deterministic Cadence inference."""

    def __init__(self):
        self.brain = _compose()

    @classmethod
    def fit(cls, examples):
        """Fit power-off labels, balancing classes and retaining all raw guards separately."""
        examples = list(examples)
        if not examples:
            raise ValueError("No demonstrations.")
        for e in examples:
            if (e.get("powered", False) is not False or e.get("button", False) is not False
                    or not allowed(e.get("action"), e)):
                raise ValueError("Invalid lesson, power state or action distance.")
        batch = [encode(e) for e in examples]
        observations = {k: np.concatenate([row[k] for row in batch]) for k in _SENSES}
        labels = np.array([OUTPUTS[e["action"]] for e in examples])
        counts = Counter(e["action"] for e in examples)
        weights = np.array([len(batch) / (len(counts) * counts[e["action"]]) for e in examples])
        model = cls()
        # Check the actual continuing policy as well as independent training predictions.
        for epoch in range(1, 151):
            report = model.brain.lesson(observations, labels, weights=weights)
            if not report["qualified"] or not report["accepted"]:
                raise RuntimeError("Cadence refused a lesson.")
            if epoch % 10 or epoch < 50:
                continue
            if np.array_equal(model.brain.predict(observations), labels):
                matches = all(model.observe(row).choice == row["action"] for row in examples)
                model.reset()
                if matches:
                    return model
        raise RuntimeError("Training did not reproduce the demonstrations. Check for conflicts.")

    def reset(self):
        """Begin an independent stream, e.g. after a disconnect."""
        self.brain.reset()

    def observe(self, row):
        """Advance one stream. Suppress invalid, unsettled and mixed arm/drive answers."""
        try:
            observation = encode(row)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.reset()
            return Decision(None, None, False, str(exc))
        start = perf_counter()
        try:
            raw = self.brain.act(observation, greedy=True)
        except RuntimeError as exc:
            self.reset()
            return Decision(None, None, False, str(exc))
        info = self.brain.last_settlement or {}
        err, tol = info.get("max_residual"), info.get("tolerance")
        if (info.get("qualified") is not True or err is None or tol is None
                or not math.isfinite(tol) or not 0 <= err <= tol or tol <= 0
                or raw.shape != (1, 3) or not np.isin(raw, [0, 1]).all()):
            self.reset()
            return Decision(None, None, False, "Invalid or unqualified Cadence response.")
        slots = tuple(int(x) for x in raw[0])
        action = _CHOICE.get(slots)
        reason = "" if action else "Concurrent arm and wheel outputs refused."
        return Decision(action, slots, True, reason, info["steps"], float(err), float(tol),
                        round((perf_counter()-start)*1000, 3))

    def save(self, path):
        """Save Cadence's complete stream and weights for offline use."""
        return self.brain.save(path)

    @classmethod
    def load(cls, path):
        """Resume an offline stream. Attended runs always refit from their own records."""
        model = cls()
        loaded = Brain.load(path, backend="cpu")
        if (loaded.senses != model.brain.senses or tuple(loaded.learner.slot_sizes) != (2, 2, 2)
                or not loaded.learner.config.qualified):
            raise ValueError("Incompatible Cadence XRP checkpoint.")
        model.brain = loaded
        return model
