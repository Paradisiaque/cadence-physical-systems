"""Refit the accepted simulation on CPU and return fresh, verified Cadence models.

Run python -B verify_transfer.py from this directory. Only published JSON inputs
are read. No checkpoint from another machine or device connection is needed.
"""
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import sim_transfer as sim


ARCHIVE = Path(__file__).resolve().parent / "transfer"


def _read(name):
    return json.loads((ARCHIVE / f"{name}.json").read_text(encoding="utf-8"))


def _match(recorded, replayed, key):
    """Check structure and discrete fields exactly, allowing numeric roundoff."""
    if type(recorded) is type(replayed):
        if isinstance(recorded, dict) and recorded.keys() == replayed.keys():
            for field in recorded:
                _match(recorded[field], replayed[field], f"{key}.{field}")
            return
        if isinstance(recorded, list) and len(recorded) == len(replayed):
            for i, item in enumerate(recorded):
                _match(item, replayed[i], f"{key}[{i}]")
            return
        if isinstance(recorded, float):
            if (math.isfinite(recorded)
                    and math.isclose(recorded, replayed, rel_tol=1e-7, abs_tol=1e-8)):
                return
        elif recorded == replayed:
            return
    raise ValueError(f"Simulation mismatch at {key}")


def _report(name):
    report = _read(name)
    # These are identifiers for the original, unpublished NPZ files. Refitting
    # on another CPU need not yield byte-identical files or floating-point weights.
    hashes = report.pop("files", {})
    if (set(hashes) != {"steering.npz", "yaw.npz"}
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())):
        raise ValueError(f"Invalid archived checkpoint identifiers in {name}")
    return report


def _state(model, yaw):
    return tuple((sim._digest(brain), brain.learner.updates)
                 for brain in (model.brain, yaw._brain, yaw._frozen))


def _reload(model, yaw):
    """Exercise the transfer through temporary checkpoints within this replay."""
    with TemporaryDirectory(prefix="xrp-sim-transfer-") as folder:
        root = Path(folder)
        model.save(root / "steering.npz")
        yaw.save(root / "yaw.npz")
        steering = sim.Steering.load(root / "steering.npz")
        forecast = sim.load_yaw(steering, root / "yaw.npz")
    if _state(model, yaw) != _state(steering, forecast):
        raise ValueError("Save and reload changed the fitted weights or update counts")
    return steering, forecast


def fit_verified():
    """Return (Steering, YawStudy) after checking every v2 simulated decision.

    The two returned models are at the start of a new session. No held-out
    outcome enters a lesson, and no earlier prediction is awaiting feedback.
    """
    report, rejected = _report("report"), _report("rejected")
    if (rejected["passed"] is not False or rejected["grid_correct"] != 640
            or rejected["grid_total"] != 650 or set(sim.TRAIN) & set(sim.TEST)
            or set(rejected["test_seeds"]) & set(sim.TEST)):
        raise ValueError("Expected a rejected earlier grid and separate evaluation seeds")
    model, yaw, training, count = sim.fit()
    _match(_read("training"), training, "training")
    model, yaw = _reload(model, yaw)
    before = _state(model, yaw)
    stats, trials = sim.evaluate(model, yaw)
    if before != _state(model, yaw) or yaw._pending is not None or yaw._previous is not None:
        raise ValueError("Held-out evaluation changed a learner or retained feedback")
    _match(_read("held-out"), trials, "held-out")
    stats.update(training_seeds=list(sim.TRAIN), demonstrations=sum(map(len, training)),
                 yaw_lessons=count, steering_updates=model.brain.learner.updates, simulated=True)
    _match(report, stats, "report")
    if not stats["passed"]:
        raise ValueError("Simulator transfer criteria failed")
    model.reset()
    yaw._brain.reset()
    yaw._frozen.reset()
    return model, yaw


if __name__ == "__main__":
    fit_verified()
    print("Verified the v2 simulation on CPU. No physical measurements were evaluated.")
    print(json.dumps(_report("report"), indent=2, allow_nan=False))
