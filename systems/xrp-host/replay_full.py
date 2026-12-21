"""Reconstruct the native Cadence lessons from logged measurements, offline."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from balance import _proposal, _require, _steps, _verified, target
from cadence_xrp import XRPBrain
from cadence_xrp.wheel_effort import teach_effort
from full_learning import _base, _checks, _cue, _history, _root
from pilot import DATA, Pilot
from wheel_learning import _digest


def replay(pilot):
    parent = _base(pilot)
    history = _history(pilot)
    log = _steps(pilot)
    _require(history, "No recorded full-network updates.")
    for n,record in enumerate(history,1):
        candidate = _root(pilot)/f"run-{n:06d}"/"candidate.npz"
        step = record["step"]
        _verified(pilot,step)
        _require(_digest(parent) == record["parent_sha256"]
                 and _digest(candidate) == record["sha256"] and log.count(step) == 1,
                 "Checkpoint or logged pulse mismatch.")
        model = XRPBrain.load(parent)
        old = model.brain.brain.weights.copy()
        counts, trim = step["delta_encoder_counts"], step.get("trim",0)
        lesson = teach_effort(model, _cue(step), target(counts,trim))
        updated = lesson["after"]
        for key in ("before","after"):
            for field in ("choice","slots","trim","residual","margins"):
                _require(lesson[key][field] == record[key][field], "Inconsistent "+field)
        _require(lesson["targets"] == record["targets"] and record["epochs"] == lesson["epochs"]
                 and record["next"] == _proposal(counts,trim,updated["trim"]),
                 "Different teacher or proposal.")
        with TemporaryDirectory() as tmp:
            rebuilt = Path(tmp)/"rebuilt.npz"
            model.save(rebuilt)
            with np.load(rebuilt) as a, np.load(candidate) as b:
                _require(set(a.files) == set(b.files), "Checkpoint schema changed.")
                for name in a.files:
                    _require(np.array_equal(a[name], b[name]), "Checkpoint mismatch in "+name)
        delta = model.brain.brain.weights - old
        _require(np.count_nonzero(delta) == record["changed"]
                 and np.count_nonzero(delta > 0) == record["increased"]
                 and np.count_nonzero(delta < 0) == record["decreased"]
                 and _checks(pilot,model) == record["checks"], "Changes or retained decisions differ.")
        parent = candidate
    return history


if __name__ == "__main__":
    for record in replay(Pilot(DATA/"stand")):
        print(record["id"], "reproduced", record["step"]["delta_encoder_counts"],
              "effort", record["effort"], "next", record["next"],
              "changed", record["changed"])
