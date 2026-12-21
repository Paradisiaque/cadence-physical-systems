"""Direct, offline Cadence traces for the full XRP viewer.

A frame is an independent greedy observation. A sequence preserves working
memory across its supplied rows only. Neither call opens USB, runs a driver,
trains the model or persists any state. Native settlement recording can add
overhead to the displayed observation time.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
from cadence import BrainState, record_settlements

from cadence_xrp import XRPBrain

_ROOT = Path(__file__).resolve().parent / "data" / "full" / "offline"
_PROFILES = ("stand", "floor", "demo")
_MAX_SAMPLES = 40


def _graph(brain):
    network = brain.connectome
    weights = brain.brain.weights
    if (network.n != 278 or len(weights) != 8176 or not np.isfinite(weights).all()
            or tuple(brain.learner.slot_sizes) != (2, 2, 2)):
        raise ValueError("Incompatible full XRP graph.")
    # Cadence also publishes 'motor/actions' as an alias for all motor cells.
    groups, start = [], 0
    for name, indices in sorted(network.populations.items(), key=lambda item: min(item[1])):
        if name == "motor/actions" and tuple(indices) == tuple(network.populations["motor"]):
            continue
        if tuple(indices) != tuple(range(start, start + len(indices))):
            raise ValueError("Overlapping or discontinuous XRP populations.")
        groups.append([name, start, len(indices)])
        start += len(indices)
    if start != network.n:
        raise ValueError("Incomplete XRP population map.")
    edges = [
        [int(i), int(j), float(w)]
        for i, j, w in zip(network.pre, network.post, weights, strict=True)
    ]
    return {"groups": groups, "edges": edges}


@lru_cache(maxsize=len(_PROFILES))
def _load(path, fingerprint):
    """A replaced checkpoint gets a new cache entry, even for the same profile."""
    model = XRPBrain.load(path)
    model.reset()
    graph = _graph(model.brain)
    graph["version"] = sha256(path.read_bytes()).hexdigest()
    return model, graph, Lock()


def _profile(profile):
    if type(profile) is not str or profile not in _PROFILES:
        raise ValueError("Expected stand, floor or demo.")
    path = _ROOT / profile / "brain.npz"
    stat = path.stat()
    return _load(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def topology(profile: str) -> dict:
    """Current effective weights in directed connectome order, with unique groups."""
    _, graph, _ = _profile(profile)
    return {"version": graph["version"], **{key: [row.copy() for row in graph[key]]
                                           for key in ("edges","groups")}}


def _sample_indices(steps):
    if steps < _MAX_SAMPLES:
        return np.arange(steps + 1)
    # Keep early signal propagation, then sample the slower approach to the fixed point.
    return np.r_[0:6, np.linspace(6, steps, _MAX_SAMPLES - 6, dtype=int)]


def _capture(model, profile, row, position):
    records = []
    with record_settlements(records.append, label="xrp-viewer"):
        answer = model.observe(row)
    if not answer.qualified or answer.slots is None:
        raise ValueError(answer.reason or "No qualified XRP observation.")

    brain = model.brain
    report = brain.last_settlement
    solver = brain.brain
    final = brain.basal_ganglia.state
    if (not records or final is None or report["operation"] != "act"
            or sum(r.steps for r in records) != answer.steps):
        raise ValueError("The recording does not cover the actual greedy action.")

    drive = records[0].drive
    if drive.shape != (1, brain.connectome.n) or not np.isfinite(drive).all():
        raise ValueError("Invalid XRP input drive.")
    for i, record in enumerate(records):
        if (record.nudge is not None or not np.all(record.mask == 1)
                or not np.array_equal(record.drive, drive)
                or not np.array_equal(record.bias, solver.bias)
                or not np.array_equal(record.weights, solver.weights)):
            raise ValueError("Unexpected intervention or model change during the observation.")
        if i and not np.array_equal(record.activation[0], records[i - 1].activation[-1]):
            raise ValueError("Discontinuous XRP recording.")

    # Each chunk contains its initial state, including any zero-step launches
    # at damping boundaries. Keep the initial state only once. Never rebuild a
    # damped solve from fixed-step dynamics or synthesize intermediate activity.
    sweeps = _sample_indices(answer.steps)
    def sampled(field):
        parts = [getattr(records[0], field)[:1, 0]]
        parts.extend(getattr(r, field)[1:, 0] for r in records if r.steps)
        return np.concatenate(parts)[sweeps]

    state = BrainState(v=sampled("potential"), activation=sampled("activation"),
                       adaptation=sampled("adaptation"), steps=0)
    residuals = solver.residual(np.repeat(drive, len(sweeps), axis=0), state)
    motors = state.activation[-1, brain.motor_index].reshape(3, 2)
    if (not np.isfinite(state.activation).all() or not np.isfinite(residuals).all()
            or not np.array_equal(state.activation[-1], final.activation[0])
            or not np.array_equal(state.v[-1], final.v[0])
            or not np.array_equal(state.adaptation[-1], final.adaptation[0])
            or not np.isclose(residuals[-1], answer.residual, rtol=1e-10, atol=1e-14)
            or tuple(np.argmax(motors, axis=1)) != answer.slots):
        raise ValueError("Recorded endpoint differs from the actual XRP decision.")

    return {
        "profile": profile,
        "mode": "independent" if position is None else "continuing",
        "independent": position is None,
        "stream_index": position,
        "trace_source": "cadence.record_settlements",
        "drive": drive[0].tolist(),
        "states": state.activation.tolist(),
        "residuals": residuals.tolist(),
        "sweeps": sweeps.tolist(),
        "steps": int(answer.steps),
        "budget": int(report["budget"]),
        "damping_halvings": int(report["damping_halvings"]),
        "rescue_steps": int(report.get("rescue_steps", 0)),
        "choice": answer.choice,
        "slots": list(answer.slots),
        "qualified": answer.qualified,
        "reason": answer.reason,
        "settle_ms": answer.settle_ms,
        "residual": answer.residual,
        "tolerance": answer.tolerance,
    }


def _run(profile, rows, independent):
    model, graph, lock = _profile(profile)
    with lock:
        model.reset()
        try:
            return [dict(_capture(model, profile, row, None if independent else i),
                         version=graph["version"])
                    for i, row in enumerate(rows)]
        finally:
            model.reset()


def frame(profile: str, row: dict) -> dict:
    """One reset observation. Invalid or unqualified observations raise ValueError."""
    return _run(profile, [row], True)[0]


def checkpoint_frame(path, version, row):
    """Capture an isolated stand checkpoint without changing the shared live models."""
    if sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("Unexpected checkpoint digest.")
    model = XRPBrain.load(path)
    model.reset()
    graph = dict(_graph(model.brain), version=version)
    result = dict(_capture(model, "stand", row, None), version=version)
    if sha256(path.read_bytes()).hexdigest() != version:
        raise ValueError("Checkpoint changed during capture.")
    return graph, result


def sequence(profile: str, rows) -> list[dict]:
    """Greedy observations with genuine memory, reset at the stream boundaries."""
    return _run(profile, rows, False)
