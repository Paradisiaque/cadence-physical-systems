"""Read-only replay of a qualified, independent XRP Cadence prediction.

The navigation pilot's decision and its timing come from predict() before this
observer runs. Replay uses Cadence's own CPU solver and residual function. It
samples every sweep, including rest. The actual qualification check occurs at
Cadence's chunk boundary, so crossing tolerance in this finer trace is not a
new decision. No warm, damped, rescue or refused solve is approximated here.
"""

import math

import numpy as np

from pilot import ACTIONS, ENCODER, KEYS, features, valid


def _groups(brain):
    groups = []
    start = 0
    for name in ("sensory", "association", "prefrontal", "motor"):
        indices = getattr(brain, name + "_index")
        count = len(indices)
        if not np.array_equal(indices, np.arange(start, start + count)):
            raise ValueError("Unexpected Cadence population order.")
        groups.append([name, start, count])
        start += count
    if (start != brain.connectome.n or groups[0][2] != ENCODER.inputs
            or groups[-1][2] != len(ACTIONS)):
        raise ValueError("The graph does not match this pilot's input and action layout.")
    return groups


def graph(brain):
    """Export each directed synapse with its current signed effective weight."""
    c = brain.connectome
    weights = brain.brain.weights
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite synaptic weights.")
    return {
        "groups": _groups(brain),
        "edges": [
            [int(src), int(dest), float(w)]
            for src, dest, w in zip(c.pre, c.post, weights, strict=True)
        ],
    }


def trace(brain, row, decision):
    """Replay a pilot.evaluate result. Return JSON-ready data or raise ValueError.

    states[t][j] is Cadence's signed activation for neuron j after t sweeps.
    residuals[t] is the graph's equation residual at that same state. The
    caller must keep the observation, model version and decision together.
    """
    if not all(k in row for k in KEYS) or not valid(row):
        raise ValueError("Invalid sensor frame.")
    return trace_encoded(brain, ENCODER(features(row)), decision, ACTIONS)


def trace_encoded(brain, encoded, decision, labels):
    """Verify an independent prediction with the model's actual cue and motor labels."""
    _groups(brain)
    solver, cfg = brain.brain, brain.learner.config
    if solver.backend != "cpu" or not cfg.qualified or cfg.fast_settle:
        raise ValueError("Expected a qualified CPU navigation model.")
    steps, residual = decision.get("steps"), decision.get("residual")
    if (decision.get("qualified") is not True or decision.get("choice") not in labels
            or type(steps) is not int or not 0 <= steps <= cfg.free_steps
            or decision.get("budget") != cfg.free_steps
            or decision.get("tolerance") != cfg.tolerance
            or type(residual) not in (int, float)
            or not 0 <= residual <= cfg.tolerance):
        raise ValueError("No qualified independent decision for this trace.")

    drive = brain.stimulus(encoded, memory=False)
    # Verify the original stopping point, including the solver's chunk size.
    # This also detects a damped solve, whose trajectory is different.
    phase = solver.equilibrate(drive, budget=cfg.free_steps,
                               tolerance=cfg.tolerance, damping=cfg.damping)
    if (not phase.qualified[0] or phase.damping_halvings or phase.steps != steps
            or not math.isclose(float(phase.residual[0]), residual, rel_tol=1e-10)):
        raise ValueError("Cadence replay could not verify the supplied settlement.")

    activations = np.empty((steps + 1, brain.connectome.n))
    errors = np.empty(steps + 1)
    state = solver.settle_batch(drive, steps=0)
    for t in range(steps + 1):
        if t:
            state = solver.settle_batch(drive, steps=1, state=state)
        activations[t] = state.activation[0]
        errors[t] = solver.residual(drive, state)[0]

    motor = activations[-1, brain.motor_index]
    if (not np.isfinite(activations).all() or not np.isfinite(errors).all()
            or not np.allclose(activations[-1], phase.state.activation[0], rtol=1e-12, atol=1e-14)
            or not math.isclose(float(errors[-1]), residual, rel_tol=1e-10)
            or labels[int(np.argmax(motor))] != decision["choice"]):
        raise ValueError("Cadence sweep replay diverged from the recorded decision.")
    return {
        "states": activations.tolist(),
        "residuals": errors.tolist(),
        "sweeps": list(range(steps + 1)),
    }
