"""Reproducible, hardware-free checks. No imports from the USB or trial modules."""
from dataclasses import asdict
import json
from pathlib import Path

from .network import OUTPUTS, XRPBrain


def _summary(model):
    graph = model.brain.connectome
    return dict(neurons=graph.n, directed_synapses=len(graph.pre),
                slots=list(model.brain.learner.slots), lessons=model.brain.learner.updates)


def demo():
    """Exercise a sequence of synthetic poses with simulated command responses."""
    poses = [(.1, .1, 40), (.85, .85, 40), (.85, .1, 40), (.1, .85, 40), (.85, .85, 20)]
    examples = [
        dict(left=x, right=y, cm=cm, action=action, imu=[0, 0, 1, 0, 0, 0],
             delta_encoder_counts=[0, 0])
        for action, (x, y, cm) in zip(OUTPUTS, poses, strict=True)
    ]
    model = XRPBrain.fit(examples)
    results = []
    feedback = {}
    for example in examples:
        decision = model.observe(dict(example, **feedback))
        results.append(dict(expected=example["action"], **asdict(decision)))
        if decision.choice != example["action"]:
            raise RuntimeError(f"Synthetic sequence failed at {example['action']}.")
        left, right, signal = decision.slots
        feedback = dict(previous=decision.choice, commanded_degrees=90 if signal else None,
                        delta_encoder_counts=[30*left, 30*right])
    model.reset()
    return model, dict(source="Synthetic demonstration replay", **_summary(model), results=results)


def replay(profile):
    """Train only on the profile's lessons and check separate stationary recordings."""
    profile = Path(profile)
    examples = json.loads((profile/"lessons.json").read_text())
    model = XRPBrain.fit(examples)
    summary = dict(source=str(profile), **_summary(model), checks={})
    for action in ("stop", "forward"):
        path = profile/"motion-prep"/f"verified-{action}.json"
        recording = json.loads(path.read_text())
        rows = recording["readings"]
        if not rows or recording["action"] != action or recording["frames"] != len(rows):
            raise ValueError(f"Invalid recording {path}.")
        model.reset()
        decisions = []
        for row in rows:
            if (row["powered"] is not False or row["button"] is not False
                    or any(e.get("time") == row["time"] for e in examples)):
                raise ValueError("Expected separate power-off recordings.")
            decisions.append(model.observe(row))
        summary["checks"][action] = dict(
            frames=len(rows), qualified=sum(d.qualified for d in decisions),
            matched=sum(d.choice == action for d in decisions),
        )
    model.reset()
    return model, summary
