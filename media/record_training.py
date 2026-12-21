"""Record the real 007 nursery with synthetic inputs. Run with --generate to write training.json."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "experiments/007-xrp-spatial"
sys.dont_write_bytecode = True
sys.path[:0] = [str(STUDY), str(HERE.parent / "vendor/cadence-net/src")]
import spatial_nursery as nursery
from cadence_xrp.spatial import ACTIONS, SpatialBrain, encode, weights


class LessonRecorder(SpatialBrain):
    """Capture the sensor history that generated each initial lesson."""

    def __init__(self):
        self.snapshots = {}
        super().__init__()

    def reset(self):
        super().reset()
        self.history = []

    def observe(self, row, **kwargs):
        f = super().observe(row, **kwargs)
        if self.snapshots is not None:
            self.history.append(dict(heading_deg=self.heading, cm=row["cm"]))
            self.snapshots[id(f)] = dict(cm=row["cm"], history=self.history.copy(),
                                         hits=self.hits().tolist(), blank_moments=0)
        return f


def record():
    teacher = []
    checkpoints = []
    original_glance, original_instruct = nursery.glance, nursery.instruct
    fixed = cleared = labels = previous = None

    def glance(p, side, angle, distance, front, floor, blank, forget=False):
        f = original_glance(p, side, angle, distance, front, floor, blank, forget)
        p.snapshots[id(f)]["blank_moments"] = blank
        return f

    def sample(p):
        nonlocal previous
        b = p.brain
        current = b.brain.weights.copy()
        count = 0 if previous is None else int(np.count_nonzero(current != previous))
        previous = current
        out = b.predict(fixed)
        if not b.last_settlement["qualified"]:
            raise ValueError("Unsettled lesson readout")
        blank = b.predict(cleared)
        if not b.last_settlement["qualified"]:
            raise ValueError("Unsettled memory ablation")
        checkpoints.append(dict(
            update=b.learner.updates, correct=int(sum(out == labels)), total=len(labels),
            weights=weights(b), changed_weights=count,
            predictions=[ACTIONS[i] for i in out], no_history=[ACTIONS[i] for i in blank],
        ))

    def instruct(p, pairs, epochs):
        nonlocal fixed, cleared, labels
        if not teacher:
            for i, (f, action) in enumerate(pairs):
                teacher.append(dict(index=i, action=action, features=f, sectors=f[5:],
                                    **p.snapshots[id(f)]))
            p.snapshots = None
            fixed = encode([f for f, _ in pairs])
            cleared = encode([f[:5]+[0.]*8 for f, _ in pairs])
            labels = np.array([ACTIONS.index(action) for _, action in pairs])
            sample(p)
        # The original lesson function is unchanged. Each additional read is a
        # memory-independent prediction, with no updates or label feedback.
        left = epochs
        while left:
            n = min(left, 1 if p.brain.learner.updates < 12 else 6)
            score = original_instruct(p, pairs, n)
            sample(p)
            left -= n
        return score

    with patch.object(nursery, "SpatialBrain", LessonRecorder), patch.object(
            nursery, "glance", glance), patch.object(nursery, "instruct", instruct):
        policy, training = nursery.train()

    training.update(neurons=policy.brain.describe()["layout"]["neurons"],
                    synapses=len(policy.brain.brain.weights), map_cells=list(policy.brain.space.cells),
                    updates=policy.brain.learner.updates)
    archived = json.loads((STUDY/"report.json").read_text(encoding="utf-8"))["training"]
    if training != archived or checkpoints[-1]["weights"] != archived["weights"]:
        raise ValueError("The recorded training or final weights differ from the 007 archive")

    # Choose a counterexample to the initial policy. A matched mirrored sweep
    # holds current inputs fixed. Blanking the eight sector values changes the
    # trained choice, and the two blanked cases are identical.
    first, last = checkpoints[0], checkpoints[-1]
    candidates = []
    for i, a in enumerate(teacher):
        j = i+1
        if j >= len(teacher):
            continue
        b = teacher[j]
        if (a["action"] != "right" or b["action"] != "left"
                or a["features"][:5] != b["features"][:5]
                or a["sectors"][:4] != b["sectors"][4:] or not any(a["sectors"][:4])):
            continue
        if [last["predictions"][k] for k in (i,j)] != ["right","left"]:
            continue
        for actual, mirror in ((i,j),(j,i)):
            target = teacher[actual]["action"]
            if first["predictions"][actual] != target and last["no_history"][actual] != target:
                candidates.append((actual, mirror))
    if not candidates:
        raise ValueError("No learned opposing pair found")
    i, j = max(candidates, key=lambda pair: max(teacher[pair[0]]["sectors"]))
    for c in checkpoints:
        c.update(example=c["predictions"][i], mirror=c["predictions"][j],
                 cleared=c["no_history"][i])
        del c["no_history"]
    return dict(
        source="Experiment 007 · synthetic teacher demonstrations",
        units="Centimeters and clockwise heading in degrees from the initial forward direction",
        scoring="Agreement on the original 214 training labels, including after replay. No held-out scores.",
        changes="Changed synaptic weights since the previous recorded checkpoint",
        history="Sensor observations only. blank_moments counts additional map updates before the last reading.",
        cleared="Counterfactual prediction with the eight sector inputs zeroed",
        teacher=teacher, teacher_counts=dict(Counter(x["action"] for x in teacher)),
        checkpoints=checkpoints, example_index=i, mirror_index=j, training=training,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    data = record()
    path = HERE/"training.json"
    if args.generate:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                        encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != data:
        raise ValueError("Recorded training differs from training.json")
    print(len(data["checkpoints"]), "checkpoints. Final weights", data["training"]["weights"])


if __name__ == "__main__":
    main()
