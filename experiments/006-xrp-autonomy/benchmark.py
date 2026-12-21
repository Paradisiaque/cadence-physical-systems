"""Optional CPU benchmark for autonomy.Policy, using synthetic observations only.

Run python -B experiments/006-xrp-autonomy/benchmark.py at the repository root.
Checkpoints exist only in a temporary directory. No hardware access is needed.
"""
from collections import defaultdict
from copy import deepcopy
from importlib.metadata import version
from importlib.util import find_spec
import json
from math import ceil
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from cadence import Brain, fused

from autonomy import Policy, TEMP, encode, nursery, simulate

# simulate() imports the synthetic body in experiment 004 at call time.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "004-xrp-mapping"))


def timed(samples, name, fn, *args, **kwargs):
    start = perf_counter_ns()
    result = fn(*args, **kwargs)
    samples[name].append((perf_counter_ns()-start)/1e6)
    return result


def describe(values):
    return dict(n=len(values), median=round(median(values), 4),
                p95=round(sorted(values)[ceil(.95*len(values))-1], 4), max=round(max(values), 4))


class TimedBrain:
    """Forward calls to one local brain, separating core and wrapper latency."""

    def __init__(self, brain, timings):
        self.core = brain
        self.timings = timings

    def __getattr__(self, name):
        return getattr(self.core, name)

    def act(self, *args, **kwargs):
        return timed(self.timings, "act", self.core.act, *args, **kwargs)

    def learn(self, *args, **kwargs):
        return timed(self.timings, "learn", self.core.learn, *args, **kwargs)


class Episode:
    def __init__(self, policy, folder, times, sizes):
        self.policy = deepcopy(policy)
        self.policy.brain = TimedBrain(self.policy.brain, times)
        self.folder, self.times, self.sizes = folder, times, sizes

    def propose(self, *args, **kwargs):
        return timed(self.times, "propose", self.policy.propose, *args, **kwargs)

    def feedback(self, *args, **kwargs):
        result = timed(self.times, "feedback", self.policy.feedback, *args, **kwargs)
        compute = self.times["propose"][-1] + self.times["feedback"][-1]
        self.times["compute"].append(compute)
        # Alternate order so neither mode always gets the first write.
        modes = ["compressed", "plain"]
        if len(self.times["compute"]) % 2 == 0:
            modes.reverse()
        for mode in modes:
            path = timed(self.times, f"save_{mode}", self.policy.brain.save,
                         self.folder/f"{mode}.npz", compressed=mode == "compressed")
            self.sizes[mode].append(path.stat().st_size)
            self.times[f"compute_and_{mode}"].append(compute + self.times[f"save_{mode}"][-1])
        if len(self.times["compute"]) == 1:
            check_pair(self.folder)
        return result


def check_pair(folder):
    """Check every serialized member and one sampled continuation after reload."""
    paths = [folder/f"{mode}.npz" for mode in ("compressed", "plain")]
    with ZipFile(paths[0]) as a, ZipFile(paths[1]) as b:
        if set(a.namelist()) != set(b.namelist()) or any(
            a.read(name) != b.read(name) for name in a.namelist()
        ):
            raise ValueError("NPZ members differ between modes")
    inputs = encode(nursery(11, 1)[0])
    brains = [Brain.load(path, backend="cpu") for path in paths]
    choices = [b.act(inputs, greedy=False, temperature=TEMP) for b in brains]
    np.testing.assert_array_equal(*choices)
    for brain in brains:
        brain.learn([.2], [False], inputs)
    np.testing.assert_array_equal(*(b.brain.weights for b in brains))


def benchmark():
    times, sizes = defaultdict(list), defaultdict(list)
    policy, fit = timed(times, "train", Policy.train)
    brain = policy.brain
    simulate(deepcopy(policy), 879, n=3)
    with TemporaryDirectory(prefix="cadence-timing-") as name:
        folder = Path(name)
        for seed in range(880, 884):
            simulate(Episode(policy, folder, times, sizes), seed, n=22)
        check_pair(folder)
        for i in range(12):
            for mode in (("plain","compressed") if i%2 else ("compressed","plain")):
                timed(times, f"load_{mode}", Brain.load, folder/f"{mode}.npz", backend="cpu")

    # Independent evaluation only. Batch predict has no sampled action or reward state.
    independent = encode(nursery(729, 160)[0])
    singles = [{key: x[i:i+1] for key, x in independent.items()} for i in range(160)]
    for _ in range(4):
        separate = timed(times, "predict_160_single", lambda: np.concatenate(
            [brain.predict(item) for item in singles]))
        together = timed(times, "predict_160_batch", brain.predict, independent)
        np.testing.assert_array_equal(separate, together)
    cfg = brain.learner.config
    return dict(
        platform=dict(os=platform.system(), architecture=platform.machine(),
                      python=platform.python_version(), numpy=np.__version__,
                      cadence_net=version("cadence-net"), backend=brain.brain.backend,
                      fused=fused.compiled(), numba=find_spec("numba") is not None,
                      scipy=find_spec("scipy") is not None),
        workload=dict(neurons=fit["neurons"], synapses=fit["synapses"], temperature=TEMP,
                      fast_settle=cfg.fast_settle, compiled_moment=cfg.compiled_moment,
                      qualified=cfg.qualified, tolerance=cfg.tolerance, seeds=list(range(880,884))),
        timings_ms={key: describe(samples) for key, samples in times.items()},
        checkpoint_bytes={key: describe(samples) for key, samples in sizes.items()},
    )


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
