"""Exploratory offline correction of policy-reached observations, one fixed pass.

Use the public 006 policy and its simulated 004 body. No checkpoint or data I/O.
Run with python -B nursery_recovery.py. Only stdout receives the results.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from cadence.learning import LearningPhaseError

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
sys.path[:0] = [str(EXPERIMENTS / name) for name in ("006-xrp-autonomy", "004-xrp-mapping")]
from autonomy import ACTIONS, Policy, encode, nursery, simulate

TRAIN = range(1000, 1012)
TEST = range(1100, 1112)
BATCH = 16
STEPS = 22


class Recorder(Policy):
    def __init__(self, brain):
        super().__init__(brain)
        self.reached = []

    def propose(self, rows, origin):
        self.reached.append(self.features(rows, origin))
        return super().propose(rows, origin)


class Trial(Policy):
    """Preserve the completed prefix if a later decision or outcome cannot settle."""
    def __init__(self, brain):
        super().__init__(brain)
        self.completed = []

    def feedback(self, event, origin, done=False):
        update = super().feedback(event, origin, done)
        self.completed.append((event["reason"], update["reward"]))
        return update


def teacher(features):
    # Only the three-poll minimum and relative yaw. Stop takes precedence.
    cm, yaw = features[2:4]
    if cm <= 42:
        return "stop"
    if yaw > 12:
        return "right"
    if yaw < -12:
        return "left"
    if cm >= 53:
        return "forward"
    return None


def correct(base):
    reached = []
    for seed in TRAIN:
        recorder = Recorder(deepcopy(base.brain))
        episode = simulate(recorder, seed, STEPS)
        if len(episode) != len(recorder.reached):
            raise ValueError("Mismatched training observations")
        reached.extend(recorder.reached)
    labeled = [(features, teacher(features)) for features in reached]
    examples = [(features, action) for features, action in labeled if action is not None]
    rng = np.random.default_rng(1000)
    rng.shuffle(examples)
    policy = deepcopy(base)
    brain = policy.brain.retune(learning_surprise=True)
    agreed = 0
    for index in range(0, len(examples), BATCH):
        rows, labels = zip(*examples[index:index+BATCH])
        result = brain.lesson(encode(rows), np.array([ACTIONS.index(a) for a in labels]))
        if not result["accepted"] or not result["qualified"]:
            raise ValueError("Correction did not qualify")
        agreed += int(result["agreed_presentations"])
    brain.reset()
    brain.retune(learning_surprise=False)
    return policy, dict(reached=len(reached), skipped=len(reached)-len(examples),
                        labels=dict(Counter(a for _, a in examples)), agreed=agreed,
                        taught=len(examples)-agreed,
                        changed_weights=int(np.count_nonzero(brain.brain.weights != base.brain.brain.weights)))


def evaluate(policy):
    rows, truth = nursery(729, 160)
    x = encode(rows)
    stop = truth == ACTIONS.index("stop")

    def retained(brain):
        predicted = brain.predict(x)
        return dict(correct=int(np.sum(predicted == truth)),
                    stops=int(np.sum(predicted[stop] == truth[stop])))

    episodes = []
    for seed in TEST:
        trial = Trial(deepcopy(policy.brain))
        failure = None
        try:
            simulate(trial, seed, STEPS)
        except LearningPhaseError as exc:
            failure = str(exc)
        log = trial.completed
        trial.brain.reset()
        episodes.append(dict(seed=seed, decisions=len(log), reward=sum(r for _, r in log),
                             holds=sum(reason == "hold" for reason, _ in log),
                             failure=failure, **retained(trial.brain)))
    return dict(before=retained(policy.brain), episodes=episodes)


def main():
    base, _ = Policy.train()
    # Identical conservative actor rates for collection and both evaluation arms.
    # Keep 006's existing supervised rates at 1e-4 and 1e-5.
    base.brain.retune(actor_eta=.001, actor_eta_bias=.0001)
    candidate, lessons = correct(base)
    arms = dict(baseline=evaluate(base), candidate=evaluate(candidate))
    complete = [i for i in range(len(TEST)) if all(
        arm["episodes"][i]["decisions"] == STEPS and arm["episodes"][i]["failure"] is None
        for arm in arms.values())]
    for arm in arms.values():
        arm["paired_totals"] = {key: sum(arm["episodes"][i][key] for i in complete)
                                for key in ("decisions", "holds", "reward", "correct", "stops")}
    print(json.dumps(dict(training=lessons, paired_seeds=[TEST[i] for i in complete], **arms),
                     allow_nan=False))


if __name__ == "__main__":
    main()
