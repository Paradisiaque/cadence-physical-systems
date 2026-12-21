"""Paired offline probes of the unchanged 006 policy. Only --generate writes JSON."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from autonomy import ACTIONS, TEMP, Policy, encode, nursery, simulate

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "comparison.json"
sys.path.insert(0, str(HERE.parent / "004-xrp-mapping"))
from verify_transfer import _match  # same cross-platform tolerance as experiment 004


def scores(policy, inputs, truth):
    """Independent greedy predictions and one seeded batch at each temperature."""
    greedy = policy.brain.predict(inputs)
    confusion = np.zeros((4, 4), int)
    np.add.at(confusion, (truth, greedy), 1)
    turns = np.isin(truth, [1, 2])
    stop = truth == ACTIONS.index("stop")
    samples = []
    for temperature in (TEMP, .20, .10):
        brain = deepcopy(policy.brain)  # pair the RNG and leave no reward pending on the original
        chosen = brain.act(inputs, greedy=False, temperature=temperature)
        actor = brain.basal_ganglia
        prob = actor.probabilities(actor.state, temperature=temperature)
        mass = prob[np.arange(len(truth)), truth]
        samples.append(dict(temperature=temperature, correct=int(sum(chosen == truth)),
                            stops=int(sum(chosen[stop] == truth[stop])),
                            mean_target_probability=float(mass.mean()),
                            mean_stop_probability_on_stops=float(mass[stop].mean())))
    return dict(greedy=int(sum(greedy == truth)), greedy_turns=int(sum(greedy[turns] == truth[turns])),
                confusion=confusion.tolist(), sampled=samples)


def corrections(policy, inputs, truth):
    """Diagnostic only. Never reuse a brain that has been taught evaluation labels."""
    brain = deepcopy(policy.brain).retune(learning_surprise=True)
    old = brain.brain.weights.copy()
    report = brain.lesson(inputs, truth)
    if not report["qualified"] or not report["accepted"]:
        raise ValueError("Unqualified diagnostic lesson")
    agreed = int(report["agreed_presentations"])
    return dict(agreed=agreed, disagreements=len(truth)-agreed,
                weights_changed=not np.array_equal(old, brain.brain.weights))


def episode(policy, eta, seed, inputs, truth):
    candidate = deepcopy(policy)
    candidate.brain.retune(actor_eta=eta, actor_eta_bias=eta/10)
    log = simulate(candidate, seed, n=22)
    candidate.brain.reset()
    after = candidate.brain.predict(inputs)
    stop = truth == ACTIONS.index("stop")
    delta = candidate.brain.brain.weights-policy.brain.brain.weights
    return dict(seed=seed, decisions=len(log), reward=sum(d["reward"] for d in log),
                holds=sum(d["reason"] == "hold" for d in log),
                retained_correct=int(sum(after == truth)), retained_stops=int(sum(after[stop] == truth[stop])),
                weight_l2_change=float(np.linalg.norm(delta)))


def compare():
    policy, _ = Policy.train()
    rows, truth = nursery(729, 160)
    # Keep every other input and label fixed. Reconstruct the four predictions
    # from the same initial effect estimates as Policy.features at deployment.
    tied = [row[:5] + (row[2] + policy.effects).tolist() for row in rows]
    teacher = encode(rows)
    probes = {}
    for name, inputs in (("teacher", teacher), ("initial_effects", encode(tied))):
        probes[name] = scores(policy, inputs, truth)
        probes[name]["surprise"] = corrections(policy, inputs, truth)
    learner = policy.brain.learner.config
    actor = policy.brain.basal_ganglia.config
    rates = [dict(eta=eta, eta_bias=eta/10,
                  episodes=[episode(policy, eta, seed, teacher, truth) for seed in range(880, 886)])
             for eta in (actor.eta, .001, .0001, 0.)]
    return dict(evaluation_seed=729, actions=list(ACTIONS), counts=np.bincount(truth).tolist(),
                initial_effects=policy.effects.tolist(), supervised=[learner.eta, learner.eta_bias],
                actor=[actor.eta, actor.eta_bias], probes=probes, actor_sweep=rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Replace comparison.json")
    generate = parser.parse_args().generate
    result = compare()
    if generate:
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print("Generated comparison.json")
    else:
        _match(json.loads(OUTPUT.read_text(encoding="utf-8")), result, "comparison")
        print("Verified comparison.json")


if __name__ == "__main__":
    main()
