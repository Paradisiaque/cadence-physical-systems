"""Experiment 007. Refit, validate against unseen synthetic scenes and replay old telemetry."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from cadence_xrp.spatial import SpatialBrain, weights, ACTIONS
from spatial_nursery import train, simulate, recall, glance
from spatial_shadow import evaluate
from spatial_view import render

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]/"experiments"/"007-xrp-spatial"s[2] / "experiments" / "007-xrp-spatial"
SEEDS = range(8100,8116)
PULSE_SEEDS = range(8200,8208)


def stop_probe(p):
    rng = Random(8107)
    votes = Counter()
    for j in range(96):
        glance(p,rng.choice((-1,1)),rng.uniform(23,135),rng.uniform(24,72),
               None if j%3==0 else rng.uniform(15,40),
               (rng.uniform(.49,.59),rng.uniform(.54,.64)),12)
        votes[p.decide()] += 1
    return dict(votes)


def summarize(rows):
    return dict(rooms=len(rows),decisions=sum(r["decisions"] for r in rows),
                collisions=sum(r["collision"] for r in rows),
                min_gap_cm=min(r["min_gap_cm"] for r in rows),
                travel_m=round(sum(r["distance_cm"] for r in rows)/100,3),
                visited_cells=sum(r["visited"] for r in rows),
                rooms_stopped=sum("stop" in r["actions"] for r in rows),
                near_nonstop=sum(r["near_nonstop"] for r in rows),
                refusals=sum(r["refusals"] for r in rows),
                outside=sum(r["outside"] for r in rows),
                actions={a:sum(r["actions"].get(a,0) for r in rows) for a in ACTIONS})


def assess(policy,trace):
    before = weights(policy.brain)
    probes = recall(policy,seed=8106,tests=48)
    stops = stop_probe(policy)
    print("Controlled memory and stopping probes",probes,stops,flush=True)
    records, totals, demo = {},{},None
    for name,seeds,options in (("remembered",SEEDS,{}),("current_only",SEEDS,dict(forget=True)),
                               ("distance_rule",SEEDS,dict(rule=True)),
                               ("one_pulse",PULSE_SEEDS,dict(pulses=1,horizon=240))):
        rows = []
        for seed in seeds:
            record = name=="remembered" and seed==SEEDS.start
            stats,frames = simulate(policy,seed,record=record,**options)
            rows.append(stats)
            if record:
                demo = frames
        records[name] = rows
        totals[name] = summarize(rows)
        print(name,totals[name],flush=True)
    shadow = evaluate(policy,trace)
    policy.reset()
    if weights(policy.brain)!=before or policy.brain.space.observation().any():
        raise ValueError("Evaluation contaminated the transfer state")
    return dict(recall=probes,stop_cases=stops,summary=totals,rooms=records),shadow,demo


def experiment(out,recording,checkpoint):
    trained,info = train()
    layout = trained.brain.describe()["layout"]
    info.update(neurons=layout["neurons"],synapses=layout["synapses"],
                map_cells=list(trained.brain.space.cells),updates=trained.brain.learner.updates)
    print("Nursery",info,flush=True)
    trained.save_for_transfer(checkpoint)
    policy = SpatialBrain.load(checkpoint)
    if weights(policy.brain)!=info["weights"]:
        raise ValueError("Saved policy changed")
    results,shadow,example = assess(policy,json.loads(recording.read_text()))
    out.mkdir(parents=True,exist_ok=True)
    for name,payload in (("report",dict(training=info,**results)),("shadow",shadow)):
        (out/(name+".json")).write_text(json.dumps(payload,allow_nan=False,indent=2)+"\n")
    (out/"trajectory.json").write_text(json.dumps(example,allow_nan=False,separators=(",",":"))+"\n")
    (out/"replay.html").write_text(render(example))


def check_tree(folder):
    expected = json.loads((folder/"manifest.json").read_text())
    for name,key in expected.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=key:
            raise ValueError("Changed experiment file "+name)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,help="Write a fresh offline run to an empty folder")
    parser.add_argument("--recording",type=Path,default=ARCHIVE.parent/"006-xrp-autonomy/trace.json")
    parser.add_argument("--strict",action="store_true",help="Require byte-identical policy weights")
    options = parser.parse_args()
    with TemporaryDirectory() as tmp:
        out = options.output or Path(tmp)
        if options.output:
            out.mkdir(parents=True,exist_ok=True)
            if any(out.iterdir()):
                raise ValueError("Choose an empty directory to preserve earlier runs")
        else:
            check_tree(ARCHIVE)
        experiment(out,options.recording,out/"candidate.npz")
        if not options.output:
            for name in ("report.json","trajectory.json","shadow.json"):
                actual = json.loads((out/name).read_text())
                expected = json.loads((ARCHIVE/name).read_text())
                if name=="report.json" and not options.strict:
                    for rec in (actual,expected):
                        del rec["training"]["weights"]
                _match(expected,actual,name)
            if render(json.loads((ARCHIVE/"trajectory.json").read_text()))!=(ARCHIVE/"replay.html").read_text():
                raise ValueError("Replay differs")
            print("Spatial nursery and held-out results verified.")


if __name__=="__main__":
    main()
