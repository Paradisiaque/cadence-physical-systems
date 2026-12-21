"""Power-off checks with the two floor models. Reads the local dashboard only."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.request import urlopen

from cadence_xrp import OUTPUTS, XRPBrain
from cadence_xrp.guards import KEYS, TOLERANCE, bounds_for, valid
from cadence_xrp.wheel_effort import readout
from floor_history import baseline, _digest, _read
from pilot import DATA, Pilot, evaluate
from preflight import FIELDS, ZONES, matches, validate

N = 20
KEYS_TO_SAVE = (*FIELDS, "connected", "stand", "age_ms")


def now():
    return datetime.now(timezone.utc).isoformat()


def check_frame(row):
    if (row["stand"] is not False or row["connected"] is not True or row["powered"] is not False
            or row["button"] is not False or not 0 <= row["age_ms"] < 500):
        raise ValueError("Need the live floor profile with power off and USER released.")


def assess(data, batch, surface=None):
    info = baseline(data)
    source = surface or data/"floor/baseline"
    if surface:
        ref = _read(surface/"calibration.json")
        if (ref["pilot"] != info["pilot"] or ref["full"] != info["full"]
                or ref["tolerances"] != list(TOLERANCE)
                or ref["labels_sha256"] != _digest(surface/"lessons.json")
                or batch["started"] <= ref["created"]):
            raise ValueError("Need fresh readings after calibration of this profile.")
        for name,digest in info["files"].items():
            if name != "lessons.json" and _digest(surface/name) != digest:
                raise ValueError("Calibrated model weights changed.")
    pilot = Pilot(source)
    model = XRPBrain.load(source/"full.npz")
    action, rows = batch["expected"], batch["readings"]
    if (batch["profile"] != "floor" or action not in ZONES or batch["pilot"] != info["pilot"]
            or batch["full"] != info["full"] or len(rows) != N):
        raise ValueError("Wrong batch size or profile.")
    reasons = Counter()
    decisions = []
    for i,r in enumerate(rows):
        check_frame(r)
        if not valid(r) or r["time"] <= batch["started"]:
            raise ValueError("Invalid or stale measurement.")
        if i:
            dt = (datetime.fromisoformat(r["time"])-datetime.fromisoformat(rows[i-1]["time"])).total_seconds()
            if r["frame"] != rows[i-1]["frame"]+1 or not .05 <= dt <= .80:
                raise ValueError("Frames out of order or timing outside the 50–800 ms window.")
        answer = evaluate(pilot.brain, r)
        full = readout(model, r)
        if answer["choice"] != r["choice"] or answer["qualified"] != r["qualified"]:
            raise ValueError("Pilot replay mismatch.")
        passed = matches(pilot,r,action)
        if not passed:
            try:
                bounds_for(pilot.examples,r,action)
            except RuntimeError:
                reasons["outside raw demonstration limits"] += 1
            else:
                reasons["pilot or distance check"] += 1
        decisions.append(dict(frame=r["frame"], pilot=answer["choice"],
                              pilot_ok=answer["qualified"] and answer["choice"]==action,
                              full=full["choice"], slots=full["slots"], residual=full["residual"],
                              full_ok=full["qualified"] and full["choice"]==action
                              and tuple(full["slots"])==OUTPUTS[action], pose_ok=passed))
    if not reasons:
        validate(pilot, rows, action)
    return dict(expected=action, frames=len(rows), time=rows[0]["time"],
                median={k:median(r[k] for r in rows) for k in KEYS},
                pilot_correct=sum(a["pilot_ok"] for a in decisions),
                full_correct=sum(a["full_ok"] for a in decisions),
                pose_matches=sum(a["pose_ok"] for a in decisions), failures=dict(reasons),
                passed=all(a["pose_ok"] and a["full_ok"] and a["pilot_ok"] for a in decisions),
                decisions=decisions)


def calibrate(data, stop_path, forward_path, destination):
    """Offline-only reference copy. Keep original sonar centers and tolerance widths."""
    info = baseline(data)
    old = data/"floor/baseline"
    examples = _read(old/"lessons.json")
    refs = {}
    if len(examples)!=2 or destination.exists():
        raise ValueError("Need a fresh copy of the two-pose profile.")
    for action, path in (("stop",stop_path), ("forward",forward_path)):
        sample = _read(path)
        result = assess(data,sample)
        example, = [e for e in examples if e["action"]==action]
        lo, hi = ZONES[action]
        if (result["expected"] != action or result["pilot_correct"]!=N or result["full_correct"]!=N
                or any(not lo <= s["cm"] <= hi or abs(s["cm"]-example["cm"])>TOLERANCE[2]
                       for s in sample["readings"])):
            raise ValueError("The original models and range must agree for every reference frame.")
        refs[action] = dict(file=path.name,sha256=_digest(path),median=result["median"],frames=N)
        for key in ("left","right"):
            example[key] = result["median"][key]
    for e in examples:
        for row in _read(stop_path if e["action"]=="stop" else forward_path)["readings"]:
            bounds_for(examples,row,e["action"])
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)
        for name in info["files"]:
            if name != "lessons.json":
                copyfile(old/name, stage/name)
        (stage/"lessons.json").write_text(json.dumps(examples,indent=2)+"\n")
        report = dict(created=now(),source="floor",profile="power-off surface calibration",
                      pilot=info["pilot"],full=info["full"],tolerances=list(TOLERANCE),
                      labels_sha256=_digest(stage/"lessons.json"),references=refs,
                      method="Replace only left and right reference values with per-pose medians. No training.")
        (stage/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")
        stage.rename(destination)
    return report


def capture(action, data=DATA):
    if action not in ZONES:
        raise ValueError("Choose Stop or Forward.")
    info = baseline(data)
    start = now()
    rows = []
    until = monotonic()+12
    while len(rows)<N and monotonic()<until:
        with urlopen("http://127.0.0.1:8791/prep/state",timeout=4) as response:
            s = json.load(response)
        check_frame(s)
        if s["time"]>start and (not rows or s["frame"]!=rows[-1]["frame"]):
            rows.append({k:s[k] for k in KEYS_TO_SAVE})
        sleep(.045)
    batch = dict(profile="floor", expected=action, started=start, pilot=info["pilot"],
                 full=info["full"], readings=rows)
    dest = data/"floor/rehearsals"
    dest.mkdir(exist_ok=True)
    path = dest/f"{action}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    with path.open("x") as f:
        print(json.dumps(batch,indent=2,allow_nan=False),file=f)
    return path, assess(data,batch)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=ZONES)
    parser.add_argument("--surface", action="store_true",help="Compare the separate surface-01 reference on the same frames.")
    args=parser.parse_args()
    path, check = capture(args.action)
    print(path)
    reports={"original":check}
    if args.surface:
        reports["surface-01"]=assess(DATA,_read(path),DATA/"floor/surface-01")
    print(json.dumps({name:{k:v for k,v in value.items() if k!="decisions"}
                      for name,value in reports.items()},indent=2))
