"""Power-off Stop/Forward checks. No serial connection or actuator driver."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from pilot import evaluate, valid
from pose_guard import bounds_for

NEEDED = 10
ZONES = {"stop": (10, 25), "forward": (35, 55)}
FIELDS = "time frame left right cm powered button qualified choice residual tolerance settle_ms".split()


def profile(pilot):
    return {r["action"] for r in pilot.examples} == set(ZONES)


def identity(pilot):
    if not pilot.examples:
        return ""
    h=sha256()
    h.update(pilot.labels.read_bytes())
    h.update(pilot.checkpoint(len(pilot.examples)).read_bytes())
    return h.hexdigest()


def matches(pilot,row,action):
    if (not valid(row) or row.get("powered") is not False or row.get("button") is not False
            or row.get("qualified") is not True or row.get("choice")!=action
            or not ZONES[action][0]<=row["cm"]<=ZONES[action][1]):
        return False
    if type(row.get("frame")) is not int or not row.get("time"):
        return False
    numbers=(row.get("residual"),row.get("tolerance"),row.get("settle_ms"))
    if not all(type(v) in (int,float) and math.isfinite(v) for v in numbers):
        return False
    if not 0<=row["residual"]<=row["tolerance"] or not row["tolerance"]>0 or row["settle_ms"]<=0:
        return False
    try:
        bounds_for(pilot.examples,row,action)
    except RuntimeError:
        return False
    return True


def tail(pilot, rows, action):
    selected=[]
    for row in reversed(rows):
        if not matches(pilot,row,action):
            break
        try:
            t=datetime.fromisoformat(row["time"])
            if t.tzinfo is None:break
            if selected:
                newer=selected[-1]
                dt=(datetime.fromisoformat(newer["time"])-t).total_seconds()
                if newer['frame']!=row['frame']+1 or not .05<=dt<=.80:
                    break
        except (TypeError,ValueError):
            break
        selected.append(row)
    return list(reversed(selected))


def path(pilot,action):
    return pilot.folder/"motion-prep"/("verified-"+action+".json")


def validate(pilot,rows,action):
    if action not in ZONES or not all(pilot.counts()[a] for a in ZONES):
        raise ValueError("Teach both Stop and Forward before checking.")
    if len(rows)<NEEDED or len(tail(pilot,rows,action))!=len(rows):
        raise ValueError("Hold a familiar pose for ten fresh, uninterrupted readings with power off.")
    times={e.get("time") for e in pilot.examples}
    for row in rows:
        if row["time"] in times:
            raise ValueError("A teaching frame cannot serve as a check.")
        ans=evaluate(pilot.brain,row)
        if not ans["qualified"] or ans["choice"]!=action or not math.isclose(ans["residual"],row["residual"],rel_tol=1e-9):
            raise ValueError("The saved model did not reproduce the measured decision.")


def save(pilot,rows,action):
    validate(pilot,rows,action)
    file=path(pilot,action)
    file.parent.mkdir(exist_ok=True)
    data=dict(checkpoint=identity(pilot), checked_at=datetime.now(timezone.utc).isoformat(),
              action=action, median_cm=median(r["cm"] for r in rows),
              median_ms=median(r["settle_ms"] for r in rows),frames=len(rows),
              readings=[{key:r[key] for key in FIELDS} for r in rows])
    with NamedTemporaryFile(mode="w",dir=file.parent,delete=False) as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    Path(f.name).replace(file)
    return data


def verified(pilot,strict=False,details=None):
    passed={a:False for a in ZONES}
    if not pilot.examples:
        return passed
    version=identity(pilot)
    for action in ZONES:
        try:
            report=json.loads(path(pilot,action).read_text())
            if (report["checkpoint"]!=version or report["action"]!=action
                or len(report["readings"])<NEEDED or report["frames"]!=len(report["readings"])):
                continue
            if strict:
                validate(pilot,report["readings"],action)
            if details is not None:
                rows=report["readings"]
                details[action]=dict(frames=len(rows),median_cm=median(row["cm"] for row in rows),
                                     median_ms=median(row["settle_ms"] for row in rows))
            passed[action]=True
        except (OSError,TypeError,ValueError,KeyError,RuntimeError):
            pass
    return passed


def raw_gate(row):
    if not row.get("connected",True) or not valid(row):
        return "Blocked · no valid sensor frame"
    if row["cm"]<=30:return "Blocked · 30 cm or closer"
    if not row.get("qualified"):return "Blocked · unsettled"
    if not 35<=row["cm"]<=55:return "Outside the 35–55 cm test window"
    return "In the 35–55 cm test window"


def summary(pilot,rows,current):
    details={}
    passed=verified(pilot,details=details)
    counts=pilot.counts()
    ready=all(passed.values())
    live=current.get("connected") and valid(current) and current.get("age_ms",9999)<750
    streak={a:min(NEEDED,len(tail(pilot,rows,a))) if live else 0 for a in ZONES}
    if not live:hold="Wait for a fresh XRP reading. Check that the target faces the silver sensors."
    elif current["powered"]: hold="Switch motor power off before collecting or checking examples."
    elif current["button"]: hold="Release USER and leave motor power off."
    elif not all(counts[a] for a in ZONES):hold="Teach Stop at 10–25 cm and Forward at 35–55 cm with the same floor surface."
    elif not ready:
        next_action=next((a for a in ZONES if not passed[a] and streak[a]),None)
        if next_action:
            hold=("Save the "+next_action.title()+" check." if streak[next_action]>=NEEDED else "Keep the target still as fresh samples arrive.")
        elif not passed["stop"]:hold="Return to the Stop pose. Keep the target within 6 cm of your example and the surface unchanged."
        else:hold="Return to the Forward pose. Keep the target within 6 cm of your example and the surface unchanged."
    elif not profile(pilot):hold="Your model also has other labels. First wheel mode needs a separate Stop and Forward policy."
    elif streak["forward"]>=NEEDED:hold="Both checks passed. Leave power off while you secure the chassis and verify the wiring."
    elif streak["stop"]>=NEEDED:hold="Stop recognized. Keep the wheels off. Return the target to the taught Forward position to rehearse."
    else:hold="Checks saved. No stable Forward match here. Keep motor power off and restore the taught pose."
    return dict(learnt={a:counts[a] for a in ZONES},passed=passed,checked=ready,results=details,
                streak=streak,needed=NEEDED,hold=hold,gate=raw_gate(current))
