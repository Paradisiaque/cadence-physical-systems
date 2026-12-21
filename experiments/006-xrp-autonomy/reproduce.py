"""Reconstruct the actual four-way learner, then repeat with actor plasticity disabled."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
import sys

import numpy as np
from cadence import Brain

from autonomy import ACTIONS, CM_PER_COUNT, Policy, encode, nursery
from replay import render

ROOT = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_trace(t):
    require(t["transport"]=="ble" and t["shutdown_ack"] is True and t["complete"] is True,
            "Missing Bluetooth completion")
    readings = t["polls"]
    require(len(readings)==106 and len(t["decisions"])==18 and 30000<=t["duration_ms"]<30100,
            "Incomplete observation or decision log")
    previous, when, last_seq = t["initial"]["counts"], 0, 0
    require(t["origin"]==t["initial"]["yaw"],"Origin")
    head = t["nursery_weights"]
    used = 0
    samples = [t["initial"]]
    for d in t["decisions"]:
        s = d["seq"]
        require(last_seq+3<=s<=len(readings) and d["elapsed_ms"]==readings[s-1]["elapsed_ms"]
                and 3350<=d["elapsed_ms"]<28150 and d["elapsed_ms"]>=when+949
                and d["elapsed_ms"]<d["returned_ms"]<30000,"Timing")
        require(head==d["weights_before"] and d["weights_after"]!=head
                and 0<d["changed"]<=7840 and 0<=d["residual"]<=.0003,
                "Broken update chain")
        head = d["weights_after"]
        require(all(p["counts"]==previous for p in readings[last_seq:s]),"Unexplained encoder change")
        require(all(p["elapsed_ms"]>=when for p in readings[last_seq:s]),"Overlapping commands")
        b,a = d["before"],d["after"]
        require(b["counts"]==previous and used+120<=930,"Pose or budget")
        require(d["near"]==min(p["cm"] for p in readings[s-3:s]),"Wrong echo history")
        samples.append(b)
        l,r = d["counts"]
        if d["reason"]=="pulse":
            require(d["choice"]!="stop" and a and 0<d["drive_ms"]<=120
                    and [start+n for start,n in zip(previous,[l,r])]==a["counts"],"Missing pulse")
            samples.append(a)
            yaw = a["yaw"]-b["yaw"]
            if d["choice"]=="forward":
                require(3<=min(l,r) and max(l,r)<60 and abs(l-r)<26 and abs(yaw)<=5
                        and min(d["near"],b["cm"])>=45,"Bad forward response")
            else:
                u,v,w = (r,l,yaw) if d["choice"]=="left" else (l,r,-yaw)
                require(3<=u<60 and abs(v)<=5 and u>abs(v) and .25<=w<=8,"Bad turn")
            previous = a["counts"]
        else:
            require(d["choice"]==d["reason"]=="stop" and a is None and l==r==d["drive_ms"]==0,
                    "Unverified pause")
        used += abs(l)+abs(r)
        when,last_seq = d["returned_ms"],s
    require(used==t["used_counts"]<=930 and t["travel_cm"]==used*CM_PER_COUNT/2,"Distance")
    require(all(p["counts"]==previous for p in readings[last_seq:]),"Unexpected final motion")
    last = 0
    for i,p in enumerate(readings,1):
        require(i==p["seq"] and last<p["elapsed_ms"]<=t["duration_ms"],"Poll ordering")
        last = p["elapsed_ms"]
    for p in readings+samples:
        require(40<p["cm"]<=100 and p["powered"] is True and p["button"] is False and
                abs(p["yaw"]-t["origin"])<=20 and .47581<=p["left"]<=.63577 and
                .52196<=p["right"]<=.68192,"Unverified measurement")


def replay(t, strict=False, activity=None):
    check_trace(t)
    policy,report = Policy.train()
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"nursery.npz"
        policy.brain.save(path)
        policy = Policy(Brain.load(path,backend="cpu"))
    frozen = deepcopy(policy)
    frozen.brain.retune(actor_eta=0.,actor_eta_bias=0.)
    diffs, forecast, repeat, exact = [],[],[],[]
    decisions = t["decisions"]
    for d in decisions:
        s = d["seq"]
        rows = t["polls"][s-3:s]
        vote = policy.propose(rows,t["origin"])
        if activity is not None:
            activation = policy.brain.basal_ganglia.state.activation[0]
            require(activation.shape==(268,), "Brain layout")
            activity.append(activation.round(6).tolist())
        require(vote["choice"]==d["choice"],"Different sampled choice")
        for key in ("probabilities","near","forecast"):
            np.testing.assert_allclose(vote[key],d[key],rtol=1e-6,atol=1e-8)
        lesson = policy.feedback(d,t["origin"],d["done"])
        for key in ("td_error","reward","effects","dopamine"):
            np.testing.assert_allclose(lesson[key],d[key],rtol=1e-6,atol=1e-8)
        exact.append(vote["weights_before"]==d["weights_before"] and
                     lesson["weights_after"]==d["weights_after"] and lesson["changed"]==d["changed"])
        other = frozen.propose(rows,t["origin"])
        # A recorded outcome is valid for this alternate policy only while
        # its own sampled choices exactly match the action history.
        require(other["choice"]==vote["choice"],"Frozen actor diverged, end the paired replay here")
        diffs.append(max(abs(a-b) for a,b in zip(other["probabilities"],vote["probabilities"])))
        still = frozen.feedback(d,t["origin"],d["done"])
        require(still["changed"]==0,"Frozen actor changed")
        if d["after"]:
            actual = d["after"]["cm"]
            forecast.append(abs(d["forecast"][ACTIONS.index(d["choice"])]-actual))
            repeat.append(abs(d["near"]-actual))
    if strict:
        require(all(exact),"Non-identical weight digests")
    rows,y = nursery(729,160)
    policy.brain.reset()
    retained = int(sum(policy.brain.predict(encode(rows))==y))
    report.pop("weights")
    return dict(nursery=report,retained=retained,decisions=len(decisions),
                action_counts={a:sum(d["choice"]==a for d in decisions) for a in ACTIONS},
                polls=len(t["polls"]),actor_frozen_same_choices=len(diffs),
                max_probability_change=max(diffs),estimated_travel_cm=t["travel_cm"],
                motor_ms=sum(d["drive_ms"] for d in decisions),
                median_response_ms=median(d["returned_ms"]-d["elapsed_ms"] for d in decisions),
                pulse_forecast_mae_cm=mean(forecast),repeat_near_mae_cm=mean(repeat),
                median_forecast_error_cm=median(forecast),median_repeat_error_cm=median(repeat)),sum(exact)


if __name__=="__main__":
    trace = json.loads((ROOT/"trace.json").read_text())
    activity = []
    report,exact = replay(trace,strict="--strict" in sys.argv,activity=activity)
    recorded = ROOT/"activity.json"
    if "--generate" in sys.argv:
        recorded.write_text(json.dumps(activity,allow_nan=False)+"\n")
        from replay import build
        build(ROOT)
    reference = json.loads(recorded.read_text())
    np.testing.assert_allclose(activity,reference,rtol=1e-5,atol=2e-6)
    require(render(trace,reference)==(ROOT/"replay.html").read_text(),"Stale HTML replay")
    target = ROOT/"summary.json"
    if "--generate" in sys.argv:
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    sys.path.insert(0,str(ROOT.parent/"004-xrp-mapping"))
    from verify_transfer import _match
    _match(json.loads(target.read_text()),report,"physical replay")
    print("18/18 recorded choices and updates reproduced,",exact,"bit-identical weight transitions")
    print("Frozen actor repeated all 18 choices. Maximum probability change",report["max_probability_change"])
