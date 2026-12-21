"""One attended, bounded Bluetooth session with a nursery-trained Cadence controller."""
from collections import deque
from copy import deepcopy
# Private evidence is omitted. Its comparison can never accept the placeholder.
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep, time_ns

from cadence import Brain

from autonomy import Policy, digest, CM_PER_COUNT, simulate
from cadence_xrp.connection import XRP
from cadence_xrp.hardware import reserve, _counts
from floor_history import status
from mapping_run import PRIOR, PRIOR_SHA, PROOF, PROOF_SHA, REJECTED, REJECTED_SHA
from pilot import DATA
from survey_map import SurveyMap, write_svg
from survey_run import ROOT, append, call, decode, install, require_floor, utc

MAPPING = "UNAVAILABLE_MAPPING_SESSION"
MAPPING_SHA = "UNAVAILABLE_PRIVATE_EVIDENCE"
NURSERY = "8a9e1d0d63845f06ad6737a396ff80c343c4d10555db056d29249db29ed805ae"


def check(data):
    h = status(data)
    if (h["attempts"],h["approvals"],h["reviewed_movements"])!=(5,5,1):
        raise RuntimeError("Review the prior run before issuing another permission.")
    steps,approved = [[json.loads(s) for s in (data/"floor"/n).read_text().splitlines()]
                      for n in ("steps.jsonl","approvals.jsonl")]
    for idx,(directory,session,checksum) in enumerate((
            ("steering",PROOF,PROOF_SHA),("study-5min",REJECTED,REJECTED_SHA),
            ("study-5min",PRIOR,PRIOR_SHA),("mapping",MAPPING,MAPPING_SHA)),1):
        raw = (data/directory/session/"result.json").read_bytes()
        prev = json.loads(raw)
        if (sha256(raw).hexdigest()!=checksum or approved[idx]["session"]!=session or
                steps[idx]!={k:v for k,v in prev.items() if k!="map" or idx<3}):
            raise RuntimeError("Prior Bluetooth history changed.")
    if (prev["transport"]!="ble" or not prev["shutdown_ack"]
            or version("cadence-net")!="0.110.1"):
        raise RuntimeError("Unverified baseline")
    return {k:prev[k] for k in ("pilot","surface","wheel_ports","transport")}


def prepare(output):
    p, report = Policy.train()
    if (report["weights"]!=NURSERY or report["correct"]!=160 or report["reversed_turns"]<75):
        raise RuntimeError("Nursery validation failed")
    ckpt = output/"nursery.npz"
    p.brain.save(ckpt)
    p = Policy(Brain.load(ckpt,backend="cpu"))
    if digest(p.brain)!=NURSERY:
        raise RuntimeError("Transfer failed")
    report["simulation"] = []
    for seed in range(880,884):
        log = simulate(deepcopy(p),seed)
        if not log or not any(d["changed"] for d in log):
            raise RuntimeError("No learning in virtual trial")
        report["simulation"].append(dict(seed=seed,actions=[d["choice"] for d in log],
                                         outcomes=[d["reason"] for d in log]))
    (output/"nursery.json").write_text(json.dumps(report,indent=2)+"\n")
    return p


def valid(row,origin):
    require_floor(row)
    if row["cm"]<=40 or abs(row["yaw"]-origin)>20:
        raise RuntimeError("Range or heading limit")


def verify_response(d, raw, row, origin):
    b, a, counts, ms, reason = raw
    b = decode(b)
    a = decode(a) if a is not None else None
    counts = _counts(counts)
    valid(b,origin)
    if (b["counts"]!=row["counts"] or abs(b["yaw"]-row["yaw"])>.6
            or type(ms) is not int):
        raise ValueError("Dispatch pose changed")
    choice = d["choice"]
    if reason in ("stop","hold"):
        if (a is not None or counts!=[0,0] or ms or (choice=="stop")!=(reason=="stop")):
            raise ValueError("Unexpected motion")
    elif reason=="pulse" and a is not None and choice!="stop":
        valid(a,origin)
        x,y = counts
        delta = a["yaw"]-b["yaw"]
        if (not 0<ms<=120 or counts!=[m-n for m,n in zip(a["counts"],b["counts"],strict=True)]
                or b["cm"]<d["near"]-3):
            raise ValueError("Movement response mismatch")
        if choice=="forward":
            if not (min(b["cm"],d["near"])>=45 and min(x,y)>=3 and max(x,y)<60
                    and abs(x-y)<26 and abs(delta)<=5):
                raise ValueError("Unverified forward")
        else:
            u,v,turn = (y,x,delta) if choice=="left" else (x,y,-delta)
            if not (3<=u<60 and abs(v)<=5 and u>abs(v) and .25<=turn<=8):
                raise ValueError("Unverified turn")
    else:
        raise RuntimeError("Stopped by motion checks: "+str(reason))
    d.update(before=b,after=a,counts=counts,drive_ms=ms,reason=reason)


def drive(robot, policy, initial, output, entry, viewer=None):
    t0 = monotonic()
    origin = initial["yaw"]
    valid(initial,origin)
    if initial["cm"]<50:
        raise RuntimeError("Insufficient clearance")
    recent = deque(maxlen=3)
    survey = SurveyMap()
    survey.observe(origin,initial["cm"])
    entry.update(initial=initial,origin=origin,decisions=[],polls=0,used_counts=0)
    checks = output/"checkpoints"
    checks.mkdir()
    policy.brain.save(checks/"step-00.npz")
    seq = used = 0
    next_decision = 3.35
    last = initial
    screen = {}
    while monotonic()-t0 < 29.20:
        seq += 1
        row = decode(call(robot,f"['roam_poll']({seq})"))
        valid(row,origin)
        if row["counts"]!=last["counts"] or abs(row["yaw"]-last["yaw"])>.6:
            raise RuntimeError("Robot moved while stopped")
        last = row
        now = monotonic()-t0
        row.update(seq=seq,elapsed_ms=round(now*1000))
        append(output/"polls.jsonl",row)
        entry["polls"] = seq
        recent.append(row)
        survey.observe(row["yaw"],row["cm"])
        n = len(entry["decisions"])
        if (next_decision<=now<28.15 and n<22 and used+120<=930 and len(recent)==3):
            d = policy.propose(list(recent),origin)
            d.update(seq=seq,elapsed_ms=row["elapsed_ms"])
            append(output/"dispatch.jsonl",d)
            if monotonic()-t0-now>.2:
                raise RuntimeError("Stale decision")
            raw = call(robot,f"['roam_step']({seq},{d['choice']!r})")
            next_decision = monotonic()-t0+.95
            append(output/"responses.jsonl",dict(seq=seq,raw=raw))
            verify_response(d,raw,row,origin)
            used += sum(map(abs,d["counts"]))
            if used>930:
                raise RuntimeError("Count limit")
            entry["used_counts"] = used
            last = d["after"] or d["before"]
            last_time = monotonic()-t0
            d.update(returned_ms=round(1000*last_time))
            d.update(policy.feedback(d,origin,n+1==22 or used+120>930 or next_decision>=28.15))
            entry["decisions"].append(d)
            append(output/"feedback.jsonl",d)
            policy.brain.save(checks/f"step-{n+1:02d}.npz")
            survey.observe(d["before"]["yaw"],d["before"]["cm"])
            if d["after"]:
                survey.observe(last["yaw"],last["cm"],d["counts"])
            recent.clear()
            print(f"{now:4.1f}s  {d['choice']:7s} {d['reason']:5s}  {d['counts']}  "
                  f"{last['cm']:.1f} cm ahead  reward {d['reward']:+.2f}  {d['changed']} weights changed")
            screen = {k:d[k] for k in ("choice","reason","probabilities","changed","reward")}
            screen["activity"] = policy.brain.basal_ganglia.state.activation[0].tolist()
        if viewer:
            viewer.publish(dict(screen,phase="Live",elapsed_ms=round(1000*(monotonic()-t0)),
                                cm=last["cm"],yaw=last["yaw"]-origin,distance=used*CM_PER_COUNT/2,
                                polls=seq,decisions=len(entry["decisions"])))
        sleep(.08)
    entry.update(map=dict(survey.packet(),source="Bluetooth XRP · sonar echoes and estimated path"),
                 travel_cm=used*CM_PER_COUNT/2)
    sleep(max(0,30-(monotonic()-t0)))
    entry["duration_ms"] = round(1000*(monotonic()-t0))


def checkout(robot,policy,output,viewer):
    data = DATA
    base = install(robot)
    ext = (ROOT/"roam_board.py").read_text()
    entry = None
    try:
        robot.execute(f"exec({ext!r},_pai_xrp)",timeout=5)
        baseline = _counts(call(robot,"['prepare_survey']()"))
        readings = []
        for _ in range(20):
            row = decode(call(robot,"['_observe']()"))
            require_floor(row)
            if (row["cm"]<50 or row["counts"]!=baseline or
                    (readings and abs(row["yaw"]-readings[0]["yaw"])>.6)):
                raise RuntimeError("Starting clearance, wheel position or heading changed")
            readings.append(row)
        (output/"preflight.json").write_text(json.dumps(readings,indent=2)+"\n")
        print(f"20 checks passed. Nearest front echo {min(r['cm'] for r in readings):.1f} cm.")
        print("Cadence may move both wheels, turn either way or pause. One 30 s run. Up to 22 short pulses.")
        print("Stay clear and at the switch. OFF immediately for any problem. A second USER tap cancels.")
        if input("Type ROAM when ready for USER, or Return to cancel. ").strip()!="ROAM":
            raise RuntimeError("Cancelled.")
        common = dict(**check(data),session=output.name,profile="floor",program_sha256=base,
                      extension_sha256=sha256(ext.encode()).hexdigest(),cadence=version("cadence-net"),
                      nursery_weights=digest(policy.brain),xrplib=robot.library,max_counts=930,
                      window_s=30,max_pulses=22,limit_ms=100,effort_limit_pct=28,coast_ms=160)
        if common["nursery_weights"]!=NURSERY:
            raise RuntimeError("Unverified checkpoint")
        append(data/"floor/approvals.jsonl",dict(common,time=utc(),mode="floor",requested="roam",
                                                 phase="typed approval, pending USER",preview=row))
        entry = dict(common,time=utc(),stand=False,approved="roam",complete=False,decisions=[],polls=0)
        print("NOW gently press and release USER once within 8 seconds. Move clear. Stay at the switch.")
        initial = decode(call(robot,f"['begin_roam']({baseline!r})",timeout=11))
        if initial["counts"]!=baseline or abs(initial["yaw"]-row["yaw"])>1:
            raise RuntimeError("Robot moved during approval")
        entry["armed_at"] = utc()
        drive(robot,policy,initial,output,entry,viewer)
        entry["complete"] = True
    except BaseException as e:
        if entry is not None:
            entry["error"] = str(e)[:250]
        raise
    finally:
        try:
            ack = call(robot,"['finish_survey']()") is None
        except Exception:
            ack = False
        print("Session ended. Switch power OFF NOW. Shutdown acknowledged" if ack else
              "Switch OFF NOW. No shutdown acknowledgement.")
        if entry is not None:
            entry.update(ended_at=utc(),shutdown_ack=ack)
            (output/"result.json").write_text(json.dumps(entry,indent=2,allow_nan=False)+"\n")
            append(data/"floor/steps.jsonl",{k:v for k,v in entry.items() if k!="map"})
            if "map" in entry:
                write_svg(entry["map"],output/"map.svg")
    if not ack:
        raise RuntimeError("Shutdown unconfirmed")
    return entry


def main():
    if not sys.stdin.isatty():
        raise RuntimeError("Use an attended terminal.")
    check(DATA)
    print("Cadence · 30 seconds · Bluetooth only · preparing the nursery with power OFF")
    output = DATA/"roam"/str(time_ns())
    src = output/"source"
    src.mkdir(mode=0o700,parents=True)
    for name in ("roam_run","autonomy","roam_board","survey_board","survey_run","survey_map","sim_transfer",
                 "cadence_xrp/xrp_step","cadence_xrp/ble_guard","cadence_xrp/bluetooth","sonar_map"):
        shutil.copyfile(ROOT/(name+".py"),src/(Path(name).name+".py"))
    policy = prepare(output)
    from roam_view import View
    view = View(port=8796)
    result = None
    try:
        view.publish({"phase":"Waiting for USER"})
        print("Nursery verified. Teacher disconnected. Read-only viewer http://127.0.0.1:8796/")
        print("Motor 3 left, R right. Secured arm. Clear, level enclosed floor. 50 cm clear all around.")
        print("No people, pets, loose obstacles, cords, edges or stairs. Supervise at the switch throughout.")
        print("15 cm estimated travel cap. Front stop at 40 cm. No reverse or arm movement.")
        print("If ready, switch ON. Leave USER released and the robot still. Wait five seconds.")
        if input("Type FLOOR CLEAR to check sensors, or Return to cancel. ").strip()!="FLOOR CLEAR":
            raise RuntimeError("Cancelled.")
        with reserve(DATA):
            check(DATA)
            print("Connecting via Bluetooth. Leave USER released.")
            with XRP(DATA,mode="ble") as robot:
                result = checkout(robot,policy,output,view)
                print(len(result["decisions"]),"decisions ·",result["polls"],"polls ·",
                      round(result["travel_cm"],2),"cm estimated travel")
    finally:
        view.publish({"phase":"Stopped" if result else "Interrupted"})
        sleep(2)
        view.close()


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as e:
        raise SystemExit(f"Switch power OFF now. Session ended. {e}")
