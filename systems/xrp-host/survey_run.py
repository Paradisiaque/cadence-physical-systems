"""One supervised steering checkout. Three short movements maximum, no servo."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import time_ns

from cadence_xrp.attended import wheel_ports
from cadence_xrp.ble_guard import guarded_source
from cadence_xrp.connection import XRP
from cadence_xrp.guards import valid
from cadence_xrp.hardware import reserve, _counts
from cadence_xrp.usb import reading
from floor_trial import TileDistanceFloor
from pilot import DATA, evaluate
from sonar_map import Scanner
from steering import Steering
from supervised import _permit_bounds
from survey_map import SurveyMap, write_svg

ROOT = Path(__file__).resolve().parent
TARGETS = (-10.,10.,0.)
PHASES = ("left","right","forward")
SLOTS = ([0,1,0],[1,0,0],[1,1,0])


def utc():
    return datetime.now(timezone.utc).isoformat()


def append(path, entry):
    with path.open("a") as f:
        print(json.dumps(entry,allow_nan=False),file=f,flush=True)
        os.fsync(f.fileno())


def call(robot, expr, timeout=2):
    return json.loads(robot.execute(f"print(_pai_xrp['json'].dumps(_pai_xrp{expr}))",timeout=timeout))


def install(robot):
    if robot.transport!="ble" or robot.library!="2.0.0" or wheel_ports()!=dict(left=3,right=2):
        raise RuntimeError("Require enrolled BLE XRP with XRPLib 2.0.0, Motor 3 and Motor R.")
    Scanner(robot)  # loads the IMU and sonar sampler in the temporary namespace
    prefix, delimiter, _=(ROOT/"cadence_xrp/xrp_step.py").read_text().partition("def run_once(")
    if not delimiter:
        raise RuntimeError("Physical start code changed.")
    program=guarded_source(robot,prefix+"\n_user_pin = board.button\n")
    program+="\n"+(ROOT/"survey_board.py").read_text()
    robot.execute(f"exec({program!r},_pai_xrp)",timeout=5)
    return sha256(program.encode()).hexdigest()


def decode(packet):
    raw,yaw,counts,ms=packet
    if type(yaw) not in (int,float) or not isfinite(yaw) or type(ms) is not int:
        raise ValueError("Invalid orientation or tick")
    return dict(**reading(raw),yaw=yaw,counts=_counts(counts),ticks_ms=ms)


def require_floor(row):
    if (not valid(row) or row["powered"] is not True or row["button"] is not False
            or not .47581<=row["left"]<=.63577 or not .52196<=row["right"]<=.68192
            or not 40<=row["cm"]<=100):
        raise ValueError("Outside the clear calibrated floor or range, USER held, or switch off.")


def proposal(model, row, phase, origin):
    require_floor(row)
    error=TARGETS[phase]+row["yaw"]-origin
    answer=model.decide(row,error)
    if (not answer["qualified"] or answer["choice"]!=PHASES[phase] or answer["slots"]!=SLOTS[phase]
            or not 0 <= answer["residual"] <= answer["tolerance"] <= .0003
            or (phase==0 and error>-5) or (phase==1 and error<5) or (phase==2 and abs(error)>2)):
        raise RuntimeError("Network declined this bearing or heading outside the test window.")
    return dict(phase=phase,reading=row,goal_deg=TARGETS[phase],error_deg=error,decision=answer)


def preflight(robot, model, baseline):
    checks=[]
    for _ in range(20):
        row=decode(call(robot,"['_observe']()"))
        require_floor(row)
        if (row["counts"]!=baseline or (checks and
                (abs(row["yaw"]-checks[0]["yaw"])>.6 or abs(row["cm"]-checks[0]["cm"])>3))):
            raise RuntimeError("Setup moved during preflight.")
        proposal(model,row,0,row["yaw"])
        proposal(model,row,1,row["yaw"])
        checks.append(row)
    return checks


def advance(robot, model, trial, initial, output, entry):
    origin=initial["yaw"]
    row=initial
    survey=SurveyMap()
    survey.observe(origin,row["cm"])
    for i in range(3):
        if i==2:
            # Only the established floor policy may corroborate straight travel.
            if not 40<=row["cm"]<=49.039 or abs(row["yaw"]-origin)>2:
                entry["hold"]="Forward withheld. Range or alignment outside calibration."
                break
            small=evaluate(trial.pilot.brain,row)
            _permit_bounds(trial.pilot,row,small,first_wheel=True)
            entry.update(forward_pilot=small,forward_floor=trial.forward(row))
        move=proposal(model,row,i,origin)
        move.update(issued_at=utc(),outcome="Unconfirmed")
        entry["moves"].append(move)
        action=move["decision"]["choice"]
        append(output/"dispatch.jsonl",move)
        response=call(robot,f"['survey_step']({i},{action!r})",timeout=2)
        before,after,counts,duration,reason=response
        before,after=decode(before),decode(after)
        counts=_counts(counts)
        if (before["counts"]!=row["counts"] or
                counts != [v-u for u,v in zip(before["counts"],after["counts"],strict=True)]):
            raise RuntimeError("Encoder packet mismatch.")
        move.update(before=before,after=after,counts=counts,drive_ms=duration,reason=reason,
                    returned_at=utc(),yaw_delta=after["yaw"]-before["yaw"],outcome="Returned")
        append(output/"feedback.jsonl",move)
        survey.observe(before["yaw"],before["cm"])
        survey.observe(after["yaw"],after["cm"],counts)
        entry["map"]=dict(survey.packet(),source="Bluetooth XRP · measured echoes, estimated path")
        print(f"{action.title()} · {counts} counts · yaw {move['yaw_delta']:+.2f}° · {reason}",flush=True)
        if reason!="pulse" or type(duration) is not int or not 0<duration<=120:
            raise RuntimeError("Motion check stopped the session.")
        if i<2:
            active, passive, turn = (counts[1],counts[0],move["yaw_delta"]) if i==0 else (
                                    counts[0],counts[1],-move["yaw_delta"])
            if not (3<=active<60 and abs(passive)<=5 and active>abs(passive) and .25<=turn<=8):
                raise RuntimeError("Turn direction unverified.")
        require_floor(after)
        row=after


def checkout(robot,model,trial,output,metadata):
    floor=trial.data/"floor"
    program=install(robot)
    baseline=_counts(call(robot,"['prepare_survey']()"))
    checks=preflight(robot,model,baseline)
    (output/"preflight.json").write_text(json.dumps(checks,indent=2)+"\n")
    last=checks[-1]
    print(f"20 fresh matches. Front echo {last['cm']:.1f} cm. Left and right one-wheel taps, then optional Forward.")
    print("One start only. At most three 100 ms pulses at 28%, each separated by a stop.")
    print("Switch OFF to abort, on loss of contact or as soon as the test ends. Keep clear.")
    trial._verify_history()
    if input("Type SURVEY to authorize this single run, or Return to cancel. ").strip()!="SURVEY":
        raise RuntimeError("Cancelled.")
    common=dict(**metadata,profile="floor",wheel_ports=wheel_ports(),transport="ble",
                surface=trial.metadata["surface"],pilot=trial.metadata["pilot"],
                program_sha256=program,effort_limit_pct=28,limit_ms=100,coast_ms=160,
                max_pulses=3,training=False)
    append(floor/"approvals.jsonl",dict(common,time=utc(),mode="floor",requested="steering survey",
                                        phase="typed approval, pending USER",preview=last))
    entry=dict(common,time=utc(),stand=False,approved="steering survey",moves=[],outcome="Unconfirmed")
    try:
        print("NOW press and release USER once within 8 seconds. Move clear immediately.",flush=True)
        initial=decode(call(robot,f"['begin_survey']({baseline!r})",timeout=11))
        if (initial["counts"]!=baseline or abs(initial["yaw"]-last["yaw"])>1
                or abs(initial["cm"]-last["cm"])>3):
            raise ValueError("Setup changed during approval.")
        advance(robot,model,trial,initial,output,entry)
        entry["outcome"]="Survey finished"
    except BaseException as exc:
        entry["error"]=str(exc)[:300]
        raise
    finally:
        print("End of run. Switch motor power OFF now.",flush=True)
        try:
            call(robot,"['finish_survey']()")
        except Exception:
            entry["cleanup"]="No shutdown acknowledgement. Switch off."
        entry["ended_at"]=utc()
        append(floor/"steps.jsonl",entry)
        (output/"result.json").write_text(json.dumps(entry,indent=2,allow_nan=False)+"\n")
        if "map" in entry:
            write_svg(entry["map"],output/"map.svg")
    return entry


def main():
    if not sys.stdin.isatty():
        raise RuntimeError("Run at an attended terminal.")
    print("BLE steering test · floor only · one physical start · arm stays still")
    print("Motor 3 left, Motor R right. Clean startup. Flat, enclosed, level floor, no seams or edges.")
    print("Clear the area on every side. Secure the arm. Keep power switch accessible.")
    print("This uses the shared floor follow-up approval. No automatic retry.")
    if input("Type FLOOR CLEAR when ready, or Return to cancel. ").strip()!="FLOOR CLEAR":
        raise RuntimeError("Cancelled.")
    model_path=DATA/"steering"/"steering.npz"
    model=Steering.load(model_path)
    session=str(time_ns())
    meta=dict(session=session,checkpoint_sha256=sha256(model_path.read_bytes()).hexdigest())
    with reserve(DATA):
        trial=TileDistanceFloor(DATA)
        output=DATA/"steering"/session
        output.mkdir(mode=0o700)
        print("Checking Bluetooth identity, steering policy and floor. Leave USER released.",flush=True)
        with XRP(DATA,mode="ble") as robot:
            result=checkout(robot,model,trial,output,meta)
            print(result.get("hold","Check the stopped XRP with the power off."))


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        raise SystemExit(f"Switch motor power OFF now. Session ended. {exc}")
