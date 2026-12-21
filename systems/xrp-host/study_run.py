"""One attended, BLE-only 300 s Cadence study. No retries and no USB failover."""
from collections import deque
from contextlib import closing
from datetime import datetime
# Private evidence is omitted. Its comparison can never accept the placeholder.
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep, time_ns

from cadence_xrp.connection import XRP
from cadence_xrp.hardware import reserve, _counts
from floor_history import status
from pilot import DATA
from steering import Steering
from study_range import StudyRange
from survey_map import SurveyMap, write_svg
from survey_plan import goal
from survey_run import ROOT, append, call, decode, install, proposal, require_floor, utc
from yaw_study import YawStudy

PROOF = "UNAVAILABLE_PROOF_SESSION"
PROOF_SHA = "UNAVAILABLE_PRIVATE_EVIDENCE"
# The first start was rejected on-board before issuance. Require that exact
# preserved record and a confirmed shutdown. Never reuse a motion approval.
REJECTED = "UNAVAILABLE_REJECTED_SESSION"
REJECTED_SHA = "UNAVAILABLE_PRIVATE_EVIDENCE"
SLOTS = {"left": [0,1,0], "right": [1,0,0]}


def verify(data):
    previous = data/"steering"/PROOF/"result.json"
    if sha256(previous.read_bytes()).hexdigest() != PROOF_SHA:
        raise RuntimeError("Prior Bluetooth turn evidence missing or changed.")
    original = json.loads(previous.read_text())
    records = status(data)
    steps = (data/"floor/steps.jsonl").read_text().splitlines()
    approvals = list(map(json.loads,(data/"floor/approvals.jsonl").read_text().splitlines()))
    folder = data/"study-5min"/REJECTED
    capture = (folder/"result.json").read_bytes()
    refused = json.loads(capture)
    ckpt = data/"steering/steering.npz"
    if (sha256(capture).hexdigest() != REJECTED_SHA or refused["moves"] != []
            or refused.get("armed_at") or refused["shutdown_ack"] is not True
            or (folder/"dispatch.jsonl").exists() or (folder/"feedback.jsonl").exists()
            or records["attempts"] != 3 or records["approvals"] != 3 or records["reviewed_movements"] != 1
            or json.loads(steps[-1]) != refused or approvals[-1]["session"] != REJECTED
            or json.loads(steps[-2]) != original or approvals[-2]["session"] != PROOF
            or sha256(ckpt.read_bytes()).hexdigest() != original["checkpoint_sha256"]
            or original["transport"] != "ble" or version("cadence-net") != "0.110.1"):
        raise RuntimeError("Review the floor history or changed steering model before another session.")
    return {k:original[k] for k in ("wheel_ports","surface","pilot","checkpoint_sha256","transport")}


def require_study(row):
    require_floor(row)
    if row["cm"] < 50:
        raise ValueError("Front echo below study limit.")


def check_reply(move, response):
    before, after, counts, duration, reason = response
    before, after, counts = decode(before), decode(after), _counts(counts)
    turn = after["yaw"]-before["yaw"]
    move.update(before=before, after=after, counts=counts, drive_ms=duration, reason=reason,
                returned_at=utc(), yaw_delta=turn, outcome="Returned")
    require_study(before)
    require_study(after)
    row = move["reading"]
    if (before["counts"] != row["counts"] or abs(before["yaw"]-row["yaw"]) > .6
            or abs(before["cm"]-row["cm"]) > 3 or type(duration) is not int
            or not 0 < duration <= 120 or reason != "pulse"
            or counts != [v-u for u,v in zip(before["counts"],after["counts"],strict=True)]):
        raise RuntimeError("Inconsistent or incomplete turn response.")
    active, passive, signed = ((counts[1],counts[0],turn) if move["decision"]["choice"] == "left"
                               else (counts[0],counts[1],-turn))
    if not (3 <= active < 60 and abs(passive) <= 5 and active > abs(passive) and .25 <= signed <= 8):
        raise RuntimeError("Turn unverified.")


def turn(robot, model, learner, survey, output, entry, row, seq, elapsed, recent, received):
    error, why = goal(survey.packet(), row)
    vote = model.decide(row, error)
    action = vote["choice"]
    move = dict(seq=seq, elapsed_ms=elapsed, reading=row, error_deg=error, goal_reason=why, decision=vote)
    blocked = None
    anchor = entry["moves"][-1]["after"]["cm"] if entry["moves"] else entry["initial_cm"]
    mapping = entry.get("window_s") == 60
    if (len(recent) < 6 or max(recent)-min(recent) > 3
            or (not mapping and any(abs(cm-anchor) > 3 for cm in recent))):
        blocked = "Unstable range"
    elif entry["used_counts"] + 64 > 360 or len(entry["moves"]) >= 12:
        blocked = "Travel budget"
    elif (error is None or not vote["qualified"] or action not in SLOTS or vote["slots"] != SLOTS[action]
          or not 0 <= vote["residual"] <= vote["tolerance"] <= .0003
          or (error > -5 if action == "left" else error < 5)):
        blocked = "Unqualified turn"
    if not blocked:
        move["prediction"] = learner.predict(row, error)
        if not move["prediction"]["qualified"]:
            blocked = "Unqualified prediction"
        if monotonic()-received > .18:
            blocked = "Delayed decision"
    if blocked:
        learner.discard()
        move.update(outcome="Held", reason=blocked)
        entry["holds"].append(move)
        append(output/"holds.jsonl", move)
        print(f"Hold at {elapsed/1000:.1f} s · {blocked}",flush=True)
        return row
    move.update(issued_at=utc(), outcome="Unconfirmed")
    entry["moves"].append(move)
    append(output/"dispatch.jsonl", move)
    method = "mapping_pulse" if mapping else "study_pulse"
    response = call(robot,f"[{method!r}]({seq},{action!r})")
    if mapping and response[1:] == [None,[0,0],0,"range hold"]:
        before = decode(response[0])
        require_study(before)
        if before["counts"] != row["counts"] or abs(before["yaw"]-row["yaw"]) > .6:
            raise RuntimeError("Motion during range hold.")
        learner.discard()
        entry["moves"].pop()
        move.update(outcome="Held",reason="Final echo changed",before=before,returned_at=utc())
        entry["holds"].append(move)
        append(output/"holds.jsonl",move)
        print(f"Hold at {elapsed/1000:.1f} s · final echo changed, zero effort",flush=True)
        return before
    check_reply(move, response)
    entry["used_counts"] += sum(abs(n) for n in move["counts"])
    survey.observe(move["before"]["yaw"], move["before"]["cm"])
    after = move["after"]
    survey.observe(after["yaw"], after["cm"], move["counts"])
    learn = move["learning"] = learner.observe(move["yaw_delta"])
    append(output/"feedback.jsonl", move)
    if not learn["accepted"]:
        raise RuntimeError("Yaw lesson refused.")
    learner.save(output/f"yaw-{len(entry['moves']):02d}.npz")
    print(f"{elapsed/1000:5.1f} s · {action} · {move['counts']} counts · {move['yaw_delta']:+.2f}° · "
          f"forecast {learn['prediction']} · {learn['changed_weights']} weights changed", flush=True)
    return after


def monitor(robot, model, learner, stream, output, entry, row, viewer=None):
    start = monotonic()
    seconds = entry["window_s"]
    mapping = seconds == 60
    poll = "mapping_poll" if mapping else "study_poll"
    first,interval = (5000,4500) if mapping else (10000,25000)
    origin = row["yaw"]
    entry["initial_cm"] = row["cm"]
    survey = SurveyMap()
    seq, slot, report = 0, 0, 0
    recent = deque(maxlen=6)
    initial_stamp = None
    age = 0
    try:
        while True:
            received = monotonic()
            elapsed = round((received-start)*1000,3)
            require_study(row)
            if age >= 500 or abs(row["yaw"]-origin) > 12:
                raise RuntimeError("Stale measurement or fan limit.")
            stamp = utc()
            if initial_stamp is None:
                initial_stamp = datetime.fromisoformat(stamp)
            dt = datetime.fromisoformat(stamp)-initial_stamp
            survey.observe(row["yaw"],row["cm"])
            recent.append(row["cm"])
            prediction = stream.accept(dict(row, time=stamp, age_ms=age, connected=True, stand=False,
                                            transport="ble", frame=seq))
            sample = dict(seq=seq, elapsed_ms=elapsed, stamp_us=round(dt.total_seconds()*1e6),
                          time=stamp, roundtrip_ms=age, reading=row, forecast=prediction)
            append(output/"timeline.jsonl", sample)
            entry.update(samples=seq+1, last_sample_ms=elapsed, range_updates=stream.updates)
            if elapsed >= report:
                print(f"{elapsed/1000:5.1f} s · {seq+1} samples · {row['cm']:.1f} cm · "
                      f"{stream.updates} range updates · {len(entry['moves'])} turns", flush=True)
                report += 10000
            if slot < 12 and elapsed >= first + slot*interval:
                slot += 1
                row = turn(robot,model,learner,survey,output,entry,row,seq,elapsed,recent,received)
                recent.clear()
            if viewer is not None:
                try:
                    viewer.update(stream, survey.packet(), entry, row, elapsed/1000)
                except Exception:
                    viewer = None
                    entry["view_interrupted"] = True
            # The last fraction of a second is a stopped dwell. No queued work.
            sleep(max(0, min(received+(.22 if mapping else .35), start+seconds)-monotonic()))
            if monotonic()-start >= seconds-.75:
                sleep(max(0, start+seconds-monotonic()))
                if entry["last_sample_ms"] < seconds*1000-1500 or monotonic()-start > seconds+1:
                    raise RuntimeError("Study clock interrupted.")
                return
            seq += 1
            prior = row
            sent = monotonic()
            row = decode(call(robot, f"[{poll!r}]({seq})"))
            age = round(1000*(monotonic()-sent),3)
            if row["counts"] != prior["counts"] or abs(row["yaw"]-prior["yaw"]) > .6:
                raise RuntimeError("Unexpected movement during stopped interval.")
    finally:
        entry["duration_ms"] = round((monotonic()-start)*1000,3)
        entry["map"] = dict(survey.packet(),source="Bluetooth XRP · estimated path")


def stationary_window(robot, model, baseline, output):
    """Record every candidate. Never arm on a short or unstable window."""
    checks = []
    for _ in range(160):
        row = decode(call(robot,"['_observe']()"))
        append(output/"screening.jsonl", row)
        require_study(row)
        if row["counts"] != baseline:
            raise RuntimeError(f"Encoders moved from {baseline} to {row['counts']} in preflight.")
        if checks and abs(row["yaw"]-checks[0]["yaw"]) > .6:
            raise RuntimeError("IMU changed during preflight.")
        proposal(model,row,0,row["yaw"])
        proposal(model,row,1,row["yaw"])
        checks.append(row)
        if max(r["cm"] for r in checks) - min(r["cm"] for r in checks) > 3:
            print(f"Sonar varied from {checks[0]['cm']:.1f} to {row['cm']:.1f} cm. "
                  "Waiting for 20 consistent echoes. Keep still.",flush=True)
            checks = [row]
        if len(checks) == 20:
            return checks
    raise RuntimeError("No stable window of 20 echoes. Check the reflector with power off.")


def checkout(robot, model, data, output, meta, stream, viewer=None, *, transferred=None):
    mapping = transferred is not None
    if mapping:
        from mapping_run import check as validate
    else:
        validate = verify
    seconds = 60 if mapping else 300
    phrase = "MAP" if mapping else "STUDY"
    label = "one minute mapping" if mapping else "five minute study"
    begin = "begin_mapping" if mapping else "begin_study"
    learner = transferred if mapping else YawStudy(model)
    learner.save(output/"yaw-00.npz")
    base_digest = install(robot)
    extension = (ROOT/"study_board.py").read_text()
    if mapping:
        extension += "\n"+(ROOT/"mapping_board.py").read_text()
    robot.execute(f"exec({extension!r},_pai_xrp)",timeout=5)
    try:
        baseline = _counts(call(robot,"['prepare_survey']()"))
        checks = stationary_window(robot, model, baseline, output)
        (output/"preflight.json").write_text(json.dumps(checks,indent=2)+"\n")
        last = checks[-1]
        print(f"20 Bluetooth checks passed · front {last['cm']:.1f} cm · both turn directions qualified.")
        print(f"One {seconds} s run. Up to 12 single-wheel turns, 28% effort, 100 ms each. No forward or arm command.")
        print("Keep clear and watch at the switch. Power OFF to stop immediately. A second USER tap cancels.")
        if input(f"Type {phrase} to arm this run or press Return to cancel. ").strip() != phrase:
            raise RuntimeError("Cancelled.")
        common = dict(**meta, **validate(data), profile="floor", program_sha256=base_digest,
                      extension_sha256=sha256(extension.encode()).hexdigest(), cadence=version("cadence-net"),
                      xrplib=robot.library, max_pulses=12, limit_ms=100, effort_limit_pct=28, coast_ms=160,
                      max_counts=360, window_s=seconds, training=["yaw","range"], steering_updates=False)
        append(data/"floor/approvals.jsonl",dict(common,time=utc(),mode="floor",requested=label,
                                                 phase="typed approval, pending USER",preview=last))
    except BaseException:
        call(robot,"['finish_survey']()")
        raise
    entry = dict(common,time=utc(),stand=False,approved=label,moves=[],holds=[],
                 used_counts=0,outcome="Unconfirmed")
    try:
        print("NOW gently tap and release USER straight down within 8 seconds. Move clear and stay by the switch.",flush=True)
        initial = decode(call(robot,f"[{begin!r}]({baseline!r})",timeout=11))
        if (initial["counts"] != baseline or abs(initial["yaw"]-last["yaw"]) > 1
                or abs(initial["cm"]-last["cm"]) > 3):
            raise ValueError("Setup changed during approval.")
        entry["armed_at"] = utc()
        monitor(robot,model,learner,stream,output,entry,initial,viewer)
        entry["outcome"] = "Observation window complete"
    except BaseException as exc:
        entry["error"] = str(exc)[:300]
        raise
    finally:
        try:
            call(robot,"['finish_survey']()")
            entry["shutdown_ack"] = True
        except Exception:
            entry["shutdown_ack"] = False
        print("End of study. Switch power OFF now.",flush=True)
        entry["ended_at"] = utc()
        (output/"result.json").write_text(json.dumps(entry,indent=2,allow_nan=False)+"\n")
        append(data/"floor/steps.jsonl", {k:v for k,v in entry.items() if k != "map"})
        if "map" in entry:
            write_svg(entry["map"],output/"map.svg")
    return entry


def main(*,mapping=False):
    if not sys.stdin.isatty():
        raise RuntimeError("Use an attended terminal.")
    if mapping:
        from mapping_run import restore, check as validate
        print("Cadence · 60 second Bluetooth mapping · simulation-trained steering and yaw")
    else:
        validate = verify
        print("Cadence · 5 minutes · Bluetooth only · supervised XRP floor study")
    validate(DATA)
    print("Arm secured. Motor 3 left, Motor R right. Flat enclosed floor, no seams, stairs or loose objects.")
    print("At least 50 cm clear all around. Leave the bin and wall in place. Stay at the switch for 60 seconds."
          if mapping else "At least 50 cm clear all around, flat wall 60–75 cm ahead. Stay at the switch for all five minutes.")
    print("Switch ON now if ready. Leave USER released. Wait 5 seconds without touching the robot.")
    if input("Type FLOOR CLEAR to check the sensors, or Return to cancel. ").strip() != "FLOOR CLEAR":
        raise RuntimeError("Cancelled.")
    model,transferred = restore(DATA) if mapping else (Steering.load(DATA/"steering/steering.npz"),None)
    session = str(time_ns())
    output = DATA/("mapping" if mapping else "study-5min")/session
    source = output/"source"
    source.mkdir(mode=0o700,parents=True)
    for name in ("survey_board","study_board","study_run","survey_run","survey_plan","yaw_study",
                 "survey_map","steering","sensor_stream","study_range","cadence_xrp/xrp_step",
                 "cadence_xrp/ble_guard","cadence_xrp/usb","cadence_xrp/bluetooth","sonar_map"):
        shutil.copyfile(ROOT/(name+".py"),source/(Path(name).name+".py"))
    if mapping:
        for name in ("mapping_board.py","mapping_run.py","sim_transfer.py"):
            shutil.copyfile(ROOT/name,source/name)
    viewer = None
    try:
        try:
            from study_view import StudyView
            viewer = StudyView(port=8795 if mapping else 8794)
            print("Read-only study view ·",viewer.url)
        except Exception:
            print("Viewer unavailable. Terminal logging continues.")
        with closing(StudyRange(output/"range")) as stream, reserve(DATA):
            validate(DATA)
            print("Connecting to the enrolled Bluetooth XRP. Keep still. Leave USER released.",flush=True)
            with XRP(DATA,mode="ble") as robot:
                result = checkout(robot,model,DATA,output,dict(session=session),stream,viewer,transferred=transferred)
                print(result["outcome"],"·",result["samples"],"samples ·",len(result["moves"]),"turns")
                if not result["shutdown_ack"]:
                    raise RuntimeError("Missing shutdown acknowledgement.")
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        raise SystemExit(f"Switch power OFF now. Session ended. {exc}")
