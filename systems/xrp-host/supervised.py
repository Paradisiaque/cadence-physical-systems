"""Optional, operator-approved, single physical action. Never imported by the dashboard."""
from datetime import datetime,timezone
import argparse
import fcntl
import json
import time
import sys

from cadence_xrp.attended import CLEAR_WHEELS, confirm_action, wheel_ports, wheel_wiring
from cadence_xrp.connection import controller_identity, same_link
from cadence_xrp.ble_guard import guarded_source

import preflight
from action_feed import ActionFeed
from pilot import DATA, Pilot, evaluate, allowed, features
from pose_guard import bounds_for
from xrp import BASE, XRP, reading


def permit(pilot,row,answer):
    """Require a familiar pose, a learned action, a separate range gate and power."""
    return _permit_bounds(pilot,row,answer)[0]


def _permit_bounds(pilot,row,answer,first_wheel=False):
    action=answer["choice"]
    if not answer["qualified"] or not allowed(action,row):
        raise RuntimeError("Invalid sensor data, unsettled proposal or range interlock.")
    if action=="stop":
        raise RuntimeError("Cadence chose Stop.")
    if row["button"] or not row["powered"]:
        raise RuntimeError("Check the motor switch, batteries and USER button.")
    if not pilot.counts()["stop"]:
        raise RuntimeError("Teach Stop before a physical trial.")
    limits=bounds_for(pilot.examples,row,action)
    if first_wheel:
        low,high=preflight.ZONES["forward"]
        if action!="forward" or not low<=row["cm"]<=high:
            raise RuntimeError("First trial requires Forward in the 35–55 cm window.")
        # The board must stay within both the raw demonstration and test window.
        limits=(*limits[:4],max(low,limits[4]),min(high,limits[5]))
    return action,limits


def first_mode(pilot,multi_action=False):
    if not preflight.profile(pilot):
        if multi_action and pilot.counts()["stop"] and any(
                pilot.counts()[a] for a in ("left","right","signal")):
            return False
        raise RuntimeError("First wheel mode needs just Stop and Forward. Review the wheel check page.")
    if not all(preflight.verified(pilot,strict=True).values()):
        raise RuntimeError("Verify both poses with this model at http://127.0.0.1:8791/prep first.")
    return True


def check_support(pilot,robot,*,floor=None):
    if floor is not None:
        print("Keep motor power OFF. Use the calibrated level floor, away from steps, edges and traffic.")
        print("Keep people, pets and obstacles clear. Leave the flat target stationary near 43 cm.")
        print("Route the slack USB cable behind the XRP, away from the wheels. Mark the start beside it.")
        if floor.metadata.get("surface") == "wood-tile-original":
            print("Both wheels and the front support need a continuous flat path clear of raised seams.")
    else:
        print("Keep motor power OFF. Secure the chassis with both wheels free in the air.")
    print("Use a fresh startup with no other programs or startup motion. Cancel if unsure.")
    print(wheel_wiring())
    print("Check encoders and USB slack. Keep the arm clear and switch reachable.")
    print("After five matches, the program will clear both wheel outputs with power OFF.")
    phrase="FLOOR CLEAR" if floor is not None else "WHEELS CLEAR"
    if input(f"Type {phrase} to confirm this setup, or Return to cancel. ").strip()!=phrase:
        raise RuntimeError("Cancelled.")
    for i in range(5):
        current=robot.sample()
        if current["powered"] is not False or current["button"] is not False:
            raise RuntimeError("Start with motor power OFF and USER released.")
        proposal=evaluate(pilot.brain,current)
        low,high=preflight.ZONES["forward"]
        if (not proposal["qualified"] or proposal["choice"]!="forward"
                or not low<=current["cm"]<=high):
            raise RuntimeError("No steady Forward match. Check the target, support and sensor readings with power off.")
        bounds_for(pilot.examples,current,"forward")
        if floor is not None:
            floor.forward(current)
        if i<4:
            time.sleep(.1)
    if robot.execute("exec("+repr(CLEAR_WHEELS)+",_pai_xrp)",timeout=3)!="wheels at zero":
        raise RuntimeError("Zero effort was not confirmed. Keep motor power off.")
    print("Five Forward matches. Zero effort requested on both wheels.")


def attended_trial(pilot,learning=None,*,balance=None,floor=None):
    # The battery switch can invalidate the Mac's USB serial handle.
    # Close it *before* the power transition. Keep the shared motion lock
    # exclusively held. Never reopen or retry after an action is approved.
    with XRP() as off:
        identity=controller_identity(off)
        print("Connection",getattr(off,"transport_note","USB"))
        if floor is None:
            check_support(pilot,off)
        else:
            if learning is not None or balance is not None or pilot is not floor.pilot:
                raise RuntimeError("The floor trial must use its calibrated floor policy alone.")
            check_support(pilot,off,floor=floor)
    print("Connection paused for the power change. Leave the USB cable connected.")
    if floor is None:
        print("Keep both wheels raised and hands, hair and cables clear. Cut power if anything moves early.")
    else:
        print("Keep the floor path clear. Switch OFF immediately on early motion, errors or after this pulse.")
    print("Switch motor power ON only when ready. Wait two seconds and leave USER released.")
    if input("Press RETURN once, without typing anything. Wait for the next prompt. "):
        raise RuntimeError("Cancelled at the power check. The prompt requires an empty Return.")
    print("Reconnecting and checking the same XRP. No wheel command yet.",flush=True)
    time.sleep(1.5)
    with same_link(identity), XRP() as powered:
        if controller_identity(powered)!=identity:
            raise RuntimeError("Controller or connection changed.")
        for _ in range(3):
            row=powered.sample()
            decision=evaluate(pilot.brain,row)
            _permit_bounds(pilot,row,decision,first_wheel=True)
            if floor is not None:
                floor.forward(row)
        print("Same XRP verified. Three fresh powered readings matched Forward.")
        if floor is not None:
            return run(pilot,powered,first_wheel=True,floor=floor)
        if balance is not None:
            return run(pilot,powered,first_wheel=True,balance=balance)
        if learning is None:
            return run(pilot,powered,first_wheel=True)
        return run(pilot,powered,first_wheel=True,learning=learning)


def run(pilot,robot,first_wheel=False,learning=None,*,balance=None,floor=None):
    with ActionFeed(DATA, len(pilot.examples)) as feed:
        return _run(pilot,robot,feed,first_wheel,learning,balance=balance,floor=floor)


def _run(pilot,robot,feed,first_wheel=False,learning=None,*,balance=None,floor=None):
    current=robot.sample()
    proposal=evaluate(pilot.brain,current)
    print("Reading",current,"\nCadence proposal",proposal["choice"])
    requested,_=_permit_bounds(pilot,current,proposal,first_wheel)
    stand=pilot.folder==DATA/"stand"
    # Keep the original raised journal and the global USB lock intact.
    # Floor approvals and outcomes must never enter raised-wheel memory.
    profile_dir=DATA/("stand" if stand else "floor")
    journal=(DATA if stand else profile_dir)/"steps.jsonl"
    distance = floor is not None and floor.distance_mode
    study={}
    if getattr(robot,"transport",None)=="ble":
        study["transport"]="ble"
    if floor is not None:
        if (stand or not first_wheel or requested!="forward" or pilot is not floor.pilot
                or balance is not None or learning is not None):
            raise RuntimeError("Invalid floor test mode.")
        study.update(**floor.metadata,full_preview=floor.forward(current))
    if not stand:
        study.update(profile="floor",session=feed.session)
        if requested=="forward" and not distance:
            study.update(trim=0,effort_pct=[28,28],duration_ms=100,coast_ms=160)
    if stand and first_wheel and balance is None and learning is None:
        # Record the board's default Forward settings in both journals.
        # The untrimmed command still uses the original five arguments.
        study.update(session=feed.session, fixed_baseline=True, trim=0,
                     effort_pct=[28,28], duration_ms=100, coast_ms=160)
        print("Fixed baseline. Left 28%, right 28%. No wheel learning.",flush=True)
    if balance is not None:
        from balance import effort
        if not (first_wheel and stand and requested=="forward" and learning is None):
            raise RuntimeError("Balancing requires a separate supported Forward trial.")
        balance.begin(feed.session,current,requested,wheel_ports())
        trim=balance.trim
        study.update(session=feed.session, trim=trim,
                     effort_pct=effort(trim), duration_ms=100, coast_ms=160)
        if balance.full_readout:
            study.update(full_run=balance.run,full_preview=balance.preview)
            if getattr(balance, "memory_mode", False) is True:
                study["memory_mode"]=True
        else:
            study.update(balance_run=balance.run)
    if learning is not None:
        if not (stand and first_wheel):
            raise RuntimeError("Learning is restricted to the raised Forward check.")
        # One independent sample before approval. The study cannot select a command.
        study["session"]=feed.session
        learning.begin(feed.session,current,requested,wheel_ports())
        print("Learning copy also chose Forward. Waiting for one measured outcome.",flush=True)
    feed.mark("preview", action=requested, row=current, decision=proposal, stand=stand, wheel_ports=wheel_ports())
    if floor is not None:
        port,degrees=floor.confirm()
    elif balance is None:
        port,degrees=confirm_action(requested)
    else:
        port,degrees=confirm_action(requested,effort_pct=study["effort_pct"])
    # A typed approval is intent only. The command and result are journaled separately.
    if not stand:
        profile_dir.mkdir(exist_ok=True)
    with (profile_dir/"approvals.jsonl").open("a") as f:
        print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),
                              mode=profile_dir.name,requested=requested,preview=current,wheel_ports=wheel_ports(),
                              phase="typed approval, pending USER",**study)),file=f)
    source=(BASE/"cadence_xrp"/"xrp_step.py").read_text()
    if distance:
        prelude, marker, _ = source.partition("def run_once(")
        if not marker:
            raise RuntimeError("Wheel preparation source changed.")
        source = prelude + (BASE/"floor_distance_step.py").read_text()
    if requested!="signal":
        # After the power change the controller may need to load drivers again.
        # Do this before the physical handshake, never inside its time budget.
        print("Checking both encoders. Wait for the USER prompt.",flush=True)
        source+="\nprepare_wheels()\n"
    source=guarded_source(robot,source)
    robot.execute("exec("+repr(source)+",_pai_xrp)",timeout=4)
    feed.mark("waiting", servo_port=port or None, degrees=degrees or None)
    print("Tap and release USER within 8 seconds. Move your hands clear. Switch power off to abort.",flush=True)
    raw=robot.execute("print(_pai_xrp['json'].dumps(_pai_xrp['arm_once']()))",timeout=11)
    row=reading(json.loads(raw))
    decision=evaluate(pilot.brain,row)
    confirmed,bounds=_permit_bounds(pilot,row,decision,first_wheel)
    if confirmed!=requested:
        raise RuntimeError("The proposal changed. No command sent.")
    args=(requested,port,degrees,features(row),bounds)
    if floor is not None:
        study["full_decision"]=floor.forward(row)
    if balance is not None:
        if balance.full_readout:
            study["full_decision"]=balance.verify_armed(row)
            if study["full_decision"]["trim"] != trim:
                raise RuntimeError("The full model changed the approved trim.")
        args+=(None,trim)
    args=repr(args)
    routine = "run_distance_once" if distance else "run_once"
    cmd="print(_pai_xrp['json'].dumps(_pai_xrp['"+routine+"'](*"+args+")))"
    entry={"time":datetime.now(timezone.utc).isoformat(),"stand":stand,"approved":requested,"row":row,
           "wheel_ports":wheel_ports(),
           "decision":decision,"servo_port":port,"degrees":degrees,"outcome":"Unconfirmed",**study}
    try:
        # Queue only. This marker records the attempt, before any board acknowledgement.
        feed.mark("dispatch", row=row, decision=decision, issued_at=entry["time"])
        reply=json.loads(robot.execute(cmd,timeout=3))
        if distance:
            pre,post,counts,telemetry=reply
            entry.update(telemetry=telemetry, encoder_cutoff_reached=telemetry["reason"]=="target")
        else:
            pre,post,counts=reply
        if not stand or learning is not None or balance is not None or study.get("fixed_baseline"):
            entry["returned_at"]=datetime.now(timezone.utc).isoformat()
        entry.update(outcome="Command finished",before=reading(pre),after=reading(post),
                     delta_encoder_counts=counts)
        feed.mark("finished", before=entry["before"], after=entry["after"], counts=counts)
    except Exception as exc:
        entry["error"]=str(exc)[:300]
        raise
    finally:
        with journal.open("a") as f:
            print(json.dumps(entry,allow_nan=False),file=f)
    print("Single command complete. Switch motor power OFF now before inspecting the robot.",flush=True)
    if distance:
        print("Stop reason", telemetry["reason"], "after", telemetry["drive_ms"], "ms. No further movement.")
        print("With power off, measure travel from your start mark and check for drift.")
    print("Before",entry["before"],"\nAfter",entry["after"],"\nEncoder changes [left, right]",counts)
    return entry


def main():
    if not sys.stdin.isatty():
        raise RuntimeError("Run this from an attended terminal.")
    parser=argparse.ArgumentParser(description="Attended, single-action XRP check")
    parser.add_argument("--multi-action",action="store_true",
                        help="Use a later policy with steering or a signal lesson.")
    parser.add_argument("--stand",action="store_true",help="Use the separate raised-wheel policy for one Forward pulse.")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--floor-first",action="store_true",help="One attended surface-01 floor baseline, no trim or training.")
    mode.add_argument("--floor-5cm",action="store_true",help="One supervised 5 cm floor attempt with encoder feedback.")
    mode.add_argument("--tile-5cm",action="store_true",help="Same attempt on verified flat wood with the original profile.")
    mode.add_argument("--learn",action="store_true",help="Update a separate Cadence copy after one confirmed raised pulse.")
    mode.add_argument("--balance",action="store_true",help="Use one verified Cadence trim and learn from the wheel counts.")
    mode.add_argument("--full-learning",action="store_true",help="Use XRPBrain for one verified effort adjustment and one lesson.")
    mode.add_argument("--memory-learning",action="store_true",help="Use the five measured outcomes for one verified XRPBrain pulse.")
    options=parser.parse_args()
    floor_mode = options.floor_first or options.floor_5cm or options.tile_5cm
    if floor_mode and (options.stand or options.multi_action):
        raise RuntimeError("Floor trials cannot use a stand or multi-action profile.")
    if (options.learn or options.balance or options.full_learning or options.memory_learning) and not options.stand:
        raise RuntimeError("Wheel learning requires --stand.")
    if options.stand and options.multi_action:
        raise RuntimeError("Stand mode supports the first wheel check only.")
    DATA.mkdir(exist_ok=True)
    with (DATA/"motion.lock").open("a+") as gate:
        deadline=time.monotonic()+2
        while True:
            try:
                fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=deadline:
                    raise RuntimeError("Another session is using the XRP. Finish that session first.")
                time.sleep(.05)
        if floor_mode:
            from floor_trial import FirstFloor, DistanceFloor, TileDistanceFloor
            if options.tile_5cm:
                floor=TileDistanceFloor(DATA)
            elif options.floor_5cm:
                floor=DistanceFloor(DATA)
            else:
                floor=FirstFloor(DATA)
            first_mode(floor.pilot)
            print("Verified floor",floor.metadata["surface"],"with both models on Stop and Forward.")
            time.sleep(2.6)
            attended_trial(floor.pilot,floor=floor)
            return
        pilot=Pilot(DATA/"stand" if options.stand else DATA)
        print("Policy:", "Wheels up · bench only" if options.stand else "Original surface")
        if not pilot.examples:
            raise RuntimeError("Teach the navigation network first. No movement.")
        first=first_mode(pilot,options.multi_action)
        # The local viewer yields its serial connection to this operator session.
        time.sleep(2.6)
        if options.balance or options.full_learning or options.memory_learning:
            if options.memory_learning:
                from memory_learning import MemoryStudy
                study=MemoryStudy(pilot)
                info=study.history[-1]["evidence"]
                print("XRPBrain · last five movements · one supervised pulse")
                print("Same effort matches",info["comparable"],"left leads",info["left_ahead"],"right leads",info["right_ahead"])
            elif options.full_learning:
                from full_learning import FullWheelStudy
                study=FullWheelStudy(pilot)
                print("Full XRPBrain · 278 neurons · measured wheel feedback")
            else:
                from balance import BalanceStudy
                study=BalanceStudy(pilot)
            left,right=study.effort
            print(f"Cadence proposes one 100 ms pulse at left {left}% and right {right}%.")
            entry=attended_trial(pilot,balance=study)
            result=study.finish(entry)
            print("Saved one wheel lesson.",result["id"])
            if options.full_learning or options.memory_learning:
                print("Synapses changed",result["changed"],"of 8176.")
                print("Saved pose checks",result["checks"])
                if options.memory_learning:
                    info=result["evidence"]
                    print("Updated five-movement window. Same effort matches",info["comparable"],
                          "left leads",info["left_ahead"],"right leads",info["right_ahead"])
            print("Next proposed effort in percent [left, right]",result["next"] or "Review required.")
            print("Keep power OFF. No further motion in this session.",flush=True)
        elif options.learn:
            from wheel_learning import WheelLearning
            learning=WheelLearning(pilot)
            entry=attended_trial(pilot,learning)
            # Both USB handles are now closed. No feedback can trigger another action.
            result=learning.finish(entry)
            print("Wheel agreement reward",round(result["reward"],4))
            print("Cadence value for this pose",round(result["value_before"],4),
                  "→",round(result["value_after"],4))
            print("Changed synaptic efficacies",result["changes"]["efficacy"]["changed"])
            print("Saved-pose replay",result["checks"])
            print("Learning copy saved separately. Driving policy unchanged. Keep motor power OFF.")
        elif first:
            attended_trial(pilot)
        else:
            with XRP() as robot:
                run(pilot,robot)


def record_exit(exc):
    """Capture failures before the action feed starts. Never collect typed replies."""
    row=dict(time=datetime.now(timezone.utc).isoformat(),stand="--stand" in sys.argv,
             error=type(exc).__name__,reason=str(exc)[:300])
    try:
        with (DATA/"session-exits.jsonl").open("a") as log:
            print(json.dumps(row),file=log)
    except OSError:
        pass


if __name__=="__main__":
    try:
        main()
    except (Exception,KeyboardInterrupt) as exc:
        print("Session ended.",exc,"\nSwitch motor power off. Check the robot before another trial.",flush=True)
        record_exit(exc)
        sys.exit(1)
