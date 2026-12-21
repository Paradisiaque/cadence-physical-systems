"""Battery-only, raised XRP checkout. Each invocation can issue one bounded command."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from cadence_xrp import XRPBrain
from cadence_xrp.attended import wheel_ports, wheel_wiring
from cadence_xrp.ble_guard import guarded_source
from cadence_xrp.connection import XRP
from cadence_xrp.guards import bounds_for, features, valid
from cadence_xrp.hardware import reserve, _counts
from cadence_xrp.usb import reading
from pilot import DATA, Pilot, evaluate
from supervised import first_mode, _permit_bounds

STEP = Path(__file__).parent/"cadence_xrp"/"xrp_step.py"
# Use the existing powered driver setup and fresh USER protocol. Cancel any
# inherited speed target and verify that neither counter changes pre-pulse.
SETUP = """
check_switch()
for _m in _wheel_pair():
    _m.set_speed(0)
    _m.set_effort(0)
check_switch()
def wheel_counts():
    return [m.get_position_counts() for m in _wheel_pair()]
prepare_wheels()
print('ready')
"""


def _read(robot, expression, timeout=2):
    return json.loads(robot.execute("print(_pai_xrp['json'].dumps("+expression+"))",timeout=timeout))


def _review(pilot, brain, row, action):
    if not valid(row) or row["powered"] is not True or row["button"] is not False:
        raise RuntimeError("Invalid sensor, power or USER state.")
    small = evaluate(pilot.brain, row)
    decision = brain.observe(row)
    label = "forward" if action == "forward" else "stop"
    if (not decision.qualified or decision.choice != label or not small["qualified"]
            or small["choice"] != label):
        raise RuntimeError(f"Both networks must settle on {label} for this test.")
    if action == "forward":
        _, bounds = _permit_bounds(pilot, row, small, first_wheel=True)
    elif action == "signal" and 15 <= row["cm"] <= 25:
        # Independent servo diagnostic. Both networks must request still wheels.
        # The operator requests the gesture. Never relabel a Stop demonstration.
        bounds = bounds_for(pilot.examples, row, "stop")
    else:
        raise RuntimeError("Servo test requires the taught stationary pose at 15–25 cm.")
    return decision, bounds


def checkout(robot, pilot, brain, action, journal):
    if robot.transport != "ble" or robot.library != "2.0.0" or action not in ("forward","signal"):
        raise RuntimeError("Expected the enrolled Bluetooth XRP, XRPLib 2.0.0 and a known test.")
    first = robot.sample()
    _review(pilot, brain, first, action)
    source = guarded_source(robot, STEP.read_text()) + SETUP
    if robot.execute(f"exec({source!r},_pai_xrp)",timeout=4) != "ready":
        raise RuntimeError("Wheel preparation not confirmed.")
    baseline = _counts(_read(robot,"_pai_xrp['wheel_counts']()"))
    for _ in range(5):
        packet, counts = _read(robot, "[_pai_xrp['sample'](),_pai_xrp['wheel_counts']()]")
        if _counts(counts) != baseline:
            raise RuntimeError("Unexpected encoder movement before approval.")
        preview = reading(packet)
        choice, _ = _review(pilot, brain, preview, action)
    print(f"Bluetooth verified. Five fresh matches at {preview['cm']:.2f} cm. Both networks chose {choice.choice}.")
    port, degrees = (1, 90) if action == "signal" else (0, 0)
    if action == "signal":
        print("Independent Servo 1 test. Confirm unloaded arm, clear travel to 90° and safe release after 300 ms.")
    else:
        print("One Forward pulse at 28% on both raised wheels for 100 ms, then zero.")
    print("Keep wheels raised, hands, hair and cables clear. Switch OFF at any sign of trouble.")
    if input(f"Type {action.upper()} to approve this one test, or Return to cancel. ").strip() != action.upper():
        raise RuntimeError("Cancelled.")
    print("NOW press and release USER within 8 seconds, then move clear.", flush=True)
    packet, counts = _read(robot,"[_pai_xrp['arm_once'](),_pai_xrp['wheel_counts']()]", timeout=11)
    if _counts(counts) != baseline:
        raise RuntimeError("Encoder movement while awaiting USER.")
    row = reading(packet)
    decision, bounds = _review(pilot, brain, row, action)
    args = repr((action,port,degrees,features(row),bounds,baseline))
    entry = dict(time=datetime.now(timezone.utc).isoformat(), transport="ble", wheel_ports=wheel_ports(),
                 action=action, servo_port=port or None, commanded_degrees=degrees or None,
                 preview=preview, row=row, decision=asdict(decision), outcome="Unconfirmed")
    try:
        result, final_counts = _read(robot, f"[_pai_xrp['run_once'](*{args}),_pai_xrp['wheel_counts']()]", timeout=3)
        print("Command returned. Switch motor power OFF now.", flush=True)
        pre, post, delta = result
        changes = [v-u for u,v in zip(baseline,_counts(final_counts),strict=True)]
        if action == "forward":
            delta = _counts(delta)
        elif delta is not None:
            raise ValueError("Unexpected arm packet.")
        entry.update(outcome="Command finished", before=reading(pre), after=reading(post),
                     delta_encoder_counts=delta, total_encoder_change=changes)
        if (action=="forward" and min(delta)<=0) or (action=="signal" and changes!=[0,0]):
            entry["warning"]="Unexpected wheel response. Inspect before another trial."
        print("Encoder changes (left, right)",changes,entry.get("warning",""))
        feedback=dict(entry["after"], previous=action, delta_encoder_counts=delta or changes,
                      commanded_degrees=degrees or None)
        entry["feedback_decision"]=asdict(brain.observe(feedback))
    finally:
        print(json.dumps(entry,allow_nan=False),file=journal,flush=True)
    return entry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["forward","signal"])
    args=parser.parse_args()
    if not sys.stdin.isatty():
        raise RuntimeError("Run in an attended terminal.")
    print("Bluetooth only · supervised raised bench · one command maximum")
    print(wheel_wiring())
    print("Battery operation only. Clean startup, no other controller, stable support, wheels free, arm clear.")
    print("Keep the switch accessible. Switch OFF to abort or immediately after the test.")
    if input("Type WHEELS CLEAR when ready, or Return to cancel. ").strip()!="WHEELS CLEAR":
        raise RuntimeError("Cancelled.")
    with reserve(DATA):
        pilot=Pilot(DATA/"stand")
        first_mode(pilot)
        brain=XRPBrain.load(DATA/"full"/"offline"/"stand"/"brain.npz")
        brain.reset()
        print("Connecting to the enrolled Bluetooth XRP. Leave USER released.",flush=True)
        with (DATA/"connection"/"bench.jsonl").open("a") as log, XRP(mode="ble") as robot:
            checkout(robot,pilot,brain,args.action,log)


if __name__=="__main__":
    try:
        main()
    except (KeyboardInterrupt,Exception) as exc:
        raise SystemExit(f"Switch motor power OFF now. Session ended. {exc}")
