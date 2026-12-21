"""Attended bench trials only. No replay, model file or caller-supplied decision can drive."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from .attended import confirm_action, wheel_ports, wheel_wiring
from .connection import controller_identity, same_link
from .guards import allowed, bounds_for
from .hardware import XRP, _Session, power_off, reserve
from .network import OUTPUTS, XRPBrain, encode


def _now():
    return datetime.now(timezone.utc).isoformat()


def _records(data):
    path = Path(data)/"full"/"demonstrations.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    for row in rows:
        if (row.get("source") not in ("xrp-usb", "xrp-ble") or row.get("powered") is not False
                or row.get("button") is not False or row.get("imu") is None
                or row.get("delta_encoder_counts") is None or row.get("previous") is not None
                or not allowed(row.get("action"), row)):
            raise ValueError("Expected full power-off XRP demonstrations.")
        encode(row)
    return rows


def teach(action, data="data"):
    """Capture a fresh physical demonstration into the isolated full-network profile."""
    if action not in OUTPUTS:
        raise ValueError("Unknown label.")
    with power_off(data) as sample:
        rows = _records(data)
        row = sample()
        if not allowed(action, row):
            raise ValueError("Invalid distance for this demonstration.")
        row.update(action=action, source="xrp-"+sample.transport, time=_now())
        rows.append(row)
        bounds_for(rows, row, action)
        path = Path(data)/"full"/"demonstrations.json"
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2, allow_nan=False))
        tmp.replace(path)
        return row


def _wheel_check(session):
    """Detect the recorded silent-left / swapped-port cases without powering motors."""
    for index, name in enumerate(("left", "right")):
        start = session.sample()
        if start["powered"] or start["button"]:
            raise RuntimeError("Wheel check requires power off and USER released.")
        if input(f"With power OFF turn only the {name} wheel about ¼ turn. Release it, then Return. "):
            raise RuntimeError("Cancelled.")
        end = session.sample()
        changes = end["delta_encoder_counts"]
        print("Net encoder changes", changes)
        # 585 counts per revolution. Require a clear response on that side only.
        if (end["powered"] or end["button"] or abs(changes[index]) < 30 or changes[1-index] != 0):
            raise RuntimeError(f"Check {name} wheel attachment and encoder wiring. Keep power off.")


def _check(brain, rows, row, powered, expected=None):
    if row["powered"] is not powered or row["button"]:
        raise RuntimeError("Unexpected switch or USER state.")
    if row["delta_encoder_counts"] != [0, 0]:
        raise RuntimeError("Encoder movement before approval.")
    decision = brain.observe(row)
    action = decision.choice
    if not decision.qualified or not allowed(action, row):
        raise RuntimeError(decision.reason or "Range interlock.")
    if expected is not None and action != expected:
        raise RuntimeError(f"Proposal changed. Expected {expected}, received {action}.")
    bounds = bounds_for(rows, row, action)
    if action in ("forward", "left", "right"):
        if not 35 <= row["cm"] <= 55:
            raise RuntimeError("Use the 35–55 cm wheel test window.")
        bounds = (*bounds[:4], max(35, bounds[4]), min(55, bounds[5]))
    return decision, bounds


def _stable(session, brain, rows, powered, expected, count):
    for _ in range(count):
        row = session.sample()
        decision, _ = _check(brain, rows, row, powered, expected)
        expected = decision.choice
    print(f"{count} fresh matches for {expected} at {row['cm']:.2f} cm.")
    return expected


def _prepare(rows, brain):
    print("Clean startup only. Motor power OFF, level supported chassis, wheels free, arm unloaded.")
    print(wheel_wiring())
    print("Keep hands and cables clear, USB slack and switch accessible. Cancel if wiring is in doubt.")
    if input("Type WHEELS CLEAR after verifying the setup. ") != "WHEELS CLEAR":
        raise RuntimeError("Cancelled.")
    with XRP() as robot:
        identity = controller_identity(robot)
        session = _Session(robot)
        session.prepare()
        _wheel_check(session)
        if input("Show a taught Stop pose with power OFF. Press Return when steady. "):
            raise RuntimeError("Cancelled.")
        _stable(session, brain, rows, False, "stop", 10)
        if input("Show the desired taught action with power OFF. Press Return when steady. "):
            raise RuntimeError("Cancelled.")
        action = _stable(session, brain, rows, False, None, 10)
        if action == "stop":
            raise RuntimeError("Cadence chose Stop. No movement.")
        token = session.pause()
    return identity, token, action


def _dispatch(session, brain, rows, action, log):
    port, degrees = confirm_action(action)
    row = session.arm_once()
    decision, bounds = _check(brain, rows, row, True, action)
    entry = dict(time=_now(), approved=action, transport=getattr(session.robot,"transport","usb"), wheel_ports=wheel_ports(), row=row, decision=asdict(decision),
                 servo_port=port or None, commanded_degrees=degrees or None, outcome="Unconfirmed")
    try:
        before, after = session.run_once(action, port, degrees, row, bounds)
        print("Switch power OFF now before inspecting the XRP.", flush=True)
        entry.update(outcome="Command finished", before=before, after=after)
        # The post-action settle consumes the measured response. It is never dispatched.
        entry["feedback_decision"] = None if "sensor_error" in after else asdict(brain.observe(after))
        expected = OUTPUTS[action][:2]
        counts = after["delta_encoder_counts"]
        if any((count <= 0 if on else count != 0) for on, count in zip(expected, counts)):
            entry["warning"] = "Unexpected encoder response. Inspect the drive before another trial."
    finally:
        print(json.dumps(entry, allow_nan=False), file=log, flush=True)
    return entry


def trial(data="data"):
    """Refit from physical labels under the lab lock, run at most one action and log feedback."""
    if not sys.stdin.isatty():
        raise RuntimeError("An attended terminal is required.")
    with reserve(data):
        rows = _records(data)
        labels = {row["action"] for row in rows}
        if "stop" not in labels or len(labels) < 2:
            raise RuntimeError("Teach Stop and a second action with full telemetry first.")
        brain = XRPBrain.fit(rows)
        with (Path(data)/"full"/"steps.jsonl").open("a") as log:
            identity, token, action = _prepare(rows, brain)
            try:
                print("Connection paused. Check clearance. Switch power ON only if ready. Switch OFF to abort.")
                if input("Wait two seconds, then press Return alone. "):
                    raise RuntimeError("Cancelled.")
                time.sleep(1.5)
                with same_link(identity), XRP() as robot:
                    if controller_identity(robot) != identity:
                        raise RuntimeError("Controller or connection changed.")
                    session = _Session(robot)
                    session.resume(token)
                    _stable(session, brain, rows, True, action, 3)
                    return _dispatch(session, brain, rows, action, log)
            except BaseException:
                print("Switch motor power OFF now. Inspect the XRP before another trial.", flush=True)
                raise
