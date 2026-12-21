"""Collect fresh read-only BLE round trips and evaluate the floor checkpoint.

Run from the lab. The viewer yields its lock briefly. No motor or servo code
is loaded. This record cannot by itself attest a past physical movement.
"""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import secrets
from time import monotonic_ns

from cadence_xrp import XRPBrain
from cadence_xrp.bluetooth import RX, TX, BluetoothXRP
from cadence_xrp.connection import XRP
from cadence_xrp.guards import matching_actions
from cadence_xrp.hardware import reserve
from cadence_xrp.usb import reading
from cadence_xrp.wheel_effort import readout
from pilot import Pilot, DATA, evaluate


def capture(robot, model, pilot):
    if not isinstance(robot,BluetoothXRP) or robot.transport != "ble":
        raise RuntimeError("Requires the verified Bluetooth interface.")
    token=secrets.token_hex(12)
    request="print(_pai_xrp['json'].dumps(['"+token+"',_pai_xrp['time'].ticks_ms(),_pai_xrp['sample']()]))"
    # Record only this transaction, never discovery, the address or chip identifier.
    started=datetime.now(timezone.utc).isoformat()
    start=monotonic_ns()
    reply=robot.execute(request,timeout=2)
    elapsed=(monotonic_ns()-start)/1e6
    echoed,board_ms,values=json.loads(reply)
    if token!=echoed or type(board_ms) is not int:
        raise ValueError("XRP did not return the expected marker and ticks.")
    row=reading(values)
    decision=readout(model,row)
    small=evaluate(pilot.brain,row)
    matches=sorted(matching_actions(pilot.examples,row))
    return dict(utc=started,request=request,reply=reply,round_trip_ms=round(elapsed,2),
                ticks_ms=board_ms,marker=token,reading=row,full=decision,pilot=small,
                nearby_lesson_labels=matches,actuator_request_sent=False)


def main():
    checkpoint=DATA/"floor"/"baseline"/"full.npz"
    pilot=Pilot(DATA)
    model=XRPBrain.load(checkpoint)
    with reserve(DATA), XRP(DATA,mode="ble") as robot:
        rows=[capture(robot,model,pilot) for i in range(5)]
        record=dict(description="Host application transcript of five sensor queries. No actuator commands.",
                    controller=robot.machine,XRPLib=robot.library,bleak=version("bleak"),
                    transport=robot.transport,selector="ble",usb_fallback=False,
                    transport_class=type(robot).__name__,client_class=type(robot.port.client).__name__,
                    rx_write_uuid=RX,tx_notify_uuid=TX,chunk_bytes=robot.port.chunk,
                    cadence_net=version("cadence-net"),full_checkpoint=str(checkpoint.relative_to(DATA)),
                    checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),samples=rows)
    if len({row["ticks_ms"] for row in rows})!=len(rows):
        raise RuntimeError("Repeated device ticks.")
    target=DATA/"connection"/datetime.now().strftime("ble-proof-%Y%m%d-%H%M%S.json")
    with target.open('x') as file:
        json.dump(record,file,allow_nan=False,indent=2)
    print(target.name, record["transport"],record["client_class"])
    for row in rows:
        print(row["ticks_ms"],row["reading"]["cm"],row["full"]["choice"],row["full"]["slots"],
              row["nearby_lesson_labels"],row["round_trip_ms"])


if __name__=="__main__":
    main()
