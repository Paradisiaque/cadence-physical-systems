"""One supervised BLE transfer validation with fresh stationary range windows."""
# Private evidence is omitted. Its comparison can never accept the placeholder.
from hashlib import sha256
from importlib.metadata import version
import json

from floor_history import status
from sim_transfer import load_yaw
from steering import Steering
from study_run import main, PROOF, PROOF_SHA, REJECTED, REJECTED_SHA

PRIOR = "UNAVAILABLE_PRIOR_SESSION"
PRIOR_SHA = "UNAVAILABLE_PRIVATE_EVIDENCE"
POLICY = "c39efba50c8dbc65fb82a9b56e3901f31cbc4b6ee864bfc73cac11716d4a6a49"
PREDICTOR = "0cc4d28636ba2091a19a68b594acbca264bbdc5fdf891f8fa6bb570744209c8b"


def check(data):
    history = status(data)
    if (history["attempts"],history["approvals"],history["reviewed_movements"]) != (4,4,1):
        raise RuntimeError("Review the completed floor history. No automatic repeat.")
    journals = list(map(json.loads,(data/"floor/steps.jsonl").read_text().splitlines()))
    approvals = list(map(json.loads,(data/"floor/approvals.jsonl").read_text().splitlines()))
    for i, (name, session, checksum) in enumerate((("steering",PROOF,PROOF_SHA),
            ("study-5min",REJECTED,REJECTED_SHA),("study-5min",PRIOR,PRIOR_SHA)),1):
        contents = (data/name/session/"result.json").read_bytes()
        original = json.loads(contents)
        if (sha256(contents).hexdigest()!=checksum or approvals[i]["session"]!=session
                or journals[i] != {k:v for k,v in original.items() if k!="map" or session!=PRIOR}):
            raise RuntimeError("Prior evidence changed.")
    path = data/"mapping/transfer-v2"
    report = json.loads((path/"report.json").read_text())
    if (not original["shutdown_ack"] or original["transport"]!="ble" or version("cadence-net")!="0.110.1"
            or not report["passed"] or report["grid_correct"]!=650 or report["yaw_correct"]!=75
            or sha256((path/"steering.npz").read_bytes()).hexdigest()!=POLICY
            or sha256((path/"yaw.npz").read_bytes()).hexdigest()!=PREDICTOR):
        raise RuntimeError("Unverified transfer.")
    return dict(transport="ble",surface=original["surface"],pilot=original["pilot"],
                wheel_ports=original["wheel_ports"],checkpoint_sha256=POLICY,yaw_sha256=PREDICTOR)


def restore(data):
    check(data)
    root = data/"mapping/transfer-v2"
    policy = Steering.load(root/"steering.npz")
    return policy,load_yaw(policy,root/"yaw.npz")


if __name__=="__main__":
    try:
        main(mapping=True)
    except (KeyboardInterrupt,Exception) as exc:
        raise SystemExit(f"Switch power OFF now. Mapping session ended. {exc}")
