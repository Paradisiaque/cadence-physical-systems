"""Cross-check the private BLE receipts against the Cadence checkpoints. Export allowed fields only."""
from hashlib import sha256
import json
from pathlib import Path
from cadence import Brain

from autonomy import digest
from survey_run import decode

HOME = Path(__file__).resolve().parent
SESSION = HOME/"data/roam/UNAVAILABLE_EXPORT_ROAM_SESSION"
PUBLIC = HOME.parents[1]/"experiments/006-xrp-autonomy"


def read(name):
    return [json.loads(s) for s in (SESSION/(name+".jsonl")).read_text().splitlines()]


def pick(d,keys):
    return {k:d[k] for k in keys.split()}


def sample(d):
    return pick(d,"left right cm powered button yaw counts") if d is not None else None


def require(ok):
    if not ok:
        raise ValueError("Inconsistent trial or archive")


def export(write=False):
    content = (SESSION/"result.json").read_bytes()
    require(sha256(content).hexdigest()=="UNAVAILABLE_PRIVATE_EVIDENCE")
    result = json.loads(content)
    require(result["transport"]=="ble" and result["shutdown_ack"] and result["complete"])
    for directory in (HOME,PUBLIC):
        require((SESSION/"source/autonomy.py").read_bytes()==(directory/"autonomy.py").read_bytes())
    require(result["extension_sha256"]==sha256((SESSION/"source/roam_board.py").read_bytes()).hexdigest())
    approvals = [json.loads(s) for s in (HOME/"data/floor/approvals.jsonl").read_text().splitlines()]
    steps = [json.loads(s) for s in (HOME/"data/floor/steps.jsonl").read_text().splitlines()]
    require([s for s in steps if s["session"]==SESSION.name]==[{k:v for k,v in result.items() if k!="map"}])
    require([s["requested"] for s in approvals if s["session"]==SESSION.name]==["roam"])
    def weights(i):
        return digest(Brain.load(SESSION/f"checkpoints/step-{i:02d}.npz",backend="cpu"))
    h = weights(0)
    summary = pick(result,"transport cadence xrplib program_sha256 extension_sha256 nursery_weights "
                          "complete shutdown_ack duration_ms origin used_counts travel_cm")
    require(h==result["nursery_weights"])
    summary["initial"] = sample(result["initial"])
    summary["polls"] = [dict(sample(r),**pick(r,"seq elapsed_ms")) for r in read("polls")]
    require(len(summary["polls"])==result["polls"]==106)
    summary["decisions"] = []
    for i,(d,dispatch,response,feedback) in enumerate(zip(result["decisions"],read("dispatch"),
                                                         read("responses"),read("feedback"),strict=True),1):
        require(d==feedback and all(d[k]==v for k,v in dispatch.items()))
        b,a,n,ms,reason = response["raw"]
        require(d["seq"]==response["seq"] and d["before"]==decode(b) and
                d["after"]==(decode(a) if a is not None else None) and d["drive_ms"]==ms and
                d["counts"]==n and d["reason"]==reason and h==d["weights_before"])
        h = weights(i)
        require(h==d["weights_after"])
        move = pick(d,"seq elapsed_ms choice forecast near probabilities weights_before residual steps "
                      "counts drive_ms reason returned_ms reward changed weights_after td_error dopamine done effects")
        summary["decisions"].append(dict(move,before=sample(d["before"]),after=sample(d["after"])))
    path = PUBLIC/"trace.json"
    if write:
        path.write_text(json.dumps(summary,allow_nan=False,indent=2)+"\n")
    require(json.loads(path.read_text())==summary)
    print(len(summary["polls"]),"polls,",len(summary["decisions"]),"BLE decisions verified through",h)


if __name__=="__main__":
    import sys
    export(sys.argv[1:]==["--write"])
