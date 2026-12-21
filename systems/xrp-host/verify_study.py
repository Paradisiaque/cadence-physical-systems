"""Read-only local evidence checks for the completed Bluetooth study."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from cadence import Brain
from cadence_xrp.ble_guard import guarded_source
from steering import Steering
from yaw_study import YawStudy

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
RUN = DATA/"study-5min/UNAVAILABLE_PRIOR_SESSION"
PUBLIC = ROOT.parents[1]/"experiments/003-xrp-learning/raw"


def require(value, why):
    if not value:
        raise ValueError(why)


def lines(path):
    return list(map(json.loads,path.read_text().splitlines()))


def verify():
    result = json.loads((RUN/"result.json").read_text())
    src = RUN/"source"
    prefix = (src/"xrp_step.py").read_text().split("def run_once(")[0]
    program = guarded_source(SimpleNamespace(transport="ble"),prefix+"\n_user_pin = board.button\n")
    program += "\n"+(src/"survey_board.py").read_text()
    require(sha256(program.encode()).hexdigest()==result["program_sha256"], "Base program differs")
    require(sha256((src/"study_board.py").read_bytes()).hexdigest()==result["extension_sha256"],
            "Study extension differs")
    checkpoint = DATA/"steering/steering.npz"
    require(sha256(checkpoint.read_bytes()).hexdigest()==result["checkpoint_sha256"],"Steering checkpoint differs")
    model = Steering.load(checkpoint)
    study = YawStudy(model)
    feedback = lines(RUN/"feedback.jsonl")
    commands = lines(RUN/"dispatch.jsonl")
    require(result["moves"]==feedback and result["shutdown_ack"] is True, "Session incomplete")
    for i,(d,f) in enumerate(zip(commands,feedback,strict=True)):
        prediction = study.predict(d["reading"],d["error_deg"])
        require(prediction==d["prediction"],"Dispatch forecast mismatch")
        require(all(f[k]==v for k,v in d.items() if k!="outcome"),"Response mismatch")
        vote = model.decide(d["reading"],d["error_deg"])
        require(all(d["decision"][k]==v for k,v in vote.items() if k!="settle_ms"),"Steering vote mismatch")
        outcome = study.observe(f["after"]["yaw"]-f["before"]["yaw"])
        require(outcome==f["learning"], "Yaw update mismatch")
        for n,key in ((i,"before_sha256"),(i+1,"after_sha256")):
            brain = Brain.load(RUN/f"yaw-{n:02d}.npz",backend="cpu")
            require(sha256(brain.brain.weights.tobytes()).hexdigest()==outcome[key], "Weight digest mismatch")
    timeline = lines(RUN/"timeline.jsonl")
    public = lines(PUBLIC/"timeline.jsonl")
    for local,released in zip(timeline,public,strict=True):
        for k in ("left","right","cm","counts","yaw","powered","button"):
            require(local["reading"][k]==released["reading"][k],"Measurement mismatch")
        require(all(local["forecast"][k]==v for k,v in released["forecast"].items()),"Forecast mismatch")
    print(f"Verified both board program hashes, original steering file, {len(feedback)} issued votes, "
          f"{len(feedback)+1} yaw checkpoints and {len(timeline)} paired local and public observations.")


if __name__=="__main__":
    verify()
