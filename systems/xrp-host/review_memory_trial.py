"""Record observations for a completed raised-wheel memory trial. No actuator commands."""
from datetime import datetime
from importlib.metadata import version
import json
import sys
import time
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from balance import _read, _require, _steps
from memory_learning import replay
from pilot import DATA, Pilot
from preflight import identity


def off_frames():
    result = []
    for _ in range(3):
        with urlopen("http://127.0.0.1:8791/prep/state",timeout=3) as response:
            s = json.load(response)
        _require(s["stand"] and s["connected"] and s["powered"] is False
                 and s["button"] is False and 0 <= s["age_ms"] < 500
                 and (not result or s["frame"] > result[-1]["frame"]),
                 "Need fresh power-off frames on the raised dashboard.")
        result.append({k:s[k] for k in ("time","frame","stand","connected","powered","button","age_ms")})
        time.sleep(.25)
    return result


def review():
    p = Pilot(DATA/"stand")
    steps = _steps(p)
    n = len(steps)-1
    dest = p.folder/f"trial-{n:03d}.json"
    _require(not dest.exists(), "No new unreviewed trial.")
    history = replay(p)
    info = history[-1]
    s = info["step"]
    _require(info["origin"] == "live" and s == steps[-1], "Expected a completed live memory lesson.")
    print("Trial",n,"at",s["time"],"encoder changes",s["delta_encoder_counts"])
    print("Leave motor power OFF. Confirm the MOT light is out. Any anomaly requires inspection.")
    if not sys.stdin.isatty() or input("If both wheels turned forward and stopped, type BOTH STOPPED. Otherwise press Return. ") != "BOTH STOPPED":
        raise ValueError("No positive observation recorded. Review the hardware and journal.")
    frames = off_frames()
    event = _read(DATA/"action-view.json")
    approval = json.loads((p.folder/"approvals.jsonl").read_text().splitlines()[-1])
    _require(event["session"] == approval["session"] == s["session"] and event["phase"] == "finished"
             and event["counts"] == s["delta_encoder_counts"] and event["issued_at"] == s["time"]
             and steps == _steps(p) and frames[0]["time"] > s["returned_at"], "Stale report.")
    date = datetime.fromisoformat
    def latency(key):
        return round((date(info[key])-date(s["returned_at"])).total_seconds()*1000,3)
    l, r = s["delta_encoder_counts"]
    doc = dict(trial=n,application="Five-movement XRPBrain wheel learning",
               date_local=date(s["time"]).astimezone(ZoneInfo("America/New_York")).isoformat(),
               cadence_net=version("cadence-net"),cadence_xrp=version("cadence-xrp"),
               checkpoint=identity(p),floor_checkpoint=identity(Pilot()),wheel_ports=s["wheel_ports"],
               requested_effort=[v/100 for v in s["effort_pct"]],requested_duration_ms=s["duration_ms"],
               post_zero_wait_ms=s["coast_ms"],approval=approval,completed_attempt=s,viewer_event=event,
               operator_observation="Both wheels turned forward and stopped, power off",post_trial_usb=frames,
               update_file=f"memory-learning/{info['id']}/update.json",candidate_sha256=info["sha256"],
               learn_ms=info["learn_ms"],feedback_latency_ms=latency("learned_at"),report_ready_ms=latency("time"),
               gap_counts=abs(l-r),tolerance_counts=2,proposed_next_pct=info["next"],
               memory_before=history[-2]["memory"],memory_after=info["memory"],evidence=info["evidence"],
               exposure="Single raised pulse. Net encoder counts include coast.")
    with dest.open("x") as out:
        print(json.dumps(doc,indent=2,allow_nan=False),file=out)
    replay(p, require_observation=True)
    print("Recorded",dest,"Keep motor power off.")


if __name__ == "__main__":
    review()
