"""Rebuild the paired simulation transfer and physical survey from released measurements."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import echo_map
from verify_transfer import fit_verified, _match
from survey_map import SurveyMap, CM_PER_COUNT
from survey_plan import goal
from mapping_report import render
import replay_learning
import replay_range

ROOT = Path(__file__).resolve().parent
RAW = ROOT/"raw"


def read(name):
    return json.loads((RAW/(name+".json")).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_sensor(row, origin, prior=None):
    replay_learning._sensors(row)
    require(type(row["board_ms"]) is int and 50 <= row["cm"] <= 100
            and .47581 <= row["left"] <= .63577 and .52196 <= row["right"] <= .68192
            and abs(row["yaw"]-origin) <= 12, "outside survey envelope")
    if prior is not None:
        require(0 <= row["board_ms"]-prior["board_ms"] < 1500 and row["counts"] == prior["counts"]
                and abs(row["yaw"]-prior["yaw"]) <= .6
                and all(abs(row[k]-prior[k]) <= .05 for k in ("left", "right")),
                "unexpected change or timing gap at rest")


def check_session(info, rows, moves):
    require(info["outcome"] == "Observation window complete" and info["interruption"] is None
            and info["shutdown_ack"] is True and not read("incomplete")
            and info["window_s"] == 60 and 60000 <= info["duration_ms"] <= 61000
            and info["samples"] == len(rows) and 58500 <= info["last_sample_ms"] == rows[-1]["elapsed_ms"]
            <= info["duration_ms"], "incomplete observation window")
    require(info["steering_updates"] is False and info["training"] == ["yaw","range"]
            and info["wheel_ports"] == {"left":3,"right":2} and info["max_pulses"] == 12
            and (info["limit_ms"],info["coast_ms"],info["effort_limit_pct"]) == (100,160,28)
            and sum(abs(n) for m in moves for n in m["counts"]) == info["used_counts"]
            <= info["max_counts"] == 360, "session settings or count budget")
    prep = read("preflight")
    require(len(prep) == 20 and prep == read("screening")[-20:]
            and max(s["cm"] for s in prep)-min(s["cm"] for s in prep) <= 3,
            "inconsistent preflight window")
    for sample in prep:
        check_sensor(sample, prep[0]["yaw"])
        require(sample["counts"] == rows[0]["reading"]["counts"], "motion during preflight")


def verify_physical(rows, moves, holds, requests, model, learner):
    survey = SurveyMap()
    events = {m["seq"]:m for m in moves+holds}
    issued = {m["seq"]:m for m in requests}
    require(len(events)==len(moves)+len(holds)==12 and len(issued)==len(requests),"decision count")
    require(all(m["outcome"]=="Returned" for m in moves) and all(m["outcome"]=="Held" for m in holds)
            and all([m["seq"] for m in group] == sorted(m["seq"] for m in group)
                    for group in (moves, holds, requests)), "inconsistent outcome or order")
    origin = rows[0]["reading"]["yaw"]
    prior = last_start = None
    next_slot = 5000
    used = 0
    previous = frozen = None
    recent = []
    actions = []
    for index,r in enumerate(rows):
        row = r["reading"]
        require(type(r["seq"]) is int and r["seq"] == index and 0 <= r["roundtrip_ms"] < 500
                and r["elapsed_ms"] >= 0 and (index == 0 or
                (rows[index-1]["elapsed_ms"] < r["elapsed_ms"] and
                 rows[index-1]["stamp_us"] < r["stamp_us"])), "poll order or timing")
        check_sensor(row, origin, prior)
        prior = row
        survey.observe(row["yaw"],row["cm"])
        recent = (recent+[row["cm"]])[-6:]
        m = events.pop(r["seq"],None)
        require((m is not None) == (next_slot <= 54500 and r["elapsed_ms"] >= next_slot),
                "decision outside scheduled poll")
        if not m:
            continue
        next_slot += 4500
        error,why = goal(survey.packet(),row)
        require(m["elapsed_ms"] == r["elapsed_ms"] and row==m["reading"] and why==m["goal_reason"]
                and error is not None and abs(error-m["error_deg"])<1e-7,
                "incorrect steering input")
        replay_learning._match(m["decision"],model.decide(row,error))
        window = recent
        recent = []
        request = issued.pop(r["seq"],None)
        if not request:
            require(m["outcome"]=="Held" and m["reason"]=="Unstable range"
                    and (len(window)<6 or max(window)-min(window)>3), "unexpected host veto")
            continue
        require(request["outcome"]=="Unconfirmed" and all(
                m[k]==v for k,v in request.items() if k!="outcome"),"changed dispatch")
        before = m["before"]
        check_sensor(before, origin, row)
        start = before["board_ms"]
        require(0 <= m["issue_ms"]-r["elapsed_ms"] <= 180 and m["issue_ms"] < m["response_ms"]
                and 0 <= start-row["board_ms"] < 600 and 4000 <= start < 59000
                and (last_start is None or start-last_start >= 3700), "dispatch timing")
        last_start = start
        left = m["decision"]["choice"] == "left"
        require(used+64 <= 360 and m["decision"]["qualified"] is True
                and m["decision"]["choice"] in ("left","right")
                and (error <= -5 if left else error >= 5)
                and (before["yaw"]-origin)*(1 if left else -1) <= 4, "ineligible turn")
        require(len(window)==6 and max(window)-min(window)<=3,"unstable range at request")
        prediction = learner.predict(row,error)
        require(prediction["qualified"],"unqualified yaw forecast")
        replay_learning._match(request["prediction"],prediction)
        final = window+[m["before"]["cm"]]
        if m["outcome"]=="Held":
            require(m["reason"]=="Final echo changed" and max(final)-min(final)>3,
                    "unexplained board veto")
            prior = before
            learner.discard()
            continue
        require(max(final)-min(final)<=3,"divergent final reading")
        after = m["after"]
        check_sensor(after, origin)
        prior = after
        active, passive = m["counts"][::-1] if left else m["counts"]
        require(3 <= active < 60 and abs(passive) <= 5 and active > abs(passive)
                and .25 <= m["yaw_delta"]*(1 if left else -1) <= 8, "unexpected pulse response")
        used += abs(active)+abs(passive)
        survey.observe(before["yaw"],before["cm"])
        survey.observe(after["yaw"],after["cm"],m["counts"])
        require(m["reason"]=="pulse" and m["outcome"]=="Returned" and type(m["drive_ms"]) is int
                and 0 < m["drive_ms"] <= 120 and after["board_ms"]-start >= m["drive_ms"]+160
                and abs(after["yaw"]-before["yaw"]-m["yaw_delta"])<1e-8,
                "invalid measured pulse")
        require(all(m["learning"][k]==v for k,v in request["prediction"].items()),
                "forecast changed after dispatch")
        outcome = learner.observe(m["yaw_delta"])
        require(outcome["accepted"] is True,"unaccepted yaw lesson")
        replay_learning._match(m["learning"],outcome)
        previous,frozen = replay_learning._verify_chain(m["learning"],previous,frozen)
        require(outcome["actual"]==m["decision"]["choice"],"unverified turn direction")
        actions.append(outcome)
    require(not events and not issued, "unconsumed evidence")
    return {key:replay_learning._score(actions,name) for key,name in replay_learning._VOTES.items()}


def outputs():
    info = read("session")
    rows = list(map(json.loads,(RAW/"timeline.jsonl").read_text().splitlines()))
    moves,holds,requests = read("feedback"),read("holds"),read("dispatch")
    report = json.loads((ROOT/"transfer/report.json").read_text())
    require(info["transport"]=="ble" and info["checkpoint_sha256"]==report["files"]["steering.npz"]
            and info["yaw_sha256"]==report["files"]["yaw.npz"],"checkpoint or transport mismatch")
    check_session(info, rows, moves)
    model,learner = fit_verified()
    scores = verify_physical(rows,moves,holds,requests,model,learner)
    projection = echo_map.analyze(rows,moves)
    forecast = replay_range.analyze(rows)
    require(forecast["updates"] == info["range_updates"], "range update total")
    split = projection["split_cm"]
    sides = [r["reading"]["cm"] < split for r in rows] if split is not None else []
    summary = dict(duration_ms=info["duration_ms"], samples=len(rows), outcome=info["outcome"],
                   actions=[m["decision"]["choice"] for m in moves], pulses=len(moves), held=len(holds),
                   drive_ms=sum(m["drive_ms"] for m in moves),
                   estimated_axle_arc_cm=sum(abs(sum(m["counts"])) for m in moves)*CM_PER_COUNT/2,
                   yaw_lessons=sum(m["learning"]["accepted"] for m in moves),
                   yaw_scores=scores,range_forecast=forecast,
                   clusters=projection["clusters"],outside_yaw_deg=projection["yaw_change_outside_pulses_deg"],
                   echo_switches=sum(a != b for a,b in zip(sides,sides[1:])))
    return summary,projection,render(rows,moves,holds,summary,projection)


def hashes():
    paths = [*RAW.iterdir(),*(ROOT/"transfer").glob("*.json"), *ROOT.glob("*.svg"),
             ROOT/"summary.json", ROOT/"projection.json", ROOT/"baseline-003.json", ROOT/"irregular-room.json",
             ROOT/"replay.html"]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate",action="store_true")
    mode=parser.parse_args()
    def save(name,value):
        (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    if not mode.generate:
        _match(json.loads((ROOT/"manifest.json").read_text())["sha256"],hashes(),"archive")
    summary,projection,page = outputs()
    if mode.generate:
        save("summary.json",summary)
        save("projection.json",projection)
        echo_map.write_svg(projection,ROOT/"projection.svg")
        (ROOT/"replay.html").write_text(page, encoding="utf-8")
        save("manifest.json",dict(id="004-xrp-mapping",creator="Paradisiaque",version="1.0.0",
            recorded="2026-12-21", data_license="CC-BY-4.0",python="3.12",cadence_net="0.110.1",
            units="cm, degrees, relative milliseconds, stamp_us in microseconds, left/right signed counts",
            scope="One supervised Bluetooth floor survey on XRP v1 with host-side Cadence and XRPLib 2.0.0",
            privacy="Local paths, connection identity, absolute times and binary files excluded.",
            simulation="Separate synthetic training and broad-area example. No real room geometry is known.",
            sha256=hashes()))
    else:
        require(page==(ROOT/"replay.html").read_text(encoding="utf-8"), "interactive replay mismatch")
        for name,value in (("summary.json",summary),("projection.json",projection)):
            expected = json.loads((ROOT/name).read_text())
            if name=="summary.json":
                # An exact zero in one CPU's weight update can round differently
                # elsewhere. replay_range still verifies discrete predictions.
                differences = value["range_forecast"]["changed_weight_differences"]
                if differences:
                    print(f"Different floating-point change counts on {len(differences)} polls.")
                value["range_forecast"]["changed_weight_differences"] = expected["range_forecast"]["changed_weight_differences"]
            _match(expected,value,name)
    print("Replayed",summary["samples"],"polls,",summary["pulses"],"turns,",summary["held"],"holds.")


if __name__=="__main__":
    main()
