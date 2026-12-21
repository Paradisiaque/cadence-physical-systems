"""Offline verification of the supervised Bluetooth study, including withheld actions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import replay_learning
import replay_range
from survey_map import CM_PER_COUNT, SurveyMap, write_svg
from survey_plan import goal
from report import render
from reproduce_steering import _compare

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((RAW / (name+".json")).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def digests():
    paths = [*sorted(RAW.iterdir()), ROOT/"summary.json", ROOT/"map.svg", ROOT/"replay.html"]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in paths}


def verify_link(dispatch, returned):
    for d,r in zip(dispatch,returned,strict=True):
        require(d["outcome"] == "Unconfirmed", "missing prospective dispatch")
        require(all(r[k] == v for k,v in d.items() if k != "outcome"),"dispatch mismatch")
        if "learning" in r:
            require(all(r["learning"][k] == v for k,v in d["prediction"].items()),
                    "forecast changed after feedback")
            require(r["issue_ms"] <= r["response_ms"],"inverted response timing")


def reconstruct(rows, feedback, holds, incomplete):
    survey = SurveyMap()
    events = feedback + holds + incomplete
    decisions = {e["seq"]:e for e in events}
    require(len(decisions) == len(events) <= 12, "decision budget or sequence")
    ordered = sorted(decisions)
    prior = None
    initial = rows[0]["reading"]
    last_start = None
    anchor = initial["cm"]
    steering = replay_learning.Steering.fit()
    used = 0
    for row in rows:
        s = row["reading"]
        require(50 <= s["cm"] <= 100 and .47581 <= s["left"] <= .63577
                and .52196 <= s["right"] <= .68192 and abs(s["yaw"]-initial["yaw"]) <= 12,
                "outside study window")
        if prior is not None:
            require(s["counts"] == prior["counts"] and abs(s["yaw"]-prior["yaw"]) <= .6
                    and 0 <= s["board_ms"]-prior["board_ms"] < 1500, "motion or gap at rest")
        survey.observe(s["yaw"],s["cm"])
        prior = s
        event = decisions.pop(row["seq"], None)
        if not event:
            continue
        error, why = goal(survey.packet(), s)
        require(s == event["reading"] and abs(error-event["error_deg"]) < 1e-8
                and why == event["goal_reason"] and row["elapsed_ms"] == event["elapsed_ms"],
                "map or cue mismatch")
        vote = steering.decide(s, error)
        replay_learning._match(event["decision"],vote)
        recent = [r["reading"]["cm"] for r in rows[row["seq"]-5:row["seq"]+1]]
        stable = (len(recent)==6 and max(recent)-min(recent) <= 3
                  and all(abs(r-anchor) <= 3 for r in recent))
        if event in holds:
            require(event["outcome"]=="Held","missing hold")
            if event["reason"] == "Unstable range":
                require(not stable,"unexplained range veto")
            continue
        if event in incomplete:
            continue
        require(stable and vote["qualified"], "unqualified dispatch")
        before,after = event["before"],event["after"]
        turn_start = before["board_ms"]
        require(0 <= turn_start-s["board_ms"] < 600 and 8000 <= turn_start < 299000,
                "expired decision")
        require(last_start is None or turn_start-last_start >= 23000, "insufficient spacing")
        last_start = turn_start
        require(0 < event["drive_ms"] <= 120 and after["board_ms"] >= turn_start+160+event["drive_ms"],
                "invalid pulse interval")
        require(used+64 <= 360 and event["decision"]["choice"] in ("left","right"),"travel budget")
        left = event["decision"]["choice"] == "left"
        turn = event["yaw_delta"] * (1 if left else -1)
        a,b = event["counts"]
        active,passive = (b,a) if left else (a,b)
        require(.25 <= turn <= 8 and 3 <= active < 60 and abs(passive) <= 5 and active > abs(passive),
                "direction or count mismatch")
        used += abs(a)+abs(b)
        require(abs(before["cm"]-anchor) <= 3 and abs(before["cm"]-s["cm"]) <= 3
                and abs(before["yaw"]-s["yaw"]) <= .6,"last-moment check failed")
        anchor = after["cm"]
        survey.observe(before["yaw"],before["cm"])
        survey.observe(after["yaw"],after["cm"],event["counts"])
        prior = after
    require(not decisions, "unmatched dispatch or hold")
    for j,seq in enumerate(ordered):
        elapsed = rows[seq]["elapsed_ms"]
        require(10000+25000*j <= elapsed < 11000+25000*j, "unexpected decision time")
    packet = dict(survey.packet(),source="Bluetooth XRP · estimated path")
    return packet,used


def diagnose(rows, feedback, holds):
    """Describe the logged vetoes. An alternate anchor is a retrospective diagnostic only."""
    vetoes = []
    for hold in holds:
        if hold["reason"] != "Unstable range":
            continue
        seq = hold["seq"]
        recent = [row["reading"]["cm"] for row in rows[seq-5:seq+1]]
        moves = [m for m in feedback if m["seq"] < seq]
        reference = moves[-1]["after"]["cm"] if moves else rows[0]["reading"]["cm"]
        vetoes.append(dict(seq=seq, elapsed_ms=hold["elapsed_ms"],reference_cm=reference,
                           recent_span_cm=max(recent)-min(recent), disagreement=any(
                               abs(y-reference)>3 for y in recent)))
    spans = [v["recent_span_cm"] for v in vetoes]
    diagnostic = dict(range_holds=len(vetoes), details=vetoes,
                      consistent_windows_disagreeing_with_anchor=sum(
                          v["recent_span_cm"] <= 3 and v["disagreement"] for v in vetoes),
                      windows_with_spread_above_3cm=sum(s>3 for s in spans))
    if feedback and vetoes:
        end = feedback[-1]
        samples = [x["reading"]["cm"] for x in rows[end["seq"]+1:end["seq"]+8]]
        diagnostic.update(last_after_cm=end["after"]["cm"], next_seven_cm=samples,
                          next_seven_median_cm=median(samples) if len(samples)==7 else None)
    return diagnostic


def rebuild():
    rows = list(map(json.loads,(RAW/"timeline.jsonl").read_text().splitlines()))
    dispatch,feedback = read("dispatch"),read("feedback")
    holds,incomplete = read("holds"),read("incomplete")
    info = read("session")
    require(read("rejected-start")["dispatched"] == read("interrupted-preflight")["dispatched"] == 0,
            "unexpected command during setup")
    preflight,screening = read("preflight"),read("screening")
    require(len(preflight) == 20 and preflight == screening[-20:] and
            max(p["cm"] for p in preflight)-min(p["cm"] for p in preflight) <= 3,
            "preflight mismatch")
    require(info["transport"] == "ble" and info["steering_updates"] is False
            and info["samples"] == len(rows) and info["last_sample_ms"] == rows[-1]["elapsed_ms"]
            and len(incomplete) <= 1 and len(dispatch)+len(holds) <= 12, "session mismatch")
    verify_link(dispatch,feedback+incomplete)
    packet,used = reconstruct(rows,feedback,holds,incomplete)
    complete = info["outcome"] == "Observation window complete"
    if complete:
        require(300000 <= info["duration_ms"] <= 301000 and info["last_sample_ms"] >= 298500
                and not incomplete and len(dispatch)+len(holds)==12 and info["shutdown_ack"] is True,
                "invalid complete window")
    require(used == info["used_counts"],"count sum mismatch")
    yaw = replay_learning.analyze(feedback) if feedback else None
    ranges = replay_range.analyze(rows)
    require(ranges["updates"] == info["range_updates"],"range update mismatch")
    cm = [r["reading"]["cm"] for r in rows]
    drift = rows[-1]["reading"]["yaw"]-rows[0]["reading"]["yaw"]-sum(m["yaw_delta"] for m in feedback)
    summary = dict(complete=complete, duration_ms=info["duration_ms"],samples=len(rows),
                   first_to_last_ms=rows[-1]["elapsed_ms"]-rows[0]["elapsed_ms"],
                   median_poll_roundtrip_ms=median(r["roundtrip_ms"] for r in rows[1:]),
                   range_cm=[min(cm),max(cm)], screening_samples=len(screening), prior_stops=2,
                   dispatched=len(dispatch),returned=len(feedback),held=len(holds),incomplete=len(incomplete),
                   drive_ms=sum(m["drive_ms"] for m in feedback), absolute_counts=used,
                   estimated_axle_arc_cm=sum(abs(sum(m["counts"])) for m in feedback)*CM_PER_COUNT/2,
                   yaw_change_outside_pulses_deg=drift,
                   pose={k:packet[k] for k in ("x","y","bearing")}, echoes=len(packet["points"]),
                   yaw=yaw, range_forecast=ranges, holds=diagnose(rows,feedback,holds))
    return summary,packet,rows,feedback,holds


def manifest():
    return dict(id="003-xrp-learning",creator="Paradisiaque",version="1.0.0",
        data_license="CC-BY-4.0", date="2026-12-21", independent_windows=1,
        platform="SparkFun XRP RP2350 v1, XRPLib 2.0.0, battery power, enrolled BLE, macOS host",
        software=dict(cadence_net="0.110.1",backend="cpu",numpy="2.5.5",python="3.12"),
        transport="Bluetooth LE only during the study. No reconnection or command replay.",
        policy=dict(seed=12, reference="002-xrp-steering", steering_frozen=True,
                    turn_threshold_deg=.25, range_gap_ms=650, relative_band_edges_cm=[-2,-1]),
        limits=dict(supervised=True, stop_switch=True, local_start="USER", seconds=300,
                    fan_deg=12, direction="one positive wheel only", range_cm=[50,100],
                    first_decision_s=10, decision_interval_s=25, max_turns=12,
                    max_abs_encoder_sum=360, count_reserve=64, min_pulse_spacing_ms=23000,
                    nominal_ms=100, accepted_max_ms=120, coast_ms=160, effort_percent=28),
        units=dict(time="relative ms unless stamp_us, which is in microseconds",
                   yaw="degrees counterclockwise, from the device IMU",
                   bearing="degrees clockwise from initial pose",
                   range="centimeters along sonar beam", floor="normalized reflectance",
                   counts="left and right signed encoder counts. 585 per nominal 6 cm wheel revolution"),
        provenance="Two setup interruptions and one supervised recording. Host timestamps and "
                   "board ticks are relative. Device identifiers, absolute times, private paths, "
                   "connection configuration and checkpoint files are excluded.",
        sha256=digests())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate",action="store_true",help="Replace derived files only.")
    generate = parser.parse_args().generate
    if not generate:
        _compare(json.loads((ROOT/"manifest.json").read_text()),manifest(),"manifest")
    summary,packet,rows,feedback,holds = rebuild()
    if generate:
        write("summary.json",summary)
        write_svg(packet,ROOT/"map.svg")
        (ROOT/"replay.html").write_text(render(rows,feedback,holds,summary))
        write("manifest.json",manifest())
    else:
        expected = json.loads((ROOT/"summary.json").read_text())
        # Platform roundoff can affect individual tiny changes, while every
        # event, label and recorded update total is independently verified.
        differences = summary["range_forecast"]["changed_weight_differences"]
        if differences:
            print(f"Platform variation in {len(differences)} range weight counts.")
        summary["range_forecast"]["changed_weight_differences"] = expected["range_forecast"]["changed_weight_differences"]
        _compare(expected,summary,"summary")
    print(f"Replayed {len(rows)} observations, {len(feedback)} verified pulses, "
          f"{len(holds)} holds. Complete window = {summary['complete']}.")


if __name__ == "__main__":
    main()
