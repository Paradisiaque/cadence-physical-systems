"""Prepare a de-identified offline study directory from one completed local run."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def pick(mapping, keys):
    return {k:mapping[k] for k in keys.split()}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def export(run, dest):
    result = json.loads((run/"result.json").read_text())
    timeline = lines(run/"timeline.jsonl")
    dispatch = lines(run/"dispatch.jsonl")
    feedback = lines(run/"feedback.jsonl")
    holds = lines(run/"holds.jsonl")
    mapping = result["window_s"] == 60
    board_holds = [m for m in holds if m.get("reason")=="Final echo changed"]
    if (result["transport"] != "ble" or not timeline or len(timeline) != result["samples"]
            or len(result["moves"])+len(board_holds) != len(dispatch) or result["holds"] != holds
            or feedback != result["moves"][:len(feedback)]):
        raise ValueError("Review missing or inconsistent local records.")
    t0 = timeline[0]["reading"]["ticks_ms"]
    start = datetime.fromisoformat(timeline[0]["time"])

    def sensors(row):
        clean = pick(row, "left right cm powered button yaw counts")
        clean["board_ms"] = ((row["ticks_ms"]-t0+2**29) % 2**30)-2**29
        return clean

    def milliseconds(stamp):
        return round(1000*(datetime.fromisoformat(stamp)-start).total_seconds(),3)

    def movement(move):
        out = pick(move, "seq elapsed_ms error_deg goal_reason decision outcome")
        out["reading"] = sensors(move["reading"])
        for k in ("prediction","reason","learning","drive_ms","yaw_delta","counts"):
            if k in move:
                out[k] = move[k]
        for k in ("before","after"):
            if k in move:
                out[k] = sensors(move[k])
        if "issued_at" in move:
            out["issue_ms"] = milliseconds(move["issued_at"])
        if "returned_at" in move:
            out["response_ms"] = milliseconds(move["returned_at"])
        return out

    observations = []
    for sample in timeline:
        out = pick(sample,"seq elapsed_ms stamp_us roundtrip_ms")
        out["reading"] = sensors(sample["reading"])
        out["forecast"] = pick(sample["forecast"],"band forecast predicted repeat frozen correct changed increased updates segment interval_ms max_change steps residual tolerance settle_ms")
        observations.append(out)
    info = pick(result,"transport wheel_ports checkpoint_sha256 program_sha256 extension_sha256 cadence xrplib "
                       "max_pulses limit_ms coast_ms effort_limit_pct max_counts window_s training steering_updates "
                       "used_counts duration_ms last_sample_ms samples range_updates shutdown_ack outcome")
    info["recorded"] = start.date().isoformat()
    info["interruption"] = "Stopped before completion" if "error" in result else None
    info["source_sha256"] = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted((run/"source").glob("*.py"))}
    dest.mkdir(parents=True,exist_ok=False)
    if mapping:
        info["yaw_sha256"] = result["yaw_sha256"]
        info["scope"] = "One supervised, local Bluetooth mapping session after simulated training"
    if not mapping:
        # Keep the refused start in the released evidence. It has no samples
        # after the USER request and no corresponding movement or learning.
        failed = ROOT/"data/study-5min/UNAVAILABLE_REJECTED_SESSION"
        before = json.loads((failed/"result.json").read_text())
        if (before["moves"] or before.get("armed_at") or before.get("error") != "RuntimeError: Setup changed"
                or before["shutdown_ack"] is not True or (failed/"dispatch.jsonl").exists()):
            raise ValueError("Review the rejected pre-start record.")
        prior = json.loads((failed/"preflight.json").read_text())
        first = prior[0]
        stripped = []
        for row in prior:
            item = pick(row, "left right cm powered button counts")
            item.update(yaw=row["yaw"]-first["yaw"],board_ms=row["ticks_ms"]-first["ticks_ms"])
            stripped.append(item)
        dump(dest/"rejected-start.json",dict(preflight=stripped, reason="Setup changed",
             shutdown_ack=True, dispatched=0, cause="Encoder or sensor gate, exact trigger unavailable"))
        interrupted = ROOT/"data/study-5min/UNAVAILABLE_STUDY_EXPORT_SESSION"
        if ("Setup moved during preflight" not in (interrupted/"terminal.txt").read_text()
                or (interrupted/"dispatch.jsonl").exists()):
            raise ValueError("Review preflight interruption.")
        dump(dest/"interrupted-preflight.json",dict(dispatched=0,armed=False,
            reason="Setup moved during preflight", readings_available=False))
    screen = lines(run/"screening.jsonl")
    if screen[-20:] != json.loads((run/"preflight.json").read_text()):
        raise ValueError("Screening does not end with the selected window")
    dump(dest/"screening.json",[sensors(r) for r in screen])
    dump(dest/"session.json",info)
    dump(dest/"preflight.json",[sensors(r) for r in json.loads((run/"preflight.json").read_text())])
    with (dest/"timeline.jsonl").open("w") as f:
        for row in observations:
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f)
    dump(dest/"dispatch.json",list(map(movement,dispatch)))
    dump(dest/"feedback.json",list(map(movement,feedback)))
    dump(dest/"holds.json",list(map(movement,holds)))
    dump(dest/"incomplete.json",list(map(movement,result["moves"][len(feedback):])))


if __name__ == "__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]))
