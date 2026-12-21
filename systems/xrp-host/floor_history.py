"""Independent floor records and five-movement memory. No USB or motion API."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from cadence_xrp.attended import wheel_ports
from pilot import DATA, Pilot
from preflight import identity, profile, verified
from wheel_learning import score

CAPACITY = 5


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _files(pilot):
    return {pilot.labels.name:pilot.labels,
            pilot.checkpoint(len(pilot.examples)).name:pilot.checkpoint(len(pilot.examples)),
            "full.npz":pilot.folder/"full/offline/floor/brain.npz"}


def initialize(data=DATA):
    """Snapshot only the floor models. Never overwrite an existing history."""
    pilot = Pilot(data)
    _check(profile(pilot) and all(verified(pilot, strict=True).values()), "Verify the original floor profile first.")
    root = pilot.folder/"floor"
    root.mkdir(exist_ok=True)
    base = root/"baseline"
    if not base.exists():
        _check(not any((root/k).exists() for k in ("steps.jsonl","approvals.jsonl","movements.jsonl")),
               "Review existing journals before initializing.")
        with TemporaryDirectory(dir=root) as stage:
            stage = Path(stage)
            files = _files(pilot)
            hashes = {name:_digest(path) for name,path in files.items()}
            for name, path in files.items():
                copyfile(path, stage/name)
                _check(_digest(stage/name)==hashes[name], "Incomplete floor model copy.")
            info = dict(profile="floor", created=datetime.now(timezone.utc).isoformat(),
                        pilot=identity(pilot), full=hashes["full.npz"], files=hashes,
                        capacity=CAPACITY, wheel_ports=wheel_ports(), initial_memory=[],
                        source="Original floor Stop/Forward lessons and full floor model")
            (stage/"profile.json").write_text(json.dumps(info,indent=2)+"\n")
            stage.rename(base)
        for name in ("steps.jsonl","approvals.jsonl","movements.jsonl"):
            (root/name).touch(mode=0o600,exist_ok=False)
        (root/"learning").mkdir(exist_ok=True)
    return status(data)


def baseline(data=DATA):
    root = Path(data)/"floor"/"baseline"
    info = _read(root/"profile.json")
    pilot = Pilot(data)
    files = _files(pilot)
    _check(info["profile"]=="floor" and info["capacity"]==CAPACITY
           and info["wheel_ports"]==wheel_ports() and info["initial_memory"]==[]
           and info["pilot"]==identity(pilot) and info["full"]==info["files"]["full.npz"]
           and set(info["files"])==set(files)
           and all(_digest(root/n)==_digest(path)==info["files"][n] for n,path in files.items()),
           "The floor profile has changed. Review it before using this history.")
    return info


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def status(data=DATA):
    info = baseline(data)
    root = Path(data)/"floor"
    journal = _rows(root/"steps.jsonl")
    approvals = _rows(root/"approvals.jsonl")
    reviews = _rows(root/"movements.jsonl")
    _check(all(s["stand"] is False and s["profile"]=="floor" for s in journal)
           and all(a["mode"]=="floor" for a in approvals), "Non-floor record in floor journal.")
    seen = set()
    memory = []
    last = -1
    for review in reviews:
        session = review["session"]
        matches = [i for i,s in enumerate(journal) if s["session"]==session]
        approved = [a for a in approvals if a["session"]==session]
        _check(session and session not in seen and len(matches)==len(approved)==1
               and matches[0] > last, "Missing or duplicate floor command.")
        last = matches[0]
        s, a = journal[last], approved[0]
        _check(review["profile"]=="floor" and review["confirmed_forward"] is True
               and review["power_off_confirmed"] is True and review["pilot"]==info["pilot"]
               and s["outcome"]=="Command finished" and "error" not in s
               and s["approved"]==a["requested"]=="forward" and s["decision"]["qualified"] is True
               and s["decision"]["choice"]=="forward" and s["wheel_ports"]==a["wheel_ports"]==info["wheel_ports"]
               and s["time"]==review["issued_at"] and s["delta_encoder_counts"]==review["delta_encoder_counts"]
               and s["effort_pct"]==a["effort_pct"]==review["effort_pct"]
               and s["duration_ms"]==a["duration_ms"]==100 and s["coast_ms"]==a["coast_ms"]==160,
               "Unverified floor movement.")
        score(s["delta_encoder_counts"])
        seen.add(session)
        memory.append({k:s[k] for k in ("session","effort_pct","delta_encoder_counts")})
    return dict(profile="floor",capacity=CAPACITY,attempts=len(journal),approvals=len(approvals),
                reviewed_movements=len(memory),memory=memory[-CAPACITY:],
                updates=len(list((root/"learning").glob("run-*"))))


if __name__ == "__main__":
    print(json.dumps(status(),indent=2))
