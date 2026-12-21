"""Read-only 5 cm setup check using the live lab. No motor or USB commands."""
from pathlib import Path
import fcntl
import json
import sys

from floor_history import _read, _digest
from floor_rehearsal import capture, assess
from floor_trial import DistanceFloor, TileDistanceFloor
from cadence_xrp.guards import bounds_for
from pilot import DATA


def check_setup(data=DATA, *, tile=False):
    with (data/"motion.lock").open() as gate:
        fcntl.flock(gate, fcntl.LOCK_SH | fcntl.LOCK_NB)
        trial = TileDistanceFloor(data) if tile else DistanceFloor(data)
        print("Keep motor power OFF and USER released. Checking 20 fresh floor readings.", flush=True)
        path, _ = capture("forward", data)
        batch = _read(path)
        if tile and batch["started"] <= trial.checked_until:
            raise ValueError("Need fresh Forward readings after the two stationary tile checks.")
        result = assess(data, batch, None if tile else trial.pilot.folder)
        center, = [r for r in trial.pilot.examples if r["action"] == "forward"]
        box = bounds_for(trial.pilot.examples, center, "forward")
        for i, key in enumerate(("left","right","cm")):
            values = [r[key] for r in batch["readings"]]
            lo, hi = box[i*2:i*2+2]
            passed = all(lo <= v <= hi for v in values)
            print(f"{key:>5}  {min(values):.4f} to {max(values):.4f}   "
                  f"allowed {lo:.5f} to {hi:.5f}   {'OK' if passed else 'OUTSIDE'}")
        if not result["passed"]:
            raise ValueError("Need 20 matches from both models and all sensor checks. No motion.")
        for row in batch["readings"]:
            trial.forward(row)
        base = Path(__file__).resolve().parent
        launcher = "Tile 5 cm.command" if tile else "Floor 5 cm.command"
        files = (launcher, "supervised.py", "distance_preflight.py", "floor_trial.py",
                 "floor_distance_step.py", "cadence_xrp/xrp_step.py", "cadence_xrp/attended.py")
        plan = dict(**trial.metadata, action="forward", wheel_ports=dict(left=3,right=2), attempts=1,
                    preflight=path.name, preflight_sha256=_digest(path), check=result,
                    source={file:_digest(base/file) for file in files})
        out = data/"floor"/("preflight-"+path.name)
        with out.open("x") as f:
            print(json.dumps(plan,indent=2,allow_nan=False),file=f)
        print("20 of 20 Forward checks passed.",out.name)
        return out


if __name__ == "__main__":
    try:
        if sys.argv[1:] not in ([],["--tile"]):
            raise ValueError("Unexpected arguments.")
        check_setup(tile=sys.argv[1:]==["--tile"])
    except (Exception, KeyboardInterrupt) as exc:
        print("Setup check stopped.",exc,"Keep motor power OFF and leave the live lab connected.")
        sys.exit(1)
