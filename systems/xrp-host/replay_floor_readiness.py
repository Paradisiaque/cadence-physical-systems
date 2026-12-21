"""Read-only comparison of two archived floor poses with the latest memory model."""
import json
from statistics import median

from cadence_xrp import XRPBrain
from cadence_xrp.guards import matching_actions
from cadence_xrp.wheel_effort import readout
from memory_learning import MemoryStudy, memory_cue
from pilot import DATA, Pilot, evaluate
from preflight import path, verified


def compare():
    floor, stand = Pilot(), Pilot(DATA/"stand")
    if not all(verified(floor, strict=True).values()):
        raise ValueError("Missing matching floor checks.")
    study = MemoryStudy(stand)
    reference = XRPBrain.load(DATA/"full/offline/floor/brain.npz")
    result = dict(memory_run=study.run, archive_only=True, poses={})
    for action in ("stop", "forward"):
        rows = json.loads(path(floor, action).read_text())["readings"]
        result["poses"][action] = dict(
            total=len(rows),
            median={k: median(row[k] for row in rows) for k in ("left", "right", "cm")},
            floor_pose_matches=sum(matching_actions(floor.examples, row) == {action} for row in rows),
            stand_pose_matches=sum(matching_actions(stand.examples, row) == {action} for row in rows),
            floor_pilot_correct=sum(evaluate(floor.brain,row)["choice"] == action for row in rows),
            floor_full_correct=sum(readout(reference,row)["choice"] == action for row in rows),
            memory_full_correct=sum(readout(study.model,memory_cue(study.memory,row))["choice"] == action
                                    for row in rows))
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
