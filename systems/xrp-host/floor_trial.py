"""Verify calibrated, single-use floor tests. No controller or dispatch API."""
from pathlib import Path

from cadence_xrp import XRPBrain
from cadence_xrp.attended import wheel_ports
from cadence_xrp.guards import TOLERANCE, bounds_for
from cadence_xrp.wheel_effort import readout
from floor_history import _digest, _read, _rows, baseline, status
from floor_rehearsal import assess, N
from pilot import Pilot
import preflight


def require(ok, why):
    if not ok:
        raise ValueError("Floor trial refused. " + why)


def unused(data):
    state = status(data)
    require(not any(state[k] for k in ("attempts", "approvals", "reviewed_movements", "updates")),
            "Prior floor activity needs review. No retry.")


def verify_surface(data):
    """Reproduce both calibrated holdouts and their independent reference data."""
    info = baseline(data)
    root = data/"floor"
    surface = root/"surface-01"
    raw = root/"rehearsals"
    ref = _read(surface/"calibration.json")
    require(ref["source"] == "floor" and ref["pilot"] == info["pilot"] and ref["full"] == info["full"]
            and ref["tolerances"] == list(TOLERANCE) and ref["labels_sha256"] == _digest(surface/"lessons.json")
            and info["wheel_ports"] == wheel_ports() == {"left":3, "right":2}, "Unexpected floor calibration.")
    pilot = Pilot(surface)
    original = _read(root/"baseline/lessons.json")
    require(preflight.profile(pilot) and len(original) == len(pilot.examples) == 2
            and all(preflight.verified(pilot, strict=True).values()), "Both saved floor checks are required.")
    used = set()
    for action in ("stop", "forward"):
        spec = ref["references"][action]
        name = spec["file"]
        require(name == Path(name).name and _digest(raw/name) == spec["sha256"], "Changed reference.")
        batch = _read(raw/name)
        check = assess(data, batch)
        require(check["expected"] == action and check["median"] == spec["median"]
                and check["pilot_correct"] == check["full_correct"] == spec["frames"] == N
                and batch["readings"][-1]["time"] < ref["created"], "Invalid reference readings.")
        center, = [e for e in original if e["action"] == action]
        target, = [e for e in pilot.examples if e["action"] == action]
        require(target == dict(center, left=check["median"]["left"], right=check["median"]["right"]),
                "Only the two line sensor centers may change.")
        for row in batch["readings"]:
            bounds_for(pilot.examples, row, action)
        report, = surface.glob(f"compare-{action}-*.json")
        comparison = _read(report)
        name = comparison["file"]
        require(name == Path(name).name, "Invalid validation file.")
        holdout = _read(raw/name)
        recalculated = assess(data, holdout, surface)
        require(recalculated["passed"] and recalculated["expected"] == action
                and recalculated == comparison["calibrated"]
                and _read(preflight.path(pilot,action))["readings"] ==
                    [{k:r[k] for k in preflight.FIELDS} for r in holdout["readings"]],
                "Could not reproduce both calibrated checks.")
        for group in (batch,holdout):
            for row in group["readings"]:
                require(row["time"] not in used, "Reference and validation data overlap.")
                used.add(row["time"])
    return pilot, info


class CalibratedFloor:
    distance_mode = False

    def __init__(self, data):
        self.data = data
        self.pilot, info = verify_surface(data)
        self.model = XRPBrain.load(self.pilot.folder/"full.npz")
        self.metadata = dict(surface=self.pilot.folder.name, surface_checkpoint=preflight.identity(self.pilot),
                             pilot=info["pilot"], full_checkpoint=info["full"],
                             calibration_sha256=_digest(self.pilot.folder/"calibration.json"))

    def forward(self, row):
        bounds_for(self.pilot.examples, row, "forward")
        answer = readout(self.model, row)
        require(answer["qualified"] is True and answer["choice"]=="forward"
                and answer["slots"]==[1,1,0] and 0 <= answer["residual"] <= answer["tolerance"],
                "The full XRPBrain did not confirm Forward with the arm at rest.")
        return answer


class FirstFloor(CalibratedFloor):
    """Single fixed Forward baseline on the reviewed surface, independent of the stand."""

    def __init__(self, data):
        unused(data)
        super().__init__(data)

    def confirm(self):
        # The caller holds the shared controller lock. Do no I/O between arming and dispatch.
        unused(self.data)
        print("Floor only. Forward once for 100 ms at 28% left and 28% right. Arm stays at rest.")
        print("Keep everyone clear, USB slack and the switch reachable. No continuous obstacle sensing.")
        if input("Type FORWARD to approve this single pulse, or Return to cancel. ").strip() != "FORWARD":
            raise RuntimeError("Cancelled.")
        return 0,0


class DistanceFloor(CalibratedFloor):
    """One encoder-limited follow-up to the reviewed 100 ms baseline."""
    distance_mode = True

    def __init__(self, data):
        super().__init__(data)
        self.first_profile = self.metadata.copy()
        self._verify_history()
        self.metadata.update(target_mm=50, target_counts=155, cut_mean_counts=148,
                             max_wheel_counts=162, max_gap_counts=26, stall_ms=150,
                             max_duration_ms=800, coast_ms=160, effort_pct=[28,28],
                             min_effort_pct=26, correction="reduce leading wheel", training=False)

    def _verify_history(self):
        state = status(self.data)
        require(state["attempts"] == state["approvals"] == state["reviewed_movements"] == 1
                and state["updates"] == 0, "Requires only the reviewed first floor movement. No retry.")
        root = self.data/"floor"
        trial = _read(root/"trial-001.json")
        step, = _rows(root/"steps.jsonl")
        approval, = _rows(root/"approvals.jsonl")
        review, = _rows(root/"movements.jsonl")
        event = trial["viewer_event"]
        require(trial["trial"] == 1 and trial["training"] is False
                and trial["completed_attempt"] == step and trial["approval"] == approval
                and all(trial[k] == v for k,v in review.items())
                and event["phase"] == "finished" and event["session"] == step["session"]
                and event["counts"] == step["delta_encoder_counts"] == [12,23]
                and event["wheel_ports"] == step["wheel_ports"]
                and step["effort_pct"] == [28,28] and step["trim"] == 0
                and all(step[k] == approval[k] == self.first_profile[k] for k in
                        ("surface","surface_checkpoint","pilot","full_checkpoint","calibration_sha256")),
                "First floor record or calibrated model changed.")

    def confirm(self):
        self._verify_history()
        print("One Forward movement toward 5 cm. Up to 28% per wheel, 800 ms time cutoff.")
        print("Encoder feedback can reduce the leading wheel to 26%. The arm stays still.")
        print("Actual distance can vary. Keep the path clear and switch OFF as soon as it stops.")
        if input("Type FORWARD for this single movement, or Return to cancel. ").strip() != "FORWARD":
            raise RuntimeError("Cancelled.")
        return 0,0


class TileDistanceFloor(DistanceFloor):
    """Same single trial on flat wood using the original, independently checked floor profile."""

    def __init__(self, data):
        super().__init__(data)
        root = data/"floor"
        refs = root/"tile-checks.json"
        checks = _read(refs)
        self.pilot = Pilot(data)
        self.model = XRPBrain.load(root/"baseline/full.npz")
        require(preflight.identity(self.pilot) == self.metadata["pilot"]
                and all(preflight.verified(self.pilot, strict=True).values()),
                "Original floor checks have changed.")
        last = _read(root/"trial-001.json")["completed_attempt"]["returned_at"]
        times = set()
        for action in ("stop", "forward"):
            item = checks[action]
            path = root/"rehearsals"/item["file"]
            require(path.name == item["file"] and _digest(path) == item["sha256"],
                    "Tile check changed.")
            sample = _read(path)
            check = assess(data, sample)
            require(check["expected"] == action and check["passed"] and sample["started"] > last,
                    "Both models must pass independent Stop and Forward checks on this tile.")
            for row in sample["readings"]:
                require(row["time"] not in times, "Overlapping tile checks.")
                times.add(row["time"])
        self.checked_until = max(times)
        self.metadata.update(surface="wood-tile-original", surface_checkpoint=preflight.identity(self.pilot),
                             calibration_sha256=_digest(self.pilot.labels), tile_checks_sha256=_digest(refs))
