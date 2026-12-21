"""One encoder-rewarded Cadence transition per attended raised-wheel trial.

No serial, motor or actuator APIs. Only an in-memory matching sample can be paid.
The driver reads its usual Pilot files and never loads a study checkpoint.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from cadence import Brain
import numpy as np

import preflight
from pilot import ACTIONS, ENCODER, evaluate, features, valid
from pose_guard import bounds_for

PORTS = {"left": 3, "right": 2}


def score(counts):
    """Agreement of two forward rotations. Skip noise and outliers for review."""
    if (type(counts) is not list or len(counts) != 2
            or not all(type(n) is int and 5 <= n <= 120 for n in counts)):
        raise ValueError("Inspect the wheel counts. Need two forward changes of 5–120 counts.")
    return min(counts) / max(counts)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _utc():
    return datetime.now(timezone.utc)


def _check(condition, reason):
    if not condition:
        raise RuntimeError(f"Wheel learning stopped. {reason}")


def _changes(parent, candidate):
    changes = {}
    with np.load(parent) as old, np.load(candidate) as new:
        for key in ("efficacy", "log_gain", "bias"):
            delta = new[key] - old[key]
            _check(np.isfinite(delta).all(), "Invalid parameter change.")
            changes[key] = dict(changed=int(np.count_nonzero(delta)), total=delta.size,
                                l2=float(np.linalg.norm(delta)), max_abs=float(np.max(abs(delta))))
    return changes


class WheelLearning:
    """Use under the operator's exclusive motion lock, once per session."""

    def __init__(self, pilot):
        _check(pilot.folder.name == "stand" and preflight.profile(pilot)
               and all(preflight.verified(pilot, strict=True).values()),
               "Require both verified raised poses.")
        self.pilot = pilot
        self.base = preflight.identity(pilot)
        self.files = {a: preflight.path(pilot, a) for a in preflight.ZONES}
        self.check_ids = {a: _digest(p) for a, p in self.files.items()}
        self.folder = pilot.folder / "wheel-learning"
        self.folder.mkdir(exist_ok=True)
        self.source = pilot.checkpoint(len(pilot.examples))
        self.used = set()
        # A renamed directory commits the immutable report and its matching weights together.
        for n, run in enumerate(sorted(self.folder.glob("run-*")), 1):
            result = json.loads((run / "feedback.json").read_text())
            _check(run.name == f"run-{n:06d}" and result["baseline"] == self.base
                   and result["parent_sha256"] == _digest(self.source)
                   and result["session"] not in self.used, "Inconsistent study history.")
            self.source = run / "candidate.npz"
            _check(result["candidate_sha256"] == _digest(self.source), "Changed study weights.")
            self.used.add(result["session"])
        self.destination = self.folder / f"run-{len(self.used)+1:06d}"
        self.parent = _digest(self.source)
        self.brain = Brain.load(self.source, backend="cpu")
        self.started = self.consumed = False

    def _pose(self, row):
        _check(isinstance(row, dict) and valid(row) and row.get("button") is False
               and row.get("powered") is True and 35 <= row["cm"] <= 55,
               "Invalid raised Forward frame.")
        bounds_for(self.pilot.examples, row, "forward")

    def begin(self, session, preview, requested, ports):
        _check(not self.started and isinstance(session, str) and session
               and session not in self.used, "Missing or repeated session.")
        self.started = True
        _check(requested == "forward" and ports == PORTS, "Unexpected action or wiring.")
        self._pose(preview)
        self.session = session
        self.preview = dict(preview)
        self.x = ENCODER(features(preview))
        self.value = float(self.brain.value(self.x)[0])
        # Exactly one non-greedy sample reserves eligibility. Never resample for agreement.
        self.action = ACTIONS[int(self.brain.act(self.x, greedy=False)[0])]
        self.settlement = dict(self.brain.last_settlement or {})
        _check(self.action == requested and self.brain.pending_feedback
               and self.settlement.get("qualified")
               and 0 <= self.settlement["max_residual"] <= self.settlement["tolerance"],
               "The learning copy did not independently settle on Forward. Cancel this trial.")
        self.began = _utc()

    def _validate(self, entry):
        decision = entry.get("decision") or {}
        _check(entry.get("session") == self.session and entry.get("stand") is True
               and entry.get("wheel_ports") == PORTS and entry.get("approved") == self.action
               and entry.get("servo_port") == entry.get("degrees") == 0
               and decision.get("qualified") is True and decision.get("choice") == self.action
               and entry.get("outcome") == "Command finished" and "error" not in entry,
               "No matching confirmed Forward command.")
        stamp = datetime.fromisoformat(entry.get("time", ""))
        _check(stamp.tzinfo and self.began <= stamp <= _utc(), "Stale action.")
        for key in ("row", "before", "after"):
            row = entry.get(key)
            self._pose(row)
            _check(all(abs(v-w) <= t for v,w,t in
                       zip(features(self.preview), features(row), (.08, .08, 3.))),
                   "Scene changed since the learning sample.")
        _check(not self.destination.exists() and self.parent == _digest(self.source)
               and self.base == preflight.identity(self.pilot)
               and self.check_ids == {a: _digest(p) for a,p in self.files.items()},
               "Model or check frames changed during the trial.")
        return score(entry.get("delta_encoder_counts"))

    def finish(self, entry):
        """Called after leaving the USB context. An exception never triggers another command."""
        _check(self.started and not self.consumed and self.brain.pending_feedback,
               "No pending learning sample.")
        self.consumed = True
        reward = self._validate(entry)
        start = perf_counter()
        report = self.brain.learn([reward], [True], ENCODER(features(entry["after"])))
        learned = _utc()
        learn_ms = (perf_counter() - start) * 1000
        _check(not self.brain.pending_feedback and all(math.isfinite(v) for v in report.values()),
               "Cadence did not complete the update.")
        with TemporaryDirectory(dir=self.folder) as tmp:
            path = Path(tmp) / "candidate.npz"
            self.brain.save(path)
            saved = Brain.load(path, backend="cpu")
            changes = _changes(self.source, path)
            value = float(saved.value(self.x)[0])
            checks = {}
            for action, file in self.files.items():
                rows = json.loads(file.read_text())["readings"]
                passed = sum(evaluate(saved, row)["choice"] == action for row in rows)
                checks[action] = dict(passed=passed, total=len(rows))
                _check(passed == len(rows), f"Candidate failed {action} replay. No checkpoint kept.")
            result = dict(session=self.session, baseline=self.base, parent_sha256=self.parent,
                          candidate_sha256=_digest(path), verification_sha256=self.check_ids,
                          sampled_at=self.began.isoformat(), preview=self.preview,
                          sampled_action=self.action, settlement=self.settlement, step=entry,
                          reward=reward, reward_rule="min(L,R)/max(L,R), integers 5..120 each",
                          terminal=True, learning=report, learned_at=learned.isoformat(),
                          learn_ms=learn_ms, value_before=self.value, value_after=value,
                          changes=changes, checks=checks)
            (Path(tmp)/"feedback.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            Path(tmp).rename(self.destination)
        return result
