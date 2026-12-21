"""Continuing, sensor-only Cadence experiment. No USB, action transport or teaching of motor slots."""
from collections import deque
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import math
import sqlite3
import warnings

import numpy as np
from cadence import Brain, BrainState, record_settlements

from cadence_xrp import XRPBrain
from cadence_xrp.guards import valid
from cadence_xrp.network import encode

HERE = Path(__file__).resolve().parent
SOURCE = HERE/"data/full/offline/floor/brain.npz"
ROOT = HERE/"sensor-runs"
KEEP = 100_000
MAX_INTERVAL = .65
SCHEMA = "range-25-35-v1"
TRACK_SCHEMA = "front-10-12-v1"


def band(cm):
    return 0 if cm < 25 else 1 if cm < 35 else 2


def front_band(cm):
    return 0 if cm < 10 else 1 if cm <= 12 else 2


def preview(cm, forecast_band, previous):
    """Front-only intent for the viewer and simulator. No physical actuator path."""
    if cm < 10:
        return "Stop"  # Nothing measures clearance behind the XRP.
    if cm <= 12:
        return "Hold"
    if previous is None or previous <= 12 or forecast_band != 2:
        return "Wait"
    # Do not approach when the last observed closing rate would cross the band.
    return "Wait" if 2*cm - previous < 10 else "Approach"


def parse(row, *, tracking=False):
    if tracking:
        if (row.get("connected") is not True or row.get("transport") not in ("ble","usb")
                or type(row.get("powered")) is not bool or row.get("button") is not False
                or row.get("stand") is not False):
            raise ValueError("Waiting for a live XRP sensor link with USER released.")
    elif (row.get("connected") is not True or row.get("powered") is not False
            or row.get("button") is not False or row.get("stand") is not False):
        raise ValueError("Waiting for a connected floor XRP with motor power off and USER released.")
    if (not valid(row) or type(row.get("age_ms")) not in (float,int) or not 0 <= row["age_ms"] < 500
            or type(row.get("frame")) is not int or row["frame"] < 0 or type(row.get("time")) is not str):
        raise ValueError("Waiting for fresh readings from all three sensors.")
    stamp = datetime.fromisoformat(row["time"])
    if stamp.tzinfo is None:
        raise ValueError("Missing frame timezone.")
    # Whitelist the three measured channels. No dashboard token, previous action or synthetic zeros.
    return stamp, {name:row[name] for name in ("cm","left","right")}


def fresh_brain():
    base = XRPBrain.load(SOURCE).brain
    base.reset()
    return base.grow(slots=(2,2,2,3)).retune(learning_surprise=True)


def checkpoint(brain):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"stream.npz"
        brain.save(path)
        return path.read_bytes()


def restore(blob):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"stream.npz"
        path.write_bytes(blob)
        model = Brain.load(path,backend="cpu")
    if (tuple(model.learner.slot_sizes) != (2,2,2,3) or model.connectome.n != 281
            or not model.learner.config.surprise or not model.learner.config.qualified
            or model.brain.weights.shape != (8368,) or not np.isfinite(model.brain.weights).all()):
        raise ValueError("Incompatible sensor checkpoint.")
    model.reset()
    return model


def forecast(brain, obs):
    """Record the prediction before seeing its outcome, leaving the live pre-lesson state intact."""
    probe = deepcopy(brain)
    records = []
    start = perf_counter()
    with record_settlements(records.append, label="xrp-range"):
        choice = probe.act(obs,greedy=True)
    ms = round(1000*(perf_counter()-start),3)
    info = probe.last_settlement
    steps = int(info["steps"])
    if (not info["qualified"] or not records or sum(r.steps for r in records)!=steps
            or choice.shape!=(1,4) or not 0 <= info["max_residual"] <= info["tolerance"]):
        raise ValueError("No qualified forecast.")
    pick = np.unique(np.linspace(0,steps,min(10,steps+1),dtype=int))
    def sample(field):
        parts = [getattr(records[0],field)[:1,0]]
        parts.extend(getattr(r,field)[1:,0] for r in records if r.steps)
        return np.concatenate(parts)[pick]
    state = BrainState(v=sample("potential"),activation=sample("activation"),
                       adaptation=sample("adaptation"),steps=0)
    residuals = probe.brain.residual(np.repeat(records[0].drive,len(pick),axis=0),state)
    if not np.isfinite(state.activation).all() or not np.isfinite(residuals).all():
        raise ValueError("Nonfinite activation.")
    return int(choice[0,3]), dict(steps=steps, settle_ms=ms, residual=float(info["max_residual"]),
            tolerance=float(info["tolerance"]), sweeps=pick.tolist(), residuals=residuals.tolist(),
            slots=choice[0].tolist(), states=state.activation.round(7).tolist())


class Stream:
    """One sensor-only writer. The two forecast tasks use separate checkpoints."""

    def __init__(self,root=None, *, tracking=False):
        self.tracking = tracking
        self.source = None
        root = Path(root) if root is not None else (ROOT/"front-10-12" if tracking else ROOT)
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.db = sqlite3.connect(root/"stream.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS samples(seq INTEGER PRIMARY KEY, row TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS model(id INTEGER PRIMARY KEY, version TEXT, digest TEXT, blob BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS delta(id INTEGER PRIMARY KEY, seq INTEGER, weights BLOB)")
        self.version = (TRACK_SCHEMA if tracking else SCHEMA)+"-"+sha256(SOURCE.read_bytes()).hexdigest()
        self.frozen = fresh_brain()
        self.initial = self.frozen.brain.weights.copy()
        self.mode = "learn"
        self.history = deque((json.loads(r[0]) for r in reversed(self.db.execute(
            "SELECT row FROM samples ORDER BY seq DESC LIMIT 150").fetchall())),maxlen=150)
        saved = self.db.execute("SELECT version,digest,blob FROM model").fetchone()
        if saved:
            version,digest,blob = saved
            if version!=self.version or sha256(blob).hexdigest()!=digest:
                raise ValueError("Unexpected model or damaged checkpoint. Original files preserved.")
            self.brain = restore(blob)
        else:
            if self.history:
                raise ValueError("Sensor checkpoint missing.")
            self.brain = deepcopy(self.frozen)
            with self.db:
                self._save()
        last = self.history[-1] if self.history else {}
        self.seq = last.get("seq",0)
        self.updates = last.get("updates",0)
        self.segment = last.get("segment",0)
        self.pending = None
        self.latest = None
        self.last_frame = None
        self.revision = self.updates
        self.saved_at = self.seq
        diff = self.db.execute("SELECT seq,weights FROM delta").fetchone()
        self.delta_seq, self.delta = (diff[0],np.frombuffer(diff[1],dtype='<f8').tolist()) if diff else (0,[])
        self.graph = self._graph()

    def _save(self):
        blob = checkpoint(self.brain)
        self.db.execute("INSERT OR REPLACE INTO model VALUES(1,?,?,?)",
                        (self.version,sha256(blob).hexdigest(),blob))

    def _graph(self):
        net = self.brain.connectome
        groups = sorted([[k,int(min(v)),len(v)] for k,v in net.populations.items()
                         if k!="motor/actions"],key=lambda g:g[1])
        edges = [[int(a),int(b),float(w)] for a,b,w in
                 zip(net.pre,net.post,self.brain.brain.weights,strict=True)]
        return dict(groups=groups,edges=edges,version=str(self.revision))

    def gap(self):
        if self.pending is not None:
            self.brain.reset()
            self.frozen.reset()
        self.pending = None
        self.latest = None

    def set_mode(self,mode):
        if mode not in ("learn","test","pause"):
            raise ValueError("Unknown stream mode.")
        if mode!=self.mode:
            self.gap()
            self.mode = mode

    def intent(self, cm, predicted, previous_cm):
        return dict(proposal=preview(cm,predicted,previous_cm))

    def classify(self, cm):
        return front_band(cm) if self.tracking else band(cm)

    def accept(self,row):
        if self.mode=="pause":
            return None
        try:
            stamp,raw = parse(row, tracking=self.tracking)
        except ValueError:
            self.gap()
            raise
        source = (row.get("transport"),row["powered"])
        if source != self.source:
            self.gap()
            self.source = source
        identity = (row["frame"],stamp)
        if identity==self.last_frame:
            return None
        if self.last_frame:
            old_id,old_time = self.last_frame
            dt = (stamp-old_time).total_seconds()
            if dt<=0 or (row["frame"]==old_id and dt<=MAX_INTERVAL):
                self.gap()
                raise ValueError("Out-of-order sensor frame.")
            if dt>MAX_INTERVAL or row["frame"]<old_id:
                self.gap()
        self.last_frame = identity
        actual = self.classify(raw["cm"])
        previous_cm = self.history[-1]["cm"] if self.pending is not None else None
        prior = frozen = repeat = duration = None
        changed = increases = 0
        before = self.brain.brain.weights.copy()
        if self.pending is None:
            self.segment += 1
        else:
            prev,prior,frozen,repeat = self.pending
            duration = round(1000*dt,1)
            if self.mode=="learn":
                # A -1 leaves the three actuator slots open. The only teacher is the new sonar band.
                with warnings.catch_warnings():
                    # Adjacent physical frames often encode identically. The previous frame has
                    # only been forecast on a copy, never entered twice in this continuing stream.
                    warnings.filterwarnings("ignore",message="lesson on the observations the brain just acted on.*",
                                            category=RuntimeWarning)
                    result = self.brain.lesson(prev,np.array([[-1,-1,-1,actual]]),record_demo=False)
                if not result["accepted"] or not result["qualified"]:
                    raise ValueError("Cadence refused the lesson.")
            # Commit exactly one moment after its outcome. Neither network drives the robot.
            self.brain.act(prev,greedy=True)
        current = encode(raw)
        predicted, trace = forecast(self.brain,current)
        fixed = int(self.frozen.act(current,greedy=True)[0,3])
        self.pending = (current,predicted,fixed,actual)
        delta = self.brain.brain.weights-before
        if not np.isfinite(delta).all():
            raise ValueError("Invalid weight update.")
        changed = int(np.count_nonzero(delta))
        self.seq += 1
        if changed:
            self.updates += 1
            self.revision = self.updates
            self.delta_seq = self.seq
            self.delta = delta.tolist()
            self.graph = self._graph()
        summary = dict(seq=self.seq,segment=self.segment,mode=self.mode,time=row["time"],frame=row["frame"],
                       **raw,band=actual,forecast=predicted,predicted=prior,frozen=frozen,repeat=repeat,
                       correct=None if prior is None else prior==actual,interval_ms=duration,
                       changed=changed,increased=int(np.sum(delta>0)),updates=self.updates,
                       max_change=float(np.max(np.abs(delta))),steps=trace["steps"],residual=trace["residual"],
                       tolerance=trace["tolerance"],settle_ms=trace["settle_ms"])
        if self.tracking:
            summary.update(**self.intent(raw["cm"],predicted,previous_cm),
                           powered=row["powered"], transport=row["transport"])
        with self.db:
            if changed or self.seq%150==0:
                self._save()
                self.saved_at = self.seq
            if changed:
                self.db.execute("INSERT OR REPLACE INTO delta VALUES(1,?,?)",
                                (self.seq,delta.astype('<f8').tobytes()))
            self.db.execute("INSERT INTO samples VALUES(?,?)",(self.seq,json.dumps(summary,allow_nan=False)))
            if self.seq>KEEP:
                self.db.execute("DELETE FROM samples WHERE seq<=?",(self.seq-KEEP,))
        self.history.append(summary)
        self.latest = dict(trace,frame=self.seq,stream_index=self.seq,version=str(self.revision),row=raw)
        return summary

    def close(self):
        self.db.close()
