"""One-way camera telemetry from the attended terminal to the local viewer.

Only the terminal writes events. No controller code imports or uses read_event.
The queue keeps serialization and filesystem calls outside the decision path.
"""

import json
import os
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile
from threading import Thread
import time


_FILE = "action-view.json"
_TTL = {"preview": 60, "waiting": 12, "dispatch": 4, "finished": 6,
        "aborted": 3, "unconfirmed": 6}


def read_event(folder):
    """Return the newest fresh operator event. No robot or serial side effects."""
    try:
        raw = (Path(folder) / _FILE).read_bytes()
        if len(raw) > 16384:
            return None
        event = json.loads(raw)
        now = time.time()
        age = now - event["timestamp"]
        sample_age = now - event["sample_time"]
        if not (0 <= age <= _TTL[event["phase"]] and sample_age >= age):
            return None
        if not isinstance(event["row"], dict) or not isinstance(event["decision"], dict):
            return None
        if event["action"] not in ("forward", "left", "right", "signal"):
            return None
        if event["decision"]["choice"] != event["action"]:
            return None
        if not isinstance(event["id"], str):
            return None
        event.update(age_seconds=round(age, 3), sample_age_seconds=round(sample_age, 3))
        # Reject e.g. nonfinite numbers before the HTTP server serializes the payload.
        json.dumps(event, allow_nan=False)
        return event
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None


def _write(folder, event):
    body = json.dumps(event, allow_nan=False)
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=folder, delete=False) as output:
            tmp = Path(output.name)
            output.write(body)
        os.replace(tmp, folder / _FILE)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _publish(folder, pending):
    for event in iter(pending.get, None):
        try:
            _write(folder, event)
        except (OSError, ValueError, TypeError, OverflowError):
            # Telemetry is optional. The original command log remains authoritative.
            continue


class ActionFeed:
    """One session per attended step. No connection to the XRP is needed here."""

    def __init__(self, folder, lessons):
        self.pending = SimpleQueue()
        self.worker = Thread(target=_publish, args=(Path(folder), self.pending), daemon=True)
        self.session = str(time.time_ns())
        self.phase = None
        self.payload = dict(session=self.session, lessons=lessons, before=None, after=None,
                            counts=None, servo_port=None, degrees=None, issued_at=None)

    def __enter__(self):
        try:
            self.worker.start()
        except (RuntimeError, OSError):
            self.worker = None
        return self

    def mark(self, phase, **fields):
        """Use an immutable snapshot of the flat fields. Sensor dicts are never mutated."""
        now = time.time()
        if "row" in fields:
            fields["sample_time"] = now
        self.phase = phase
        self.payload.update(fields)
        if self.worker:
            self.pending.put(dict(self.payload, phase=phase, timestamp=now,
                                  id=f"{self.session}-{phase}"))

    def __exit__(self, *_):
        if self.phase in ("preview", "waiting"):
            self.mark("aborted")
        elif self.phase == "dispatch":
            self.mark("unconfirmed")
        if self.worker:
            self.pending.put(None)
            self.worker.join(timeout=0.15)
