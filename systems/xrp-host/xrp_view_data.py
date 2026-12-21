"""Read-only sources for the three-slot XRP viewer. No device or control APIs."""

from datetime import datetime, timezone
from http.client import HTTPException
import json
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from cadence_xrp.network import OUTPUTS, encode
from pilot import DATA
from wheel_learning import PORTS, score
import xrp_trace


_STATE = "http://127.0.0.1:8791/state"
_FIELDS = ("left", "right", "cm", "powered", "button", "imu",
           "delta_encoder_counts", "previous", "commanded_degrees")


class _LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


# Even a misconfigured local service must not send the monitor to another URL.
urlopen = build_opener(ProxyHandler({}), _LocalOnly()).open


def graph_packet(profile):
    if profile not in ("floor", "stand", "demo"):
        raise ValueError("Unknown XRP model profile.")
    return xrp_trace.topology(profile)


def _row(raw):
    # Whitelist fields before inference. The lab also serves a private teaching
    # token and an independent navigation result, neither of which belongs here.
    row = {key: raw.get(key) for key in _FIELDS}
    for key in ("powered", "button"):
        if row[key] is not None and type(row[key]) is not bool:
            raise ValueError("Invalid switch or button.")
    encode(row)  # Validate pose, feedback channels and any preceding command.
    return row


def _iso(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Missing time zone.")
    return stamp.astimezone(timezone.utc).isoformat()


def _live():
    with urlopen(_STATE, timeout=2.5) as response:
        current = json.loads(response.read(32768))
    if not isinstance(current, dict) or current.get("connected") is not True:
        raise ValueError("No live connection.")
    age, number = current.get("age_ms"), current.get("frame")
    stand = current.get("stand", False)
    if (type(age) not in (int, float) or not 0 <= age <= 1300
            or type(number) is not int or number < 1 or type(stand) is not bool):
        raise ValueError("Invalid or stale live frame.")
    profile = "stand" if stand else "floor"
    row = _row(current)
    stamp = _iso(current["time"]) if current.get("time") is not None else None
    frame = dict(xrp_trace.frame(profile, row), frame=f"live-{profile}-{number}-{stamp or ''}",
                 time=stamp, row=row, label="Live · Wheels up" if stand else "Live · Floor")
    return profile, [frame]


def _pulse(stand, number, checkpoint, log):
    trial = json.loads((stand / f"trial-{number:03d}.json").read_text())
    step = trial["completed_attempt"]
    event = trial["completed_event" if number == 2 else "viewer_event"]
    if not (
        trial["trial"] == number and trial["checkpoint"] == checkpoint
        and trial["wheel_ports"] == step["wheel_ports"] == PORTS
        and trial["operator_observation"].startswith("Both wheels turned forward and stopped")
        and log.count(step) == 1 and step["outcome"] == "Command finished" and "error" not in step
        and step["stand"] is True and step["approved"] == "forward"
        and step["decision"]["qualified"] is True and step["decision"]["choice"] == "forward"
        and event["phase"] == "finished" and event["issued_at"] == step["time"]
        and event["action"] == "forward" and event["counts"] == step["delta_encoder_counts"]
        and event["after"] == step["after"] and event["before"] == step["before"]
        and step["after"]["powered"] is True and step["after"]["button"] is False
    ):
        raise ValueError("Inconsistent wheel recording.")
    score(step["delta_encoder_counts"])
    row = _row(dict(step["after"], previous="forward",
                    delta_encoder_counts=step["delta_encoder_counts"]))
    # Trial 002 predates the explicit returned_at field. Its viewer logged the
    # finished event in Unix seconds immediately after receiving the USB reply.
    stamp = (_iso(step["returned_at"]) if "returned_at" in step else
             datetime.fromtimestamp(event["timestamp"], timezone.utc).isoformat())
    if datetime.fromisoformat(stamp) < datetime.fromisoformat(_iso(step["time"])):
        raise ValueError("Invalid wheel recording time.")
    return dict(xrp_trace.frame("stand", row), frame=f"pulse-{number:03d}",
                time=stamp, row=row, label=f"Recorded · Trial {number:03d}")


def _pulses():
    stand = DATA / "stand"
    checkpoint = json.loads((stand / "first-trial.json").read_text())["raised_checkpoint"]
    log = [json.loads(line) for line in (DATA / "steps.jsonl").read_text().splitlines()]
    return "stand", [_pulse(stand, n, checkpoint, log) for n in (2, 3)]


def _demo():
    # Fixed inputs and synthetic responses from cadence_xrp.offline.demo().
    poses = [(.1, .1, 40), (.85, .85, 40), (.85, .1, 40), (.1, .85, 40), (.85, .85, 20)]
    rows = []
    feedback = dict(delta_encoder_counts=[0, 0])
    for action, (x, y, cm) in zip(OUTPUTS, poses, strict=True):
        rows.append(_row(dict(left=x, right=y, cm=cm, imu=[0, 0, 1, 0, 0, 0], **feedback)))
        left, right, arm = OUTPUTS[action]
        feedback = dict(previous=action, commanded_degrees=90 if arm else None,
                        delta_encoder_counts=[30 * left, 30 * right])
    frames = []
    traces = xrp_trace.sequence("demo", rows)
    for i, (action, row, result) in enumerate(zip(OUTPUTS, rows, traces, strict=True), 1):
        if result["choice"] != action:
            raise ValueError("Synthetic action sequence diverged.")
        frames.append(dict(result, frame=f"demo-{i}", time=None, row=row,
                           label=f"Synthetic · {action.title()}"))
    return "demo", frames


def read_packet(source):
    if source not in ("live", "pulses", "demo"):
        raise ValueError("Unknown XRP input source.")
    try:
        if source == "live":
            profile, frames = _live()
        elif source == "pulses":
            profile, frames = _pulses()
        else:
            profile, frames = _demo()
    except (OSError, HTTPException, KeyError, ValueError, TypeError, RuntimeError,
            OverflowError, AttributeError, RecursionError):
        # Do not relay errors or arbitrary message fields from upstream to the camera.
        message = {"live": "Waiting for a fresh XRP reading and a verified settlement.",
                   "pulses": "The two recorded XRP pulses could not be verified.",
                   "demo": "The synthetic XRP sequence could not be verified."}
        return dict(source="xrp", mode=source, message=message[source])
    return dict(source="xrp", mode=source, profile=profile, frames=frames)
