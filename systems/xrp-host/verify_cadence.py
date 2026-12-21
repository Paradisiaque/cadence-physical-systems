"""Archived verification procedure. Original private inputs and digests are absent.

Run .venv/bin/python -B verify_cadence.py. JSON goes to stdout. Any failed check
exits nonzero. This replays the installed Cadence solver directly. It never
imports a transport, the board program, the viewer or the motion launcher.
"""
from base64 import urlsafe_b64encode
from datetime import datetime
from hashlib import sha256
from importlib.metadata import distribution
from inspect import getfile
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys

import cadence
from cadence import Brain, PopulationCode
import numpy as np

from cadence_xrp.network import XRPBrain, encode


ROOT = Path(__file__).resolve().parent
TELEMETRY = "data/connection/telemetry-UNAVAILABLE_PRIVATE_SESSION.jsonl"
BENCH = "data/connection/bench.jsonl"
LINK = "data/connection/ble-proof-UNAVAILABLE_PRIVATE_SESSION.json"
AT = "UNAVAILABLE_PRIVATE_TIMESTAMP"
FLOOR = "data/full/offline/floor/brain.npz"
STAND = "data/full/offline/stand/brain.npz"
PILOT = "data/stand/brain-2.npz"
# Reference digests collected during verification, not signatures made by the XRP.
REFERENCE = {
    LINK: "UNAVAILABLE_PRIVATE_EVIDENCE",
    TELEMETRY: "UNAVAILABLE_PRIVATE_EVIDENCE",
    FLOOR: "UNAVAILABLE_PRIVATE_EVIDENCE",
    STAND: "UNAVAILABLE_PRIVATE_EVIDENCE",
    PILOT: "UNAVAILABLE_PRIVATE_EVIDENCE",
}
BENCH_LINE_SHA256 = "UNAVAILABLE_PRIVATE_EVIDENCE"
SOURCES = ("bluetooth_bench.py", "pilot.py", "cadence_xrp/network.py", "cadence_xrp/guards.py",
           "cadence_xrp/connection.py", "cadence_xrp/bluetooth.py", "cadence_xrp/ble_guard.py",
           "cadence_xrp/usb.py", "cadence_xrp/hardware.py", "cadence_xrp/xrp_step.py")
STOP, FORWARD = [0, 0, 0], [1, 1, 0]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def installation():
    """Check actual imported code against the local distribution's RECORD."""
    dist = distribution("cadence-net")
    check(dist.version == "0.110.1", "Expected the archived cadence-net version.")
    sources = {}
    for entry in dist.files or ():
        name = str(entry)
        if not (name.startswith("cadence/") and name.endswith(".py")):
            continue
        digest = sha256(entry.locate().read_bytes())
        encoded = urlsafe_b64encode(digest.digest()).decode().rstrip("=")
        check(entry.hash and entry.hash.mode == "sha256" and entry.hash.value == encoded,
              f"Installed source differs from RECORD for {name}.")
        sources[name] = digest.hexdigest()
    for obj, name in ((cadence, "cadence/__init__.py"), (Brain, "cadence/generic.py")):
        check(name in sources and Path(getfile(obj)).resolve() == dist.locate_file(name).resolve(),
              "Imported module is outside the installed Cadence distribution.")
    return dict(distribution=dist.name, version=dist.version, numpy=np.__version__,
                brain_class=f"{Brain.__module__}.{Brain.__name__}",
                sources_matching_local_RECORD=len(sources),
                source_sha256={k: sources[k] for k in ("cadence/generic.py", "cadence/brain.py",
                                                      "cadence/learning.py")})


def load_full(path):
    brain = Brain.load(ROOT/path, backend="cpu")
    brain.reset()
    layout = brain.describe()["layout"]
    expected = dict(inputs=46, modules=[32, 24], observers=[8], actions=6, slots=[2, 2, 2],
                    neurons=278, synapses=8176)
    for key, value in expected.items():
        check(layout[key] == value, f"Unexpected {key} in {path}.")
    fresh = XRPBrain().brain
    graph = brain.connectome
    check(brain.senses == fresh.senses and brain.learner.config.qualified and
          brain.working_memory is not None and brain.recall is not None and
          graph.n == 278 and len(graph.pre) == 8176 and
          np.array_equal(graph.pre, fresh.connectome.pre) and
          np.array_equal(graph.post, fresh.connectome.post), "Unexpected Cadence graph.")
    weights = brain.brain.weights
    changed = int(np.count_nonzero(weights != fresh.brain.weights))
    check(np.isfinite(weights).all() and changed > 0 and brain.learner.updates > 0,
          "Checkpoint has no evidence of finite learned weights.")
    return brain, dict(**expected, backend=brain.brain.backend, senses=layout["senses"],
                       learner_updates=int(brain.learner.updates), weights_different_from_seed=changed)


def solve(brain, row):
    # Only the encoder is shared with the application. Bypass its choice mapping
    # and use the installed solver's three raw motor readouts directly.
    raw = brain.act(encode(row), greedy=True)
    info = brain.last_settlement
    check(raw.shape == (1, 3) and info["qualified"] is True and
          0 <= info["max_residual"] <= info["tolerance"] == .0003, "Cadence refused a reading.")
    return dict(slots=raw[0].tolist(), qualified=info["qualified"], steps=info["steps"],
                residual=info["max_residual"], tolerance=info["tolerance"])


def compare(actual, recorded, action, slots):
    check(recorded["qualified"] is True and recorded["choice"] == action and
          actual["slots"] == recorded["slots"] == slots and actual["steps"] == recorded["steps"] and
          0 <= recorded["residual"] <= recorded["tolerance"] == .0003, "Decision mismatch.")


def replay_telemetry(brain):
    rows = [json.loads(line) for line in (ROOT/TELEMETRY).read_bytes().splitlines()]
    check(len(rows) == 20, "Expected twenty Bluetooth telemetry records.")
    previous = None
    errors = []
    for i, entry in enumerate(rows, 1):
        stamp = datetime.fromisoformat(entry["time"])
        row = entry["row"]
        check(stamp.tzinfo and (previous is None or previous < stamp) and entry["transport"] == "ble"
              and isfinite(entry["ms"]) and entry["ms"] > 0 and row["powered"] is False
              and row["button"] is False and len(row["imu"]) == 6 and len(row["encoder_counts"]) == 2
              and len(row["delta_encoder_counts"]) == 2, f"Invalid telemetry frame {i}.")
        previous = stamp
        actual = solve(brain, row)
        recorded = entry["decision"]
        compare(actual, recorded, "stop", STOP)
        check(isclose(actual["residual"], recorded["residual"], rel_tol=1e-9, abs_tol=1e-12),
              f"Residual mismatch at frame {i}.")
        errors.append(abs(actual["residual"] - recorded["residual"]))
    return dict(checkpoint=FLOOR, transport_reported="ble", powered=False, frames=len(rows),
                first=rows[0]["time"], last=rows[-1]["time"], qualified_stop_matches=len(errors),
                slots=STOP, maximum_absolute_residual_difference=max(errors),
                median_logged_ms=round(median(e["ms"] for e in rows), 2))


def replay_bench(brain):
    # The journal is append-only in normal use. Select the archived line, so
    # later trials do not become inputs to the historical decision.
    lines = [line for line in (ROOT/BENCH).read_bytes().splitlines(keepends=True)
             if json.loads(line)["time"] == AT]
    check(len(lines) == 1 and sha256(lines[0]).hexdigest() == BENCH_LINE_SHA256,
          "Expected the original Bluetooth bench entry exactly once.")
    entry = json.loads(lines[0])
    check(entry["transport"] == "ble" and entry["action"] == "forward" and
          entry["outcome"] == "Command finished" and entry["wheel_ports"] == {"left": 3, "right": 2}
          and entry["delta_encoder_counts"] == entry["total_encoder_change"] == [34, 43]
          and entry["servo_port"] is None, "Unexpected bench result.")
    pilot = Brain.load(ROOT/PILOT, backend="cpu")
    check(pilot.connectome.n == 83 and len(pilot.connectome.pre) == 1536, "Unexpected pilot graph.")
    code = PopulationCode([(0, 1), (0, 1), (0, 60)], per=10)
    for name in ("preview", "row"):
        row = entry[name]
        check(row["powered"] is True and row["button"] is False, "Unexpected bench switch state.")
        # Pilot index 1 is Forward. Only the final preview and approval were retained.
        choice = pilot.predict(code([row["left"], row["right"], row["cm"]]))
        check(choice.tolist() == [1] and pilot.last_settlement["qualified"], "Pilot disagrees.")
        actual = solve(brain, row)
        check(actual["slots"] == FORWARD, "Stand preview disagrees.")
    compare(actual, entry["decision"], "forward", FORWARD)
    feedback = dict(entry["after"], previous="forward", delta_encoder_counts=entry["delta_encoder_counts"])
    after = solve(brain, feedback)
    compare(after, entry["feedback_decision"], "forward", FORWARD)
    # Controlled offline comparison. Preserve the reflectance pair, change only
    # distance, and reset the stream each time to remove the effect of history.
    control = []
    for cm in (entry["row"]["cm"], 18.91753, entry["row"]["cm"]):
        brain.reset()
        control.append(dict(cm=cm, **solve(brain, dict(entry["row"], cm=cm))))
    check([d["slots"] for d in control] == [FORWARD, STOP, FORWARD], "Distance control failed.")
    return dict(time=AT, checkpoint=STAND, transport_reported=entry["transport"],
                pilot_checkpoint=PILOT, pilot_replay="Forward at preview and approval",
                action_requested=entry["action"], outcome_reported=entry["outcome"],
                wheel_ports=entry["wheel_ports"], encoder_changes_reported=entry["delta_encoder_counts"],
                approval_replay=actual, approval_logged=entry["decision"],
                feedback_replay=after, feedback_logged=entry["feedback_decision"],
                archived_line_sha256=BENCH_LINE_SHA256, offline_distance_control=control)


def replay_link(brain):
    entry=json.loads((ROOT/LINK).read_text())
    check(entry["transport"] == entry["selector"] == "ble" and not entry["usb_fallback"]
          and entry["client_class"] == "BleakClient" and entry["checkpoint_sha256"] == REFERENCE[FLOOR],
          "Unexpected transport or checkpoint.")
    markers=set()
    ticks=[]
    ms=[]
    for sample in entry["samples"]:
        marker, tick, values=json.loads(sample["reply"])
        row=sample["reading"]
        check(marker == sample["marker"] and repr(marker) in sample["request"]
              and tick == sample["ticks_ms"] and sample["actuator_request_sent"] is False
              and values==[row[k] for k in ("left","right","cm","powered","button")],
              "Invalid request and reply pair.")
        brain.reset()
        actual=solve(brain,row)
        compare(actual,sample["full"],"forward",FORWARD)
        check(isclose(actual["residual"],sample["full"]["residual"],rel_tol=1e-9,abs_tol=1e-12),
              "Sensor-only checkpoint mismatch.")
        markers.add(marker)
        ticks.append(tick)
        ms.append(sample["round_trip_ms"])
    check(len(ticks)==len(markers)==5 and all(x<y for x,y in zip(ticks,ticks[1:])),
          "Missing marker or repeated device ticks.")
    return dict(transcript=LINK,transport=entry["transport"],client=entry["client_class"],
                unique_returned_markers=len(markers),ticks_ms=ticks,median_round_trip_ms=median(ms),
                qualified_forward_replays=len(ticks),physical_commands=0)


def verify():
    library = installation()
    digests = {name: sha256((ROOT/name).read_bytes()).hexdigest()
               for name in (*REFERENCE, BENCH, *SOURCES)}
    for name, expected in REFERENCE.items():
        check(digests[name] == expected, f"Archived file changed: {name}")
    floor, floor_graph = load_full(FLOOR)
    stand, stand_graph = load_full(STAND)
    return dict(result="Offline replay passed", library=library,
                graphs={"floor": floor_graph, "stand": stand_graph},
                slot_order=["left wheel", "right wheel", "arm"],
                telemetry=replay_telemetry(floor), bench=replay_bench(stand),
                sensor_only_link=replay_link(floor),
                limits=[
                    "Local hashes document current files. Neither hashes nor the logs authenticate a radio transmission.",
                    "The bench log omits the first reading and four earlier previews. Slots and steps match, but the full memory state and exact bench residuals cannot be reconstructed.",
                    "An operator requested Forward. Both models had to agree. The feedback decision issued no second command.",
                    "Encoder changes do not establish ground travel, servo movement or continuous autonomous driving.",
                    "The separate live viewer forecasts sensor readings and sends no motion commands.",
                ], current_file_sha256=digests)


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"Verification failed. {exc}")
