"""Private, read-only Cadence viewer. Live data comes from the existing sensor lab."""
import argparse
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Lock
import time
from urllib.request import urlopen
import webbrowser

from action_feed import read_event
from balance import latest_packet
from brain_trace import graph, trace
from course import simulate
from pilot import DATA, Pilot, create_brain, evaluate
from xrp_view_data import graph_packet, read_packet
from xrp_learning_view import learning_packet

BASE = Path(__file__).resolve().parent
LAB = "http://127.0.0.1:8791"
URL = "http://127.0.0.1:8792"
MIME = {"brain": "text/html; charset=utf-8", "studio.mjs": "text/javascript",
        "scene.mjs": "text/javascript", "inter.woff2": "font/woff2",
        "cortex.bin": "application/octet-stream", "camera.css":"text/css"}
MIME.update(dict.fromkeys(("xrp-scene.mjs", "xrp-model.js", "xrp-software.js",
                           "vendor/three.module.min.js", "vendor/BufferGeometryUtils.js",
                           "vendor/RoundedBoxGeometry.js"), "text/javascript"))
MIME["vendor/LICENSE"]="text/plain; charset=utf-8"
MIME["mark.svg"]="image/svg+xml"
inputs = ("cm","left","right","powered","button")
outputs = ("choice","steps","residual","budget","settle_ms","qualified","tolerance")
film_key = secrets.token_hex(24)
lock = Lock()
xrp_lock = Lock()


def encode(body):
    return json.dumps(body,separators=(",",":"),allow_nan=False).encode()


def packet(brain, row, decision):
    return {**row, **decision, **trace(brain, row, decision)}


def archive_packet(brain, row):
    """Verify a historical decision and reconstruct its sweeps on this CPU."""
    current = evaluate(brain, row)
    for field in ("choice", "steps", "qualified", "budget", "tolerance"):
        if current[field] != row[field]:
            raise ValueError(f"Archived decision differs on {field}")
    # For residuals near 1e-9 a purely relative test demands agreement to
    # 1e-19 across CPUs. Allow final-digit roundoff only for archived data.
    if (not current["qualified"] or not 0 <= row["residual"] <= row["tolerance"]
            or not math.isclose(current["residual"], row["residual"],
                                rel_tol=1e-10, abs_tol=1e-14)):
        raise ValueError("Archived settlement residual differs from reconstruction")
    # Keep measured timings and residuals intact. The trace independently
    # checks the local solve, including every stopping and action condition.
    return {**row, **trace(brain, row, current)}


@lru_cache(maxsize=2)
def balance_snapshot(stand, version):
    # The trainer commits each full checkpoint directory by rename.
    return encode(latest_packet(stand))


def wheel_view():
    stand = DATA/"stand"
    folder = stand/"balance"
    stamp = folder.stat().st_mtime_ns if folder.exists() else None
    with lock:
        return balance_snapshot(stand, stamp)


@lru_cache(maxsize=2)
def full_snapshot(stand, version):
    return encode(learning_packet(stand))


def full_view():
    # Only consume complete runs. A temporary training directory is invisible.
    stand = DATA/"stand"
    runs = sorted((stand/"full-learning").glob("run-*"))
    memory_runs = sorted((stand/"memory-learning").glob("run-*"))
    recent = [stand.parent/"full"/"offline"/"stand"/"brain.npz"]
    if memory_runs:
        recent.append(stand.parent/"steps.jsonl")
    for run in runs[-2:] + memory_runs[-2:]:
        recent.extend((run/"candidate.npz", run/"update.json"))
    version = (tuple(runs), tuple(memory_runs),
               tuple((str(p), p.stat().st_mtime_ns if p.is_file() else None) for p in recent))
    with xrp_lock:
        return full_snapshot(stand, version)


@lru_cache(maxsize=2)
def study(source):
    if source=="course":
        brain, rows, track = simulate()
        frames=[]
        for row in rows:
            decision=evaluate(brain,row)
            if row["choice"]!=decision["choice"]:
                raise ValueError("Virtual policy changed.")
            frames.append(packet(brain,row,decision))
        return encode(dict(source=source,graph=graph(brain),frames=frames,track=track))
    if source!="archive":
        raise ValueError("Unknown recording.")
    brain=create_brain()
    recording = DATA / "recordings.json"
    if recording.exists():
        rows = json.loads(recording.read_text())
    else:
        # A clean checkout can show the recorded experiment 001 frames. This
        # in-memory refit is isolated from the live policy and writes no files.
        from learn_distance import fit_archive
        from replay import replay
        rows = replay(fit_archive()[0])
    frames=[archive_packet(brain,row) for row in rows]
    return encode(dict(source=source,graph=graph(brain),frames=frames))


@lru_cache(maxsize=2)
def model(lesson_count,stamp,stand=False):
    saved=Pilot(DATA/"stand") if stand else Pilot()
    if len(saved.examples)!=lesson_count:
        raise ValueError("Navigation lessons changed. Waiting for the same checkpoint.")
    return saved.brain, graph(saved.brain)


def live_packet():
    # No new serial connections and no actuator calls. Don't echo teaching tokens.
    event=read_event(DATA)
    if event:
        stand=bool(event.get("stand",False))
        row={k:event["row"][k] for k in inputs}
        decision=event["decision"]
        count=event["lessons"]
        row["frame"]=event["id"]
        row["event"]={k:event.get(k) for k in ("session","phase","action","counts","after","before",
                                              "degrees","sample_age_seconds","age_seconds")}
    else:
        with urlopen(LAB+"/state", timeout=2.5) as reply:
            current=json.load(reply)
        stand=bool(current.get("stand",False))
        if not current["connected"] or not current["qualified"] or current["age_ms"]>1300:
            return dict(source="live",stand=stand,message=current.get("message") or "No verified settlement")
        row={k:current[k] for k in (*inputs,"frame","time","proximity")}
        decision={k:current[k] for k in outputs}
        count=sum(current["taught"].values())
    with lock:
        labels=(DATA/"stand" if stand else DATA)/"lessons.json"
        stamp=labels.stat().st_mtime_ns if labels.exists() else 0
        brain,net=model(count,stamp,stand)
        if not isinstance(count,int) or count<0:raise ValueError("Invalid lesson count")
        frame=packet(brain,row,decision)
    return dict(source="live",stand=stand,lessons=count,graph=net,frames=[frame])


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def local(self):
        return (self.headers.get("Host")=="127.0.0.1:8792"
                and self.headers.get("Origin",URL)==URL
                and self.headers.get("Sec-Fetch-Site","none") in ("none","same-origin"))

    def reply(self,body,kind="application/json",code=200):
        self.send_response(code)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; media-src 'self' blob:")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_GET(self):
        path=self.path.split("?")[0][1:] or "brain"
        # Permit navigation between the two local windows only for HTML.
        navigation=(self.path in ("/", "/brain")
                    and self.headers.get("Sec-Fetch-Site")=="same-site"
                    and self.headers.get("Sec-Fetch-Mode")=="navigate"
                    and self.headers.get("Sec-Fetch-Dest")=="document"
                    and self.headers.get("Host")=="127.0.0.1:8792")
        if not (self.local() or navigation):
            return self.reply(b'{}',code=403)
        try:
            if path in MIME:
                asset="brain.html" if path=="brain" else path
                return self.reply((BASE/"theater"/asset).read_bytes(),MIME[path])
            if path=="session":
                return self.reply(encode({"key":film_key}))
            if path=="live":
                return self.reply(encode(live_packet()))
            if path=="balance":
                return self.reply(wheel_view())
            if path=="xrp/learning":
                return self.reply(full_view())
            if path in ("xrp/live","xrp/pulses","xrp/demo"):
                with xrp_lock:
                    body=encode(read_packet(path.split("/")[1]))
                return self.reply(body)
            if path in ("xrp/graph/stand","xrp/graph/floor","xrp/graph/demo"):
                with xrp_lock:
                    body=encode(graph_packet(path.split("/")[-1]))
                return self.reply(body)
            if path in ("course","archive"):
                return self.reply(study(path))
            return self.reply(b'{}',code=404)
        except (RuntimeError,ValueError,KeyError,OSError,TypeError) as e:
            return self.reply(encode({"message":str(e)[:200]}),code=503)

    def do_POST(self):
        # The sole write endpoint saves a local video under a server-generated name.
        if (not self.local() or self.path!="/film" or self.headers.get("Origin")!=URL
                or self.headers.get("X-Film-Key")!=film_key):
            return self.reply(b'{}',code=403)
        kind=self.headers.get_content_type()
        size=self.headers.get("Content-Length","")
        if kind not in ("video/mp4","video/webm") or not size.isdigit() or not 32<int(size)<=300_000_000:
            return self.reply(b'{}',code=400)
        ext=kind.split("/")[-1]
        name=datetime.now().strftime("Cadence-%Y%m%d-%H%M%S-%f.")+ext
        file=BASE/"Films"/name
        temp=file.with_suffix(".part")
        try:
            header=self.rfile.read(16)
            if len(header)!=16 or not (header[4:8]==b"ftyp" if ext=="mp4" else header[:4]==b"\x1aE\xdf\xa3"):
                return self.reply(b'{}',code=400)
            file.parent.mkdir(exist_ok=True)
            with temp.open("xb") as f:
                f.write(header)
                left=int(size)-16
                while left:
                    data=self.rfile.read(min(left, 1<<20))
                    if not data:raise OSError("Incomplete capture")
                    left-=len(data)
                    f.write(data)
            temp.replace(file)
        except OSError:
            temp.unlink(missing_ok=True)
            return self.reply(b'{}',code=500)
        self.reply(encode({"file":name}))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--open",action="store_true")
    args.add_argument("--lab",action="store_true")
    opt=args.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",8792),Handler) as server:
        child=None
        try:
            with urlopen(LAB+"/",timeout=2) as r:
                if b"XRP lab" not in r.read():
                    raise RuntimeError("Port 8791 belongs to a different app.")
        except OSError:
            child=subprocess.Popen([sys.executable,str(BASE/"app.py")],cwd=BASE)
            for _ in range(40):
                try:
                    with urlopen(LAB+"/",timeout=.3) as r:
                        if b"XRP lab" in r.read(): break
                except OSError:
                    time.sleep(.12)
            else:
                if child.poll() is None: child.terminate()
                raise RuntimeError("Sensor dashboard did not start.")
        print("Cadence brain view · "+URL+"/brain",flush=True)
        if opt.open:webbrowser.open(URL+"/brain")
        if opt.lab:webbrowser.open(LAB+"/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if child and child.poll() is None:
                child.send_signal(2)
                child.wait(timeout=6)
