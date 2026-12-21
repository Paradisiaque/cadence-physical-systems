"""Local sensor-only experiment. A single sampler runs independently of the viewer."""
import argparse
import csv
from datetime import datetime,timezone
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import secrets
import signal
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
import webbrowser

from sensor_stream import HERE, ROOT, Stream, parse
from sonar_map import Scan, ScanArchive

LAB = "http://127.0.0.1:8791/state"
HOST = "127.0.0.1:8793"
URL = "http://"+HOST
ASSETS = {"sensors.html":"text/html", "sensor.css":"text/css", "mark.svg":"image/svg+xml",
          "inter.woff2":"font/woff2"}
ASSETS.update(dict.fromkeys(("sensor-ui.mjs","sonar-map.mjs","sensor-scene.mjs","xrp-model.js","xrp-scene.mjs",
                            "xrp-software.js","vendor/three.module.min.js","vendor/RoundedBoxGeometry.js",
                            "vendor/BufferGeometryUtils.js"),"text/javascript"))


class XRPOffline(ValueError):
    """The lab has no active sensor connection."""


def read_lab(tracking=False):
    with urlopen(LAB,timeout=2) as response:
        row=json.load(response)
    if tracking and row.get("connected") and not row.get("scan_id"):
        # Ask a running, non-mapping dashboard to start sampling yaw as well.
        with urlopen(LAB.removesuffix("/state")+"/scan",timeout=2) as response:
            row=json.load(response)
    if row.get("connected") is False:
        raise XRPOffline(row.get("transport_note") or row.get("message") or "XRP offline.")
    try:
        stamp=datetime.fromisoformat(row.get("time"))
    except (TypeError, ValueError) as exc:
        raise XRPOffline("Invalid XRP reading time.") from exc
    if stamp.tzinfo is None or not -.1 <= (datetime.now(timezone.utc)-stamp).total_seconds() < .5:
        raise XRPOffline("Stale sensor reading. Waiting for fresh XRP data.")
    return row


def pack(obj):
    return json.dumps(obj,separators=(",",":"),allow_nan=False).encode()


def stats(rows):
    recent=rows[-100:]
    pairs=[r for r in recent if r["predicted"] is not None]
    def score(items):
        return dict(n=len(items),**{k:sum(r[k]==r["band"] for r in items)
                                    for k in ("predicted","repeat","frozen")})
    return dict(all=score(pairs),changes=score([r for r in pairs if r["repeat"]!=r["band"]]),
                bands=len(set(r["band"] for r in recent)))


class Service:
    def __init__(self,root=None,*,tracking=False):
        self.tracking=tracking
        self.scan=Scan() if tracking else None
        self.reset=Event()
        self.root=Path(root) if root is not None else (ROOT/"front-10-12" if tracking else ROOT)
        self.archive=ScanArchive(self.root) if tracking else None
        self.lock=Lock()
        self.stop=Event()
        self.key=secrets.token_urlsafe(24)
        self.requested="learn"
        self.generation=0
        self.public=dict(mode="learn",tracking=tracking,message="Connecting to the XRP lab…",seq=0)
        self.updated=monotonic()
        self.graph=None
        self.delta=None

    def control(self,mode):
        if mode=="reset-map" and self.tracking:
            self.reset.set()
            return
        if mode not in ("learn","test","pause"):
            raise ValueError("Unknown mode.")
        with self.lock:
            self.requested=mode
            self.generation+=1

    def publish(self,stream,message="",*,transport=None,transport_note="",offline=False,powered=None):
        history=list(stream.history)
        recent=[r for r in history if r["segment"]==stream.segment]
        samples=[{k:r[k] for k in ("seq","time","cm","left","right","band","predicted","changed")}
                 for r in recent[-100:]]
        update = next((r for r in reversed(history) if r["changed"]),None)
        data=dict(message=message,mode=stream.mode,seq=stream.seq,revision=str(stream.revision),
                  transport=transport,transport_note=transport_note,offline=offline,
                  saved_at=stream.saved_at,updates=stream.updates,delta_seq=stream.delta_seq,
                  last_change=update,frame=stream.latest if not message else None,
                  row=recent[-1] if recent and stream.latest and not message else None,
                  samples=samples,stats=stats(recent))
        if self.tracking:
            current=data["row"] or {}
            data.update(tracking=True,map=self.scan.packet(), powered=current.get("powered",powered),
                        proposal=current.get("proposal","Wait"))
            try:
                self.archive.record(data["map"],transport)
            except OSError as exc:
                data["map"]["status"]="Scan save failed. Use JSON to export."
                print("Could not save scan.",exc,flush=True)
        with self.lock:
            self.graph=stream.graph
            self.delta=stream.delta
            self.public=data
            self.updated=monotonic()

    def snapshot(self,revision):
        with self.lock:
            data=dict(self.public)
            if monotonic()-self.updated>1.3 and (data.get("frame") or (data.get("map") or {}).get("live")):
                data.update(message="Sensor stream interrupted.",frame=None,row=None,
                            transport=None,transport_note="",proposal="Wait",powered=None)
                if self.tracking:
                    data["map"]=dict(data["map"], live=False, cm=None, yaw=None, status="Scan interrupted.")
            if self.graph and self.graph["version"]!=revision:
                data.update(graph=self.graph,delta=self.delta)
            return data

    def sample(self):
        stream=Stream(self.root,tracking=self.tracking)
        generation=0
        try:
            while not self.stop.is_set():
                start=monotonic()
                with self.lock:
                    target,self_gen=self.requested,self.generation
                if self_gen!=generation:
                    stream.set_mode(target)
                    generation=self_gen
                if self.reset.is_set():
                    self.reset.clear()
                    self.scan=Scan()
                    stream.gap()
                message=""
                offline=False
                transport=None
                powered=None
                transport_note=""
                if target=="pause":
                    message="Sampling paused. Weights saved."
                    if self.scan:
                        self.scan.gap()
                else:
                    try:
                        row=read_lab(self.tracking)
                        transport=row.get("transport")
                        transport_note=row.get("transport_note","")
                        powered=row.get("powered")
                        if self.scan:
                            self.scan.update(row)
                        parse(row,tracking=self.tracking)
                    except (OSError,ValueError,TypeError,KeyError) as exc:
                        stream.gap()
                        offline=isinstance(exc,(XRPOffline,OSError))
                        if self.scan and (offline or not isinstance(exc,ValueError)):
                            self.scan.gap()
                        message=str(exc) if isinstance(exc,ValueError) else "Waiting for the local XRP lab on port 8791."
                    else:
                        try:
                            with self.lock:
                                if generation!=self.generation:
                                    continue
                                accepted=stream.accept(row)
                            if accepted is None:
                                self.stop.wait(.05)
                                continue
                        except (ValueError,RuntimeError,FloatingPointError) as exc:
                            # Restore committed parameters on any failed forecast or update.
                            print("Sensor stream stopped safely.",exc,flush=True)
                            stream.close()
                            stream=Stream(self.root,tracking=self.tracking)
                            stream.set_mode("pause")
                            self.control("pause")
                            message="Model refused a sample. Sampling paused."
                self.publish(stream,message,transport=transport,transport_note=transport_note,
                             offline=offline,powered=powered)
                self.stop.wait(max(.01,(.45 if message else .20)-(monotonic()-start)))
        except Exception as exc:
            print("Sensor worker halted.",repr(exc),flush=True)
            with self.lock:
                self.public=dict(message="Recorder stopped. Check the sensor lab terminal.",mode="pause",seq=stream.seq)
            raise
        finally:
            stream.close()

    def export(self):
        with sqlite3.connect(f"file:{self.root/'stream.sqlite3'}?mode=ro",uri=True) as source:
            out=StringIO()
            writer=None
            for payload, in source.execute("SELECT row FROM samples ORDER BY seq"):
                row=json.loads(payload)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            return out.getvalue().encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def local(self):
        return (self.headers.get("Host")==HOST and self.headers.get("Origin",URL)==URL
                and self.headers.get("Sec-Fetch-Site","none") in ("same-origin","none"))

    def send(self,body,kind="application/json",code=200):
        self.send_response(code)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        if kind=="text/csv":
            self.send_header("Content-Disposition",'attachment; filename="cadence-sensors.csv"')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_GET(self):
        uri=urlsplit(self.path)
        path=uri.path[1:] or "sensors.html"
        nav=(path=="sensors.html" and self.headers.get("Host")==HOST
             and self.headers.get("Sec-Fetch-Mode")=="navigate" and self.headers.get("Sec-Fetch-Dest")=="document")
        if not (self.local() or nav):
            return self.send(b'{}',code=403)
        app=self.server.app
        if path in ASSETS:
            return self.send((HERE/"theater"/path).read_bytes(),ASSETS[path])
        if path=="session":
            return self.send(pack(dict(key=app.key)))
        if path=="stream":
            revision=parse_qs(uri.query).get("v",[""])[0]
            return self.send(pack(app.snapshot(revision)))
        if path=="data.csv":
            return self.send(app.export(),"text/csv")
        self.send(b'{}',code=404)

    def do_POST(self):
        app=self.server.app
        if (not self.local() or self.path!="/mode" or self.headers.get("X-Stream-Key")!=app.key
                or self.headers.get_content_type()!="application/json"):
            return self.send(b'{}',code=403)
        try:
            n=int(self.headers["Content-Length"])
            if not 0<n<100:
                raise ValueError()
            app.control(json.loads(self.rfile.read(n))["mode"])
        except (ValueError,KeyError,TypeError):
            return self.send(b'{}',code=400)
        self.send(b'{"ok":true}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--tracking",action="store_true",help="Map front echoes and learn the next 10–12 cm range band")
    args=parser.parse_args()
    ROOT.mkdir(mode=0o700,exist_ok=True)
    with (ROOT/"stream.lock").open("a") as gate:
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadingHTTPServer(("127.0.0.1",8793),Handler) as server:
            server.app=app=Service(tracking=args.tracking)
            worker=Thread(target=app.sample,name="cadence-sensors")
            worker.start()
            server.timeout=.25
            signal.signal(signal.SIGTERM,lambda *args:app.stop.set())
            print("Cadence · sensor stream ·", URL, "· Ctrl-C to stop. No actuators.",flush=True)
            try:
                if args.open:
                    webbrowser.open(URL)
                while worker.is_alive() and not app.stop.is_set():
                    server.handle_request()
            except KeyboardInterrupt:
                pass
            finally:
                app.stop.set()
                worker.join()


if __name__=="__main__":
    main()
