"""Loopback-only teaching viewer. Deliberately has no actuator routes."""
import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import signal
from threading import Lock, Thread
from time import monotonic
from pathlib import Path
import webbrowser

import preflight
from sonar_map import Scanner
from cadence_xrp.connection import preference, profile
from pilot import DATA, Pilot, evaluate, valid
from xrp import BASE, XRP
from cadence import Brain
from learn_distance import classify,MODEL


class Bench:
    def __init__(self,folder=DATA,*,stand=False,mapping=False):
        self.mapping=mapping
        self.scanner=None
        # Both policies and both links share the same physical controller.
        self.gate=Path(folder)/"motion.lock"
        self.stand=stand
        self.pilot=Pilot(Path(folder)/"stand" if stand else folder)
        self.robot=None
        self.opening=None
        self._handoff=Lock()
        self._retired=False
        self._open_error=None
        self.distance=Brain.load(MODEL,backend='cpu') if MODEL.exists() else None
        self.id=0
        self.accepted=0
        self.history=deque(maxlen=16)
        self.last_poll=0
        self.retry_at=0
        self.last_error=''
        self.token=secrets.token_hex(24)

    def close(self):
        with self._handoff:
            self._retired=True
            self._open_error=None
            robot,self.robot=self.robot,None
            self.scanner=None
        self.history.clear()
        if robot is not None:
            robot.close()

    def _open_link(self,link):
        # This worker outlives the GET request. Hold its own shared reservation
        # throughout discovery, identity verification and any USB fallback.
        try:
            with self.gate.open("a+") as gate:
                fcntl.flock(gate,fcntl.LOCK_SH | fcntl.LOCK_NB)
                with self._handoff:
                    if self._retired:
                        return
                robot=link.__enter__()
                try:
                    scanner=Scanner(robot) if self.mapping else None
                except Exception:
                    robot.close()
                    raise
                with self._handoff:
                    if not self._retired:
                        self.robot=robot
                        self.scanner=scanner
                        self.last_poll=monotonic()
                        return
                # The viewer stopped polling during the bounded open.
                robot.close()
        except Exception as exc:
            with self._handoff:
                if not self._retired:
                    self._open_error=exc

    def _ready(self):
        if self.opening is not None:
            if self.opening.is_alive():
                return False
            self.opening=None
            if self._open_error is not None:
                raise self._open_error
        if self.robot is None:
            link=XRP()
            if self.mapping or (profile(self.gate.parent).exists() and preference()!="usb"):
                self._retired=False
                self.opening=Thread(target=self._open_link,args=(link,),name="XRP lab connection")
                self.opening.start()
                return False
            self.robot=link.__enter__()
            self.last_poll=monotonic()
        return True

    def state(self):
        self.last_poll=monotonic()
        result=dict(stand=self.stand,connected=False,message="",frame=self.id,age_ms=None,
                    transport=None,transport_note="",
                    left=None,right=None,cm=None,powered=False,button=False,qualified=False,
                    steps=None,budget=None,residual=None,tolerance=None,choice=None,settle_ms=None,
                    taught=self.pilot.counts(),token=self.token,samples=self.id,accepted=self.accepted)
        if monotonic()<self.retry_at:
            return dict(result,message=self.last_error)
        with self.gate.open("a+") as gate:
            try:
                fcntl.flock(gate,fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                self.close()
                return dict(result,message="XRP reserved by the supervised step program.")
            try:
                if not self._ready():
                    return dict(result,transport_note="Connecting to the enrolled XRP over Bluetooth…",
                                message="Waiting for the first sensor reading.")
                if self.history and monotonic()-self.history[-1][0]<.10:
                    timestamp,row=self.history[-1]
                else:
                    timestamp=monotonic()
                    sample=(self.scanner or self.robot).sample()
                    answer=evaluate(self.pilot.brain,sample)
                    self.id+=1
                    self.accepted+=int(answer["qualified"])
                    row=dict(**sample,**answer,frame=self.id,time=datetime.now(timezone.utc).isoformat(),
                             proximity=classify(self.distance,sample["cm"]))
                    self.history.append((timestamp,row))
                message=""
                if not valid(row):
                    message="No valid echo or line reading. Face a broad flat object 2–400 cm away."
                elif not row["qualified"]:
                    message="Cadence did not settle. Hold still and recheck the sensors."
                link=getattr(self.robot,"transport",None)
                note=getattr(self.robot,"transport_note","")
                result.update(row,connected=True,age_ms=round(1000*(monotonic()-timestamp)),
                              transport=link if link in ("ble","usb") else None,
                              transport_note=note if isinstance(note,str) else "",
                              samples=self.id,accepted=self.accepted,message=message)
            except Exception as exc:
                self.close()
                self.last_error=result["message"]=str(exc)[:230]
                self.retry_at=monotonic()+3
        return result

    def prep_state(self):
        state=self.state()
        rows=[row for _,row in self.history]
        state["prep"]=preflight.summary(self.pilot,rows,state)
        return state

    def check(self,frame,action):
        if type(frame) is not int or type(action) is not str or action not in preflight.ZONES:
            raise ValueError("Choose a live Stop or Forward sample.")
        with self.gate.open("a+") as gate:
            try:
                fcntl.flock(gate,fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Finish the supervised session before checking.")
            history=list(self.history)
            index=next((i for i,(_,row) in enumerate(history) if frame==row["frame"]),None)
            if index is None or not 0<=monotonic()-history[index][0]<=.75:
                raise ValueError("Reading expired. Wait for a fresh sample.")
            if not all(preflight.matches(self.pilot,r,action) for _,r in history[index:]):
                raise ValueError("The pose or switch state changed. Hold still with motor power off.")
            if preflight.verified(self.pilot)[action]:
                raise ValueError("This check is already saved for this model.")
            rows=[r for _,r in history[:index+1]][-preflight.NEEDED:]
            preflight.save(self.pilot,rows,action)
            self.history.clear()
            return f"Verified {action.title()} on {len(rows)} fresh readings. No motion."

    def teach(self,frame,action):
        if type(frame) is not int or type(action) is not str:
            raise ValueError("Choose a live reading and a lesson.")
        for timestamp,row in reversed(self.history):
            if frame!=row["frame"]:
                continue
            if monotonic()-timestamp>2:
                break
            if row["powered"]:
                raise ValueError("Switch motor power off before teaching.")
            with self.gate.open("a+") as gate:
                try:
                    fcntl.flock(gate,fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError("Finish the supervised session before teaching.")
                after,fit=self.pilot.teach(row,action)
            self.history.clear()
            return f"Saved {action.title()}. Cadence now proposes {(after['choice'] or 'no action').title()} for that sample. Training match {fit:.0%}."
        raise ValueError("Reading expired. Wait for a fresh sample and try again.")


class Server(HTTPServer):
    def service_actions(self):
        if monotonic()-self.bench.last_poll>2:
            self.bench.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,obj,code=200):
        is_html=isinstance(obj,bytes)
        body=obj if is_html else json.dumps(obj,allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type",("text/html" if is_html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(body)

    def handle_one_request(self):
        self.connection.settimeout(2)
        super().handle_one_request()

    def local(self):
        host=self.server.host
        return (self.headers.get("Host")==host and self.headers.get("Origin","http://"+host)=="http://"+host
                and self.headers.get("Sec-Fetch-Site","none") in ("same-origin","none"))

    def do_GET(self):
        # Permit navigation between the two local windows only for HTML.
        navigation=(self.path in ("/", "/prep")
                    and self.headers.get("Sec-Fetch-Site")=="same-site"
                    and self.headers.get("Sec-Fetch-Mode")=="navigate"
                    and self.headers.get("Sec-Fetch-Dest")=="document"
                    and self.headers.get("Host")==self.server.host)
        if not (self.local() or navigation):
            return self.send({},403)
        if self.path=="/":
            self.send((BASE/"dashboard.html").read_bytes())
        elif self.path=="/prep":
            self.send((BASE/"prep.html").read_bytes())
        elif self.path=="/prep/state":
            self.send(self.server.bench.prep_state())
        elif self.path=="/scan":
            bench=self.server.bench
            if not bench.mapping:
                bench.close()
                bench.mapping=True
            self.send(bench.state())
        elif self.path=="/state":
            self.send(self.server.bench.state())
        elif self.path=="/recordings":
            path=DATA/"recordings.json"
            self.send(json.loads(path.read_text()) if path.exists() else [])
        elif self.path=="/favicon.ico":
            self.send({},200)
        else:
            self.send({},404)

    def do_POST(self):
        bench=self.server.bench
        if (not self.local() or self.path not in ("/teach","/check") or
            self.headers.get("X-PAI-Token")!=bench.token or
            self.headers.get_content_type()!="application/json"):
            return self.send({"ok":False,"message":"Refresh this local page first."},403)
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=512:
                raise ValueError("Invalid request.")
            params=json.loads(self.rfile.read(size))
            if not isinstance(params,dict):
                raise ValueError("Invalid lesson.")
            handler=bench.check if self.path=="/check" else bench.teach
            message=handler(params.get("frame"),params.get("action"))
        except Exception as exc:
            return self.send({"ok":False,"message":str(exc)[:200]},400)
        self.send({"ok":True,"message":message})


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--open",action="store_true")
    args.add_argument("--port",type=int,default=8791)
    args.add_argument("--stand",action="store_true",help="Use the separate raised-wheel policy")
    args.add_argument("--mapping",action="store_true",help="Sample sonar and IMU heading together for the fixed-origin viewer")
    opt=args.parse_args()
    with Server(("127.0.0.1",opt.port),Handler) as server:
        server.host=f"127.0.0.1:{server.server_port}"
        server.bench=Bench(stand=opt.stand,mapping=opt.mapping)
        url="http://"+server.host+"/"
        print(f"Project PAI · {url} · observation and lessons only. Press Ctrl-C to exit.",flush=True)
        if opt.open:
            webbrowser.open(url)
        # Finish the current sensor transaction before closing the raw console.
        # Interrupting a BLE write can otherwise leave the board at a raw prompt.
        stopping = False
        def request_stop(*_):
            nonlocal stopping
            stopping = True
        server.timeout = .25
        signal.signal(signal.SIGINT,request_stop)
        signal.signal(signal.SIGTERM,request_stop)
        try:
            while not stopping:
                server.handle_request()
                server.service_actions()
        finally:
            server.bench.close()


if __name__=="__main__":
    main()
