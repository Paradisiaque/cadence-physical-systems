"""Loopback-only teaching viewer. Deliberately has no actuator routes."""

import argparse
import json
import secrets
import webbrowser
from collections import deque
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic

from cadence import Brain

from .learn_distance import MODEL, classify
from .pilot import DATA, Pilot, evaluate, valid
from .xrp import BASE, XRP


class Bench:
    def __init__(self, folder=DATA):
        self.pilot = Pilot(folder)
        self.robot = None
        self.distance = Brain.load(MODEL, backend="cpu") if MODEL.exists() else None
        self.id = 0
        self.accepted = 0
        self.history = deque(maxlen=16)
        self.last_poll = 0
        self.retry_at = 0
        self.last_error = ""
        self.token = secrets.token_hex(24)

    def close(self):
        if self.robot:
            self.robot.close()
            self.robot = None
            self.history.clear()

    def state(self):
        self.last_poll = monotonic()
        result = {
            "connected": False,
            "message": "",
            "frame": self.id,
            "age_ms": None,
            "left": None,
            "right": None,
            "cm": None,
            "powered": False,
            "button": False,
            "qualified": False,
            "steps": None,
            "budget": None,
            "residual": None,
            "tolerance": None,
            "choice": None,
            "settle_ms": None,
            "taught": self.pilot.counts(),
            "token": self.token,
            "samples": self.id,
            "accepted": self.accepted,
        }
        if monotonic() < self.retry_at:
            return dict(result, message=self.last_error)
        try:
            if self.robot is None:
                self.robot = XRP().__enter__()
            if self.history and monotonic() - self.history[-1][0] < 0.10:
                timestamp, row = self.history[-1]
            else:
                timestamp = monotonic()
                sample = self.robot.sample()
                answer = evaluate(self.pilot.brain, sample)
                self.id += 1
                self.accepted += int(answer["qualified"])
                row = dict(
                    **sample,
                    **answer,
                    frame=self.id,
                    time=datetime.now(UTC).isoformat(),
                    proximity=classify(self.distance, sample["cm"]),
                )
                self.history.append((timestamp, row))
            message = ""
            if not valid(row):
                message = "No valid echo or line reading. Face a broad flat object 2–400 cm away."
            elif not row["qualified"]:
                message = "Cadence did not settle. Hold still and recheck the sensors."
            result.update(
                row,
                connected=True,
                age_ms=round(1000 * (monotonic() - timestamp)),
                samples=self.id,
                accepted=self.accepted,
                message=message,
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ) as exc:
            self.close()
            self.last_error = result["message"] = str(exc)[:230]
            self.retry_at = monotonic() + 3
        return result

    def teach(self, frame, action):
        if type(frame) is not int or type(action) is not str:
            raise ValueError("Choose a live reading and a lesson.")
        for timestamp, row in reversed(self.history):
            if frame != row["frame"]:
                continue
            if monotonic() - timestamp > 2:
                break
            if row["powered"]:
                raise ValueError("Switch motor power off before teaching.")
            after, fit = self.pilot.teach(row, action)
            self.history.clear()
            return f"Saved {action.title()}. Cadence now proposes {(after['choice'] or 'no action').title()} for that sample. Training match {fit:.0%}."
        raise ValueError("Reading expired. Wait for a fresh sample and try again.")


class Server(HTTPServer):
    def service_actions(self):
        if monotonic() - self.bench.last_poll > 2:
            self.bench.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, obj, code=200):
        is_html = isinstance(obj, bytes)
        body = obj if is_html else json.dumps(obj, allow_nan=False).encode()
        self.send_response(code)
        self.send_header(
            "Content-Type",
            ("text/html" if is_html else "application/json") + "; charset=utf-8",
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def handle_one_request(self):
        self.connection.settimeout(2)
        super().handle_one_request()

    def local(self):
        host = self.server.host
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
            and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
        )

    def do_GET(self):
        if not self.local():
            return self.send({}, 403)
        if self.path == "/":
            self.send((BASE / "dashboard.html").read_bytes())
        elif self.path == "/state":
            self.send(self.server.bench.state())
        elif self.path == "/recordings":
            path = DATA / "recordings.json"
            self.send(json.loads(path.read_text()) if path.exists() else [])
        elif self.path == "/favicon.ico":
            self.send({}, 200)
        else:
            self.send({}, 404)

    def do_POST(self):
        bench = self.server.bench
        if (
            not self.local()
            or self.path != "/teach"
            or self.headers.get("X-PAI-Token") != bench.token
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send(
                {"ok": False, "message": "Refresh this local page first."}, 403
            )
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                raise ValueError("Invalid request.")
            params = json.loads(self.rfile.read(size))
            if not isinstance(params, dict):
                raise TypeError("Invalid lesson.")
            message = bench.teach(params.get("frame"), params.get("action"))
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ) as exc:
            return self.send({"ok": False, "message": str(exc)[:200]}, 400)
        self.send({"ok": True, "message": message})


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--open", action="store_true")
    args.add_argument("--port", type=int, default=8791)
    opt = args.parse_args()
    with Server(("127.0.0.1", opt.port), Handler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        server.bench = Bench()
        url = "http://" + server.host + "/"
        print(
            f"Project PAI · {url} · observation and lessons only. Press Ctrl-C to exit.",
            flush=True,
        )
        if opt.open:
            webbrowser.open(url)
        try:
            server.serve_forever(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.bench.close()


if __name__ == "__main__":
    main()
