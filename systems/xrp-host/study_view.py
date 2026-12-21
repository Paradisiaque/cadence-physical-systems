"""Read-only loopback viewer. No access to the controller, models or study files."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Thread
from time import monotonic


_THEATER = Path(__file__).resolve().parent / "theater"
_ASSETS = {"study.html": "text/html", "study.css": "text/css",
           "inter.woff2": "font/woff2", "mark.svg": "image/svg+xml"}
_ASSETS.update(dict.fromkeys(
    ("study-ui.mjs", "sensor-scene.mjs", "xrp-scene.mjs", "xrp-model.js",
     "xrp-software.js", "vendor/three.module.min.js", "vendor/RoundedBoxGeometry.js",
     "vendor/BufferGeometryUtils.js"), "text/javascript"))


def _fields(obj, *names):
    return {key: obj.get(key) for key in names}


def _turn(move):
    result = _fields(move.get("learning") or {}, "prediction", "actual", "accepted",
                     "changed_weights")
    result.update(choice=move["decision"]["choice"], counts=list(move.get("counts") or []),
                  yaw_delta=move.get("yaw_delta"), elapsed_ms=move.get("elapsed_ms"))
    return result


class _ReadOnly(BaseHTTPRequestHandler):
    timeout = 3

    def log_message(self, *args):
        pass

    def do_GET(self):
        host = self.server.viewer.host
        if (self.headers.get_all("Host") != [host]
                or self.headers.get("Origin", "http://" + host) != "http://" + host
                or self.headers.get("Sec-Fetch-Site", "none") not in ("none", "same-origin")):
            return self.send_error(403)
        name = "study.html" if self.path == "/" else self.path.removeprefix("/")
        try:
            if name in _ASSETS:
                data = (_THEATER / name).read_bytes()
                kind = _ASSETS[name]
            elif name == "state" or name.startswith("state?v="):
                data = self.server.viewer._state(name.removeprefix("state?v="))
                kind = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except (OSError, TypeError, ValueError):
            self.send_error(503)


class StudyView:
    """Publish snapshots from the study loop. GET /state?v=N omits unchanged graph N."""

    def __init__(self, port=8794):
        self._lock = Lock()
        self._snapshot = None
        self._origin = None
        self._server = ThreadingHTTPServer(("127.0.0.1", port), _ReadOnly)
        self._server.viewer = self
        self.host = "127.0.0.1:%d" % self._server.server_port
        self.url = "http://" + self.host + "/"
        self._thread = Thread(target=self._server.serve_forever, args=(.1,), daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._server.server_close()
            raise

    def update(self, stream, packet, entry, row, elapsed):
        """Single writer. Stream replaces graph, delta and trace with each revision.
        SurveyMap.packet() supplies independent lists. Never encode or wait on HTTP here.
        """
        try:
            if self._origin is None and stream.history:
                self._origin = stream.history[0]["cm"]
            latest = stream.latest
            frame = _fields(latest, "frame", "version", "sweeps", "states", "steps") if latest else None
            summary = _fields(stream.history[-1], "seq", "cm", "forecast", "correct",
                              "changed", "updates", "settle_ms") if frame else None
            holds = entry.get("holds")
            data = dict(elapsed=elapsed, duration=entry.get("window_s",300), origin=self._origin, frame=frame, summary=summary,
                        row=_fields(row, "cm", "yaw", "left", "right"),
                        map=_fields(packet, "x", "y", "bearing", "path", "points"),
                        hold=_fields(holds[-1], "reason", "elapsed_ms") if holds else None,
                        turns=[_turn(m) for m in entry["moves"]])
            snapshot = monotonic(), data, stream.graph, stream.delta
            with self._lock:
                self._snapshot = snapshot
            return True
        except Exception:
            # Optional telemetry must never interrupt an active study.
            return False

    def _state(self, version):
        with self._lock:
            snapshot = self._snapshot
        if snapshot is None:
            return b'{}'
        when, data, graph, delta = snapshot
        result = dict(data, age=monotonic() - when)
        if data["frame"] and graph["version"] != version:
            result.update(graph=graph, delta=delta)
        return json.dumps(result, allow_nan=False, separators=(",", ":")).encode()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
