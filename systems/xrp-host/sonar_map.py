"""Fixed-origin sonar scan. No wheel, servo, odometry or motion APIs."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import secrets
from time import monotonic

from cadence_xrp.usb import reading

# XRPLib integrates the gyroscope on the board. Sample yaw alongside each
# acoustic measurement so Bluetooth scheduling does not set the bearing.
_SETUP = """
from XRPLib.imu import IMU
if board.is_button_pressed():
    raise RuntimeError('Leave USER released for mapping')
_map_imu = IMU.get_default_imu()
if not _map_imu.is_connected():
    raise RuntimeError('No IMU for mapping')
def scan():
    row = sample()
    yaw = _map_imu.get_yaw()
    x, y, z = _map_imu.get_acc_rates()
    return [row, yaw, x, y, z]
"""


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class Scanner:
    def __init__(self, robot):
        if robot.library != '2.0.0':
            raise RuntimeError('Mapping requires XRPLib 2.0.0.')
        self.robot = robot
        self.scan_id = secrets.token_hex(8)
        robot.execute(f"exec({_SETUP!r},_pai_xrp)", timeout=5)

    def sample(self):
        raw, yaw, x, y, z = json.loads(self.robot.execute(
            "print(_pai_xrp['json'].dumps(_pai_xrp['scan']()))"))
        if not all(_finite(v) for v in (yaw, x, y, z)):
            raise ValueError("Invalid orientation data.")
        return dict(reading(raw), imu_yaw=yaw, level=abs(x)<155 and abs(y)<155 and 850<z<1150,
                    scan_id=self.scan_id)


class Scan:
    """Latest observed endpoint per 3° sector, relative to a single pivot."""
    BINS = 120

    def __init__(self):
        self.points = {}
        self.session = self.last = None
        self.yaw = self.cm = None
        self.live = False
        self.status = "Waiting for heading data."

    def packet(self):
        return dict(status=self.status, live=self.live, yaw=self.yaw, cm=self.cm,
                    points=[self.points[k] for k in sorted(self.points)], bins=self.BINS)

    def gap(self, message="Scan paused. Previous echoes only."):
        self.live = False
        self.yaw = self.cm = self.last = None
        self.status = message

    def update(self, row):
        session = (row.get("scan_id"), row.get("transport"), row.get("powered"))
        yaw = row.get("imu_yaw")
        if (not session[0] or session[1] not in ("ble","usb") or type(session[2]) is not bool
                or row.get("stand",False) is not False or not _finite(yaw) or row.get('level') is not True
                or row.get("button") is not False or row.get("connected") is not True):
            self.gap("Keep level with USER released." if session[0] else "Waiting for the mapping sensor link.")
            return
        try:
            stamp = datetime.fromisoformat(row.get("time"))
            age = (datetime.now(timezone.utc)-stamp).total_seconds()
        except (ValueError, TypeError, OverflowError):
            self.gap("Invalid reading time.")
            return
        if not -.1 <= age < .5 or not _finite(row.get("age_ms")) or not 0 <= row["age_ms"] < 500:
            self.gap("Stale reading. Previous echoes only.")
            return
        if session != self.session or self.last is None or (stamp-self.last[0]).total_seconds()>1:
            self.points.clear()
            self.session = session
            self.yaw = 0.
        else:
            dt = (stamp-self.last[0]).total_seconds()
            if dt == 0:
                return
            if dt < 0:
                self.gap()
                return
            delta = self.last[1] - yaw  # display positive clockwise
            if abs(delta) > max(25, dt*150):
                self.gap("Turn more slowly. Starting a new scan.")
                return
            # Suppress slow, stationary gyro drift. Very slow turns can be lost.
            if abs(delta) > .35*dt:
                self.yaw = (self.yaw+delta) % 360
            if abs(delta) > max(8, dt*60):
                # The IMU integrates on the board between polls. The yaw is
                # usable for the next ping, but skip this fast-turn echo.
                self.last = stamp, yaw
                self.cm = None
                self.status = "Turn slowly for more echoes."
                return
        self.last = stamp, yaw
        self.live = True
        cm = row.get("cm")
        idx = round(self.yaw*self.BINS/360) % self.BINS
        if not _finite(cm) or not 2 <= cm <= 400:
            self.cm = None
            self.points.pop(idx, None)
            self.status = "No echo at this bearing."
            return
        self.cm = cm
        self.points[idx] = [round(self.yaw,2)%360, round(cm,2)]
        self.status = "One direction measured. See How to scan." if len(self.points)==1 else "Relative bearings from a fixed position."


class ScanArchive:
    """Keep the widest single sweep on disk, without joining different origins."""
    def __init__(self, root):
        self.path = Path(root)/"widest-scan.json"
        self.best = 0
        self.saved = None
        self.written = 0
        if self.path.exists():
            self.best = len(json.loads(self.path.read_text())["points"])

    def record(self, packet, transport):
        n = len(packet["points"])
        if not packet["live"] or packet["cm"] is None or not n or n < self.best:
            return
        if n == self.best and (packet["points"] == self.saved or monotonic()-self.written < 3):
            return
        info = dict(bins=packet["bins"], points=packet["points"], transport=transport,
                    exported_at=datetime.now(timezone.utc).isoformat(),
                    point_columns=["bearing_degrees","distance_cm"],
                    convention="Fixed pivot. Zero at starting heading, positive clockwise. Blank is unknown.")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        tmp.chmod(0o600)
        tmp.replace(self.path)
        self.best, self.saved, self.written = n, packet["points"], monotonic()
