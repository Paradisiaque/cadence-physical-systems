"""Select a verified XRP once per session. Never replay a transaction on another link."""
import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .bluetooth import BluetoothXRP, IdentityError, discover, fingerprint
from .usb import XRP as USB

_MODES = ("auto", "ble", "usb")
_data = ContextVar("xrp_data", default=Path("data"))
_mode = ContextVar("xrp_link", default=None)

# XRP's stock ble.blerepl mirrors USB output into a queue even in the absence
# of a subscriber. Clear only that duplicate, idle, volatile TX queue. Never
# touch input, an active subscriber, firmware, user files or the boot program.
_HANDOFF = """
def idle_handoff():
    import os
    stream = os.dupterm(None, 0)
    if stream is None:
        return
    os.dupterm(stream, 0)
    if type(stream).__name__ != 'BLEUARTStream':
        return
    if stream._uart._connections:
        raise RuntimeError('Close the other Bluetooth controller first')
    stream._tx_buf = bytearray()
    stream._tx_buf_index = 0
idle_handoff()
"""


@contextmanager
def settings(*, data=None, mode=None):
    root = _data.set(Path(data) if data is not None else _data.get())
    link = _mode.set(mode or _mode.get())
    try:
        yield
    finally:
        _mode.reset(link)
        _data.reset(root)


def preference():
    value = _mode.get() or os.environ.get("CADENCE_XRP_TRANSPORT", "auto")
    if value not in _MODES:
        raise ValueError("Choose auto, ble or usb for the XRP connection.")
    return value


def profile(data=None):
    return (Path(data) if data is not None else _data.get())/"connection"/"xrp.json"


def enrolled(data=None):
    path = profile(data)
    if not path.is_file():
        return None
    cfg = json.loads(path.read_text())
    if (not isinstance(cfg, dict) or not all(isinstance(cfg.get(k), str) for k in ("name","address","identity"))
            or not re.fullmatch(r"XRP-[0-9a-f]{5}", cfg["name"])
            or not re.fullmatch(r"[0-9a-fA-F:\-]{17,36}", cfg["address"])
            or not re.fullmatch(r"[0-9a-f]{64}", cfg["identity"])):
        raise IdentityError("Invalid local binding. Rebind the intended XRP over USB.")
    return cfg


def _handoff(robot):
    robot.execute(f"exec({_HANDOFF!r},_pai_xrp)")


def bind(data):
    """Explicit initial setup only. Verify the same chip over both transports."""
    from .hardware import reserve
    with reserve(data):
        with USB() as usb:
            row = usb.sample()
            if row["powered"] or row["button"]:
                raise RuntimeError("Bind with motor power off and USER released.")
            chip = usb.chip_id()
            _handoff(usb)
        name = "XRP-" + chip[11:]
        cfg = dict(name=name, address=asyncio.run(discover(name)), identity=fingerprint(chip))
        with BluetoothXRP(cfg) as radio:
            result = radio.sample()
            if result["powered"] or result["button"]:
                raise RuntimeError("Switch or USER changed during Bluetooth setup.")
        dest = profile(data)
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as f:
            json.dump(cfg, f)
        Path(f.name).replace(dest)
        return result


class _Backup(USB):
    def __init__(self, cfg, note):
        super().__init__()
        self.cfg = cfg
        self.transport_note = note
        self.verified = False

    def _verify(self):
        if self.cfg:
            if fingerprint(self.chip_id()) != self.cfg["identity"]:
                raise IdentityError("The USB cable is attached to a different XRP.")
            self.verified = True

    def close(self):
        if self.raw and self.verified:
            try:
                _handoff(self)
            except Exception:
                pass
        super().close()


class XRP:
    """Auto prefers BLE after binding. Only opening failures permit USB fallback."""

    def __init__(self, data=None, *, mode=None):
        self.data = data
        self.mode = mode or preference()
        if self.mode not in _MODES:
            raise ValueError("Invalid transport.")
        self.robot = None

    def __enter__(self):
        cfg = enrolled(self.data)
        note = "USB selected." if self.mode == "usb" else "USB backup · Bluetooth not configured."
        if self.mode == "ble" and not cfg:
            raise ConnectionError("Run bind with the intended XRP connected via USB first.")
        if self.mode != "usb" and cfg:
            try:
                self.robot = BluetoothXRP(cfg).__enter__()
                return self.robot
            except (OSError, ImportError) as exc:
                if self.mode == "ble":
                    raise
                note = f"USB backup · Bluetooth unavailable ({type(exc).__name__})."
        try:
            self.robot = _Backup(cfg, note).__enter__()
        except OSError as exc:
            if self.mode == "auto" and cfg:
                raise ConnectionError(f"Bluetooth unavailable. USB backup failed. {exc}") from exc
            raise
        return self.robot

    def __exit__(self, *_):
        if self.robot is not None:
            self.robot.close()


def controller_identity(robot):
    if getattr(robot, "transport", None) == "ble":
        return ("ble", robot.config["identity"], robot.config["address"], robot.machine, robot.library)
    from .attended import controller_identity as usb_identity
    return ("usb", *usb_identity(robot))


def same_link(identity):
    """Pin the original link through the planned power transition."""
    mode = identity[0] if isinstance(identity, tuple) and identity and identity[0] in ("ble", "usb") else None
    return settings(mode=mode)
