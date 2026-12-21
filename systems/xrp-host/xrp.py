"""Compatibility imports for the original lab and sensor-only scripts."""
from pathlib import Path

from cadence_xrp.usb import SENSORS, port_name, reading
from cadence_xrp.connection import XRP as _Link

BASE = Path(__file__).resolve().parent
class XRP(_Link):
    def __init__(self, *, mode=None):
        super().__init__(BASE/"data", mode=mode)


__all__ = ["BASE", "SENSORS", "XRP", "port_name", "reading"]
