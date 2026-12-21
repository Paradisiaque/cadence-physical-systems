"""Temporary MicroPython REPL session. No reset, boot edits or board file writes."""
import json
import math
import time

import serial
from serial.tools.list_ports import comports

SENSORS = """
import os, json, time
from XRPLib.board import Board
from XRPLib.reflectance import Reflectance
from XRPLib.rangefinder import Rangefinder
from XRPLib.version import __version__
board = Board.get_default_board()
line = Reflectance.get_default_reflectance()
sonar = Rangefinder.get_default_rangefinder()
last_ping = None

def sample():
    global last_ping
    if last_ping is not None:
        gap = time.ticks_diff(time.ticks_ms(), last_ping)
        if gap < 70:
            time.sleep_ms(70 if gap < 0 else 70-gap)
    last_ping = time.ticks_ms()
    try:
        cm = sonar.distance()
    except OSError:
        cm = None
    return [line.get_left(),line.get_right(),cm,board.are_motors_powered(),board.is_button_pressed()]
"""

def port_name():
    ports = [p.device for p in comports() if (p.vid, p.pid) == (0x1B4F, 0x0046)]
    if len(ports) != 1:
        raise ConnectionError(f"Found {len(ports)} XRP USB devices. Connect one Version 1 XRP by data cable.")
    return ports[0]


def reading(values):
    if not isinstance(values, list) or len(values) != 5:
        raise ValueError("Incomplete sensor packet.")
    left, right, cm, power, button = values
    def within(x, lo, hi):
        return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi
    if type(power) is not bool or type(button) is not bool:
        raise ValueError("Invalid switch or button state.")
    return {"left":left if within(left,0,1) else None, "right":right if within(right,0,1) else None,
            "cm":cm if within(cm,2,400) else None, "powered":power, "button":button}


class XRP:
    transport = "usb"
    transport_note = "USB selected."

    def __init__(self):
        self.port = None
        self.raw = False
        self._owns_namespace = False

    def _open(self):
        self.name = port_name()
        self.port = serial.Serial(self.name,115200,timeout=.05,write_timeout=.6,exclusive=True)

    def __enter__(self):
        try:
            self._open()
            # Do not interrupt running programs or cause a MicroPython soft reboot.
            time.sleep(.1)
            self.port.write(b"\r")
            if self.until(b">>> ",1.0).strip() != b">>>":
                raise ConnectionError("XRP is busy. Stop any running program and close XRPCode.")
            self.port.write(b"\x01")
            self.until(b"raw REPL; CTRL-B to exit\r\n>",.8)
            self.raw = True
            self.machine = self.execute("print(__import__('os').uname().machine)")
            if "SparkFun XRP Controller with RP2350" not in self.machine:
                raise ConnectionError("Expected a Version 1 XRP controller.")
            self._verify()
            self._owns_namespace = True
            self.execute("_pai_xrp={}\nexec("+repr(SENSORS)+",_pai_xrp)")
            self.library = self.execute("print(_pai_xrp['__version__'])")
            return self
        except BaseException:
            self.close()
            raise

    def _verify(self):
        pass

    def chip_id(self):
        chip = self.execute("print(__import__('binascii').hexlify(__import__('machine').unique_id()).decode())")
        if len(chip) != 16 or any(c not in "0123456789abcdef" for c in chip):
            raise ConnectionError("Invalid XRP identifier.")
        return chip

    def until(self, marker, seconds):
        deadline = time.monotonic()+seconds
        result = bytearray()
        while time.monotonic() < deadline and len(result) < 8192:
            result.extend(self.port.read(1))
            if result.endswith(marker):
                return bytes(result)
        raise ConnectionError(f"XRP did not reply over {self.transport.upper()}. Close other controllers and check the link.")

    def execute(self, code, timeout=1.5):
        if not self.raw or any(ord(c)<9 for c in code):
            raise ValueError("Bad REPL request.")
        data = code.encode("utf-8")
        self._write_command(data)
        return self._result(timeout)

    def _write_command(self, data):
        for offset in range(0,len(data),128):
            self.port.write(data[offset:offset+128])
            if offset+128<len(data):
                time.sleep(.006)
        self.port.write(b"\x04")

    def _result(self, timeout):
        if self.until(b"OK",.9) != b"OK":
            raise ConnectionError("Unexpected MicroPython acknowledgement.")
        out = self.until(b"\x04",timeout)[:-1]
        err = self.until(b"\x04",.6)[:-1]
        if self.until(b">",.6) != b">":
            raise ConnectionError("XRP prompt out of sync.")
        if err:
            raise RuntimeError(err.decode(errors="replace").strip().splitlines()[-1])
        return out.decode().strip()

    def sample(self):
        return reading(json.loads(self.execute("print(_pai_xrp['json'].dumps(_pai_xrp['sample']()))")))

    def close(self):
        if self.port:
            try:
                if self.raw:
                    if self._owns_namespace:
                        self.execute("globals().pop('_pai_xrp',None)")
                    self.port.write(b"\x02")
                    self.until(b">>> ",.6)
            except Exception:
                pass
            finally:
                self.port.close()
                self.port = None
                self.raw = False
                self._owns_namespace = False

    def __exit__(self,*_):
        self.close()
