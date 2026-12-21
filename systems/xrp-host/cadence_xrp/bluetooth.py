"""Bleak transport for the XRP's stock ble.blerepl Nordic UART service.

One asyncio loop owns the peripheral. The lab's synchronous REPL transaction
reader consumes a bounded queue of notifications, independent of packet splits.
"""
import asyncio
import hashlib
import queue
import threading

from .usb import XRP as USB

RX = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class IdentityError(RuntimeError):
    """A different board must never be selected as a fallback."""


def fingerprint(chip):
    return hashlib.sha256(chip.encode("ascii")).hexdigest()


async def discover(name, timeout=15):
    from bleak import BleakScanner
    # The installed XRP advertises the local name without the service UUID.
    found = await BleakScanner.find_device_by_filter(
        lambda device, ad: name in (ad.local_name, device.name), timeout=timeout)
    if not found:
        raise ConnectionError("The USB-identified XRP was not advertising over Bluetooth.")
    return found.address


class _Port:
    def __init__(self, address):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name="XRP Bluetooth")
        self.received = queue.Queue(maxsize=64)
        self.buffer = bytearray()
        self.closed = threading.Event()
        self.client = None
        self.thread.start()
        try:
            self._call(self._connect(address), 16)
        except Exception as exc:
            self.close()
            raise ConnectionError("Could not open the enrolled Bluetooth XRP.") from exc
        except BaseException:
            self.close()
            raise

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()
        active = asyncio.all_tasks(self.loop)
        for task in active:
            task.cancel()
        self.loop.run_until_complete(asyncio.gather(*active, return_exceptions=True))
        self.loop.close()

    async def _connect(self, address):
        from bleak import BleakClient
        self.client = BleakClient(address, timeout=8, disconnected_callback=lambda _: self.closed.set())
        await self.client.connect()
        rx = self.client.services.get_characteristic(RX)
        tx = self.client.services.get_characteristic(TX)
        if not rx or not tx or "write" not in rx.properties or "notify" not in tx.properties:
            raise ConnectionError("Missing XRP Bluetooth UART.")
        # This firmware sends fixed 200-byte output chunks, RX buffer is 250 bytes.
        self.chunk = min(200, self.client.mtu_size - 3)
        if self.chunk < 200:
            raise ConnectionError("Bluetooth packet size too small for XRP firmware.")
        await self.client.start_notify(tx, self._receive)

    def _receive(self, _, data):
        try:
            self.received.put_nowait(bytes(data))
        except queue.Full:
            self.closed.set()

    def _call(self, coroutine, timeout):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout)
        except BaseException:
            self.closed.set()
            future.cancel()
            raise

    def _check(self):
        if self.closed.is_set():
            raise ConnectionError("XRP Bluetooth session ended. No command will be repeated.")

    def write(self, data):
        self._check()
        self._call(self.client.write_gatt_char(RX, data, response=True), 1.5)
        self._check()

    def read(self, count):
        self._check()
        if not self.buffer:
            try:
                self.buffer.extend(self.received.get(timeout=.04))
            except queue.Empty:
                return b""
        part = self.buffer[:count]
        del self.buffer[:count]
        return bytes(part)

    def close(self):
        self.closed.set()
        try:
            if self.client:
                self._call(self.client.disconnect(), 3)
        except Exception:
            pass
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=3)


class BluetoothXRP(USB):
    transport = "ble"
    transport_note = "Bluetooth Low Energy"

    def __init__(self, config):
        super().__init__()
        self.config = config

    def _open(self):
        self.name = self.config["name"]
        self.port = _Port(self.config["address"])

    def _verify(self):
        if fingerprint(self.chip_id()) != self.config["identity"]:
            raise IdentityError("Bluetooth controller identity mismatch.")

    def _write_command(self, data):
        # Acknowledge every write. Send the execution delimiter only with the
        # final fragment, never retry or send remaining bytes after a failure.
        message = data + b"\x04"
        for offset in range(0, len(message), self.port.chunk):
            self.port.write(message[offset:offset+self.port.chunk])

    def execute(self, code, timeout=1.5):
        try:
            return super().execute(code, timeout)
        except ConnectionError:
            self.port.closed.set()
            raise
