# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""HID control channel (interface 2, /dev/hidrawN).

Wire format, confirmed on hardware:
  request : 02 OP args.. 0D 0A, zero-padded to 1025 bytes (report ID 2, output)
  reply   : 07 21 STATUS data.. 0D 0A                    (report ID 7, input)
STATUS 0x01 = OK. Some system replies (F2 version, F4 serial, F8 heartbeat, 1E period) carry data
straight after 0x21 with no status byte.
"""
import glob
import os
import select
import time
import threading

VID, PID = 0x3267, 0x5752
LATE_REPLY_S = 0.02
REPORT_LEN = 1025
OUT_ID, IN_ID, MAGIC = 0x02, 0x07, 0x21

# Never sent by this driver: reboot, FPGA reset, firmware update, user-area write.
FORBIDDEN = {0xEE, 0xEF, 0xF3, 0xF6}


class HxError(RuntimeError):
    pass


class EmitterLocked(HxError):
    """Raised when a command would turn on a laser, the projector or an LED while emitters are locked."""


def find_hidraw():
    for p in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
        try:
            if f"{VID:08X}:{PID:08X}" in open(p + "/device/uevent").read().upper():
                return "/dev/" + os.path.basename(p)
        except OSError:
            pass
    return None


class HxControl:
    """Typed access to the einscan3 HID opcodes. Emitters stay locked until unlock_emitters() is called."""

    def __init__(self, path=None, timeout=1.0):
        self.path = path or find_hidraw()
        if not self.path:
            raise HxError("EinScan HX (3267:5752) not found; is it plugged in?")
        self.fd = os.open(self.path, os.O_RDWR)
        self.timeout = timeout
        self.emitters_unlocked = False
        self._lock = threading.Lock()
        self.on_unsolicited = None  # callback(bytes) for button/event reports read while waiting

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def unlock_emitters(self, yes=False):
        if not yes:
            raise EmitterLocked("unlock_emitters(yes=True) is required")
        self.emitters_unlocked = True

    # ---- raw transport -------------------------------------------------
    def transact(self, op, args=()):
        if op in FORBIDDEN:
            raise HxError(f"opcode {op:02X} is forbidden in this driver")
        frame = bytes([OUT_ID, op, *args, 0x0D, 0x0A])
        if len(frame) > REPORT_LEN:
            raise HxError("frame too long")
        with self._lock:
            self._drain()
            os.write(self.fd, frame.ljust(REPORT_LEN, b"\0"))
            r, _, _ = select.select([self.fd], [], [], self.timeout)
            if not r:
                raise HxError(f"no reply to opcode {op:02X}")
            rep = os.read(self.fd, REPORT_LEN)
            # The HX sometimes answers late; the late answer is then read as the reply to the NEXT request and every
            # reply after it is one behind (seen on hardware: F8 returned the firmware string, 26 the heartbeat).
            # A second report arriving right behind the first means we were behind: keep the newest one.
            while select.select([self.fd], [], [], LATE_REPLY_S)[0]:
                stale, rep = rep, os.read(self.fd, REPORT_LEN)
                if self.on_unsolicited:
                    self.on_unsolicited(stale)
        if len(rep) < 3 or rep[0] != IN_ID or rep[1] != MAGIC:
            raise HxError(f"unexpected reply to {op:02X}: {rep[:16].hex(' ')}")
        return rep

    def _drain(self):
        while select.select([self.fd], [], [], 0)[0]:
            rep = os.read(self.fd, REPORT_LEN)
            if self.on_unsolicited:
                self.on_unsolicited(rep)

    def command(self, op, args=()):
        """Status-style command: returns payload after the status byte; raises if status != 1."""
        rep = self.transact(op, args)
        if rep[2] != 0x01:                      # possibly a desynced reply: let late reports land, flush, retry once
            time.sleep(0.3)
            with self._lock:
                self._drain()
            rep = self.transact(op, args)
        if rep[2] != 0x01:
            raise HxError(f"opcode {op:02X} failed, status {rep[2]:02X}")
        return _strip(rep[3:])

    def _set(self, op, *args, emits=False):
        if emits and not self.emitters_unlocked:
            raise EmitterLocked(f"opcode {op:02X} {args} would enable an emitter")
        self.command(op, args)

    def _get(self, op, args=()):
        data = self.command(op, args)
        return data[0] if data else None

    # ---- identity / health ---------------------------------------------
    def firmware_version(self):
        return _strip(self.transact(0xF2)[2:]).decode("ascii", "replace")

    def serial(self):
        return _strip(self.transact(0xF4)[2:])[:7].hex().upper()

    def heartbeat(self):
        return _strip(self.transact(0xF8)[2:])

    def read_user_block(self, block):
        """512-byte block of the 12 KiB on-device user area (blocks 0..23). Read-only."""
        if not 0 <= block < 24:
            raise ValueError("block must be 0..23")
        rep = self.transact(0xF5, (block,))
        if rep[2] != 0x01:
            raise HxError(f"ReadData block {block} failed, status {rep[2]:02X}")
        return bytes(rep[3:3 + 512])

    def read_user_area(self, offset=0, size=0x3000):
        first, last = offset // 512, (offset + size - 1) // 512
        data = b"".join(self.read_user_block(b) for b in range(first, last + 1))
        start = offset - first * 512
        return data[start:start + size]

    # ---- modes -----------------------------------------------------------
    def trigger_mode(self, v=None):
        """1 mono-only, 2 sync 1:1, 3 mono 3:1 colour, 4 colour-only, 5 free (power-on, no frames), 6 async."""
        if v is None:
            return self._get(0x26)
        assert 1 <= v <= 6
        self._set(0x25, v)

    def scan_trigger_period_us(self, v=None):
        if v is None:
            return int.from_bytes(_strip(self.transact(0x1E)[2:])[:4], "big")
        self._set(0x1D, *v.to_bytes(4, "big"))

    def laser_work_mode(self, v=None):
        """1 off, 2 three in turn, 3 left multi-line, 4 L+R multi-line, 5 single line."""
        if v is None:
            return self._get(0x28)
        self._set(0x27, v, emits=v != 1)

    def projector_control(self, v=None):
        """1 off, 2/3 project (3 = pattern sequence in the LED scan)."""
        if v is None:
            return self._get(0x1C)
        self._set(0x1B, v, emits=v != 1)

    def mono_strobe_mode(self, v=None):
        """1 off, 2 sync with mono, 3 sync with colour, 4 sync with both, 5 always on."""
        if v is None:
            return self._get(0x20)
        self._set(0x1F, v, emits=v != 1)

    def color_strobe_mode(self, v=None):
        if v is None:
            return self._get(0x22)
        self._set(0x21, v, emits=v != 1)

    def led_strobe_light_time_us(self, route, us):
        """route 0 = mono-camera LEDs, 1 = colour LEDs."""
        self._set(0x50, 0, route + 1, *int(us).to_bytes(2, "big"))

    def strobe_luminance(self, color, mono, mono_of_color):
        self._set(0x29, color, mono, mono_of_color)

    def device_light_time_us(self, device, us):
        """device 1 = laser, 2 = projector."""
        self._set({1: 0x52, 2: 0x54, 3: 0x56}[device], *int(us).to_bytes(2, "big"))

    def device_luminance(self, device, v):
        self._set({1: 0x31, 2: 0x33, 3: 0x35}[device], max(1, min(100, v)))

    def laser_luminance_level(self, v):
        """LaserLuminanceLevel 0-3 (opcode 39). The Windows app never sends it; effect not yet measured. Its getter (40)
        replies error 04 on this firmware."""
        self._set(0x39, max(0, min(3, int(v))), emits=True)

    def projector_brightness(self, v):
        self._set(0x2B, min(v, 7))

    def indication(self, v):
        """Status LED: 0 none, 1 red, 2 blue, 3 green. Sent as both Indication and ScanIndication, like the Windows app."""
        self._set(0x44, v)
        self._set(0x41, v)

    def safe_idle(self):
        """All emitters off. Always allowed."""
        self._set(0x27, 1)
        self._set(0x1F, 1)
        self._set(0x21, 1)
        self._set(0x1B, 1)

    def status(self):
        return {
            "trigger_mode": self.trigger_mode(),
            "laser_work_mode": self.laser_work_mode(),
            "projector_control": self.projector_control(),
            "mono_strobe_mode": self.mono_strobe_mode(),
            "color_strobe_mode": self.color_strobe_mode(),
        }


def _strip(b):
    b = bytes(b).rstrip(b"\0")
    return b[:-2] if b.endswith(b"\r\n") else b
