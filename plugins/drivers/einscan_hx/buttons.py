# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scanner buttons, read from the HeartBeat reply (HID opcode F8).

Byte 6 of the reply report is a button bitmask (BITS): the direction keys down, right, up, left in bit order, then the
function/trigger button, whose double and long presses the firmware reports itself. Every bit matches its physical key
on the hardware. Each event is latched in the reply for about 0.25-0.5 s, so 20 Hz polling sees every press.

The app maps left/right to brightness and up/down to zoom.
"""
import threading
import time

BITS = {0x01: "down", 0x02: "right", 0x04: "up", 0x08: "left",
        0x10: "func", 0x20: "func_double", 0x40: "func_long"}
BUTTON_BYTE = 6


def decode(rep):
    """Reply report (bytes) -> set of button names currently reported."""
    if len(rep) <= BUTTON_BYTE:
        return set()
    b = rep[BUTTON_BYTE]
    return {name for bit, name in BITS.items() if b & bit}


class ButtonPoller(threading.Thread):
    """Polls the heartbeat and calls on_press(name) once per press (rising edge)."""

    def __init__(self, ctl, on_press, hz=20.0):
        super().__init__(daemon=True)
        self.ctl, self.on_press, self.period = ctl, on_press, 1.0 / hz
        self.running = True
        self.held = set()
        self.missing = {}           # key -> replies in a row without it, while it still counts as held
        self.raw = None             # last reply byte, for diagnostics

    SETTLE_S = 1.0      # presses latched before we started (e.g. a stale trigger) are swallowed, not reported
    # A key counts as let go only after this many replies in a row without it. The HX sometimes answers another
    # command late (hid.transact), and that answer, read as a heartbeat, shows no key: without this, a press that is
    # still latched is then reported a second time, so one pull of the trigger starts a scan and pauses it again
    # 0.2 s later (seen on hardware). The firmware reports a real double press itself (func_double).
    RELEASE_POLLS = 3

    def run(self):
        t_start = time.time()
        while self.running:
            try:
                rep = self.ctl.transact(0xF8)
            except Exception:
                time.sleep(0.5)
                continue
            self.raw = rep[BUTTON_BYTE] if len(rep) > BUTTON_BYTE else None
            now = decode(rep)
            if time.time() - t_start < self.SETTLE_S:
                self.held = now
                time.sleep(self.period)
                continue
            for name in sorted(now - self.held):
                try:
                    self.on_press(name)
                except Exception:
                    pass
            held, missing = set(now), {}
            for name in self.held - now:            # not in this reply: let go only once it has stayed away
                n = self.missing.get(name, 0) + 1
                if n < self.RELEASE_POLLS:
                    held.add(name); missing[name] = n
            self.held, self.missing = held, missing
            time.sleep(self.period)

    def stop(self):
        self.running = False
