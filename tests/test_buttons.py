# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import pathlib
import threading
import time

import pytest

from scandalous_plugins.drivers.einscan_hx.buttons import ButtonPoller, decode
from scandalous.scanning import brightness as B

# ---------------------------------------------------------------------------
# Fixture-based tests: decode real captured heartbeat replies
# ---------------------------------------------------------------------------

_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "heartbeat_buttons.txt"


def _load_fixtures():
    """Parse heartbeat_buttons.txt -> list of (label, bytes) pairs."""
    rows = []
    for line in _FIXTURE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        label = parts[0]
        data = bytes(int(h, 16) for h in parts[1:])
        rows.append((label, data))
    return rows


@pytest.mark.parametrize("label,data", _load_fixtures(), ids=[r[0] for r in _load_fixtures()])
def test_fixture_decode(label, data):
    result = decode(data)
    if label == "none":
        assert result == set()
    else:
        assert result == {label}


def test_decode_trigger_from_observed_heartbeat():
    # heartbeat reply seen on Linux (2026-11-16): 07 21 00 00 00 00 10 ... -> byte 6 = 0x10 = function/trigger
    rep = bytes([0x07, 0x21, 0x00, 0x00, 0x00, 0x00, 0x10]) + bytes(1018)
    assert decode(rep) == {"func"}


def test_decode_bits():
    assert decode(bytes([7, 0x21, 0, 0, 0, 0, 0x05])) == {"down", "up"}
    assert decode(bytes([7, 0x21, 0, 0, 0, 0, 0x60])) == {"func_double", "func_long"}
    assert decode(bytes([7, 0x21])) == set()


def test_brightness_levels():
    assert B.clamp(0) == B.LOW and B.clamp(99) == B.HIGH
    powers = [B.LEVELS[k] for k in sorted(B.LEVELS)]
    assert powers == sorted(set(powers)) and powers[-1] == 100
    assert B.LEVELS[B.DEFAULT] == 50


class FakeCtl:
    """Heartbeat replies from a list of button bytes; the last one repeats."""

    def __init__(self, seq):
        self.seq = list(seq)

    def transact(self, op):
        assert op == 0xF8
        b = self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]
        return bytes([7, 0x21, 0, 0, 0, 0, b])


def poll(seq, settle=0.0):
    pressed, done = [], threading.Event()
    ctl = FakeCtl(seq)
    p = ButtonPoller(ctl, pressed.append, hz=500)
    p.SETTLE_S = settle
    p.start()
    threading.Thread(target=lambda: (time.sleep(0.25), done.set()), daemon=True).start()
    done.wait(2); p.stop(); p.join(1)
    return pressed


def test_each_press_is_reported_once():
    assert poll([0, 0x08, 0x08, 0x08, 0, 0x02, 0, 0x08, 0]) == ["left", "right", "left"]


def test_one_reply_without_the_key_is_not_a_second_press():
    # The HX sometimes answers another command late, and that answer read as a heartbeat shows no key. The trigger is
    # still latched in the next reply: that is the same pull, not a second one (it started the scan and paused it again).
    assert poll([0, 0x10, 0x10, 0, 0x10, 0x10, 0]) == ["func"]
    assert poll([0, 0x10, 0, 0, 0x10, 0]) == ["func"]
    assert poll([0, 0x10, 0, 0, 0, 0x10, 0]) == ["func", "func"]        # let go for three replies: a new pull


def test_press_latched_before_start_is_swallowed():
    # the HX keeps a trigger press from before the app started; it must not pause the scan on start
    assert poll([0x10, 0x10, 0x10, 0x10] + [0] * 400, settle=0.05) == []


def test_poller_survives_device_errors():
    class Flaky(FakeCtl):
        calls = 0

        def transact(self, op):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise OSError("glitch")
            return super().transact(op)
    pressed = []
    p = ButtonPoller(Flaky([0, 0x04, 0]), pressed.append, hz=500)
    p.SETTLE_S = 0.0
    p.start(); time.sleep(0.8); p.stop(); p.join(1)
    assert pressed == ["up"]


class FakeLaser:
    def __init__(self):
        self.lum = []

    def device_luminance(self, dev, v):
        self.lum.append((dev, v))


def test_every_brightness_level_sets_a_different_laser_power():
    ctl = FakeLaser()
    for level in B.LEVELS:
        B.apply(ctl, level)
    assert [d for d, _ in ctl.lum] == [1] * len(B.LEVELS) and len({v for _, v in ctl.lum}) == len(B.LEVELS)


def test_brightness_outside_the_range_is_clamped():
    ctl = FakeLaser()
    B.apply(ctl, 99)
    assert ctl.lum == [(1, B.LEVELS[B.HIGH])]
