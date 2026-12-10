# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from scandalous_plugins.drivers.einscan_hx.hid import EmitterLocked, HxControl, HxError


class Fake(HxControl):
    def __init__(self):
        self.emitters_unlocked = False
        self.sent = []

    def transact(self, op, args=()):
        if op in (0xEE, 0xEF, 0xF3, 0xF6):
            raise HxError("forbidden")
        self.sent.append((op, tuple(args)))
        if op == 0xF4:
            return bytes.fromhex("07 21 0a 0b 0c 0d 0e 0f 00 09 0d 0a") + b"\0" * 1013
        if op == 0xF2:
            return b"\x07\x21E3HXV116_\x02215EN\r\n" + b"\0" * 1006
        return bytes.fromhex("07 21 01 05 0d 0a") + b"\0" * 1019


def test_emitters_locked_by_default():
    c = Fake()
    for fn in (lambda: c.laser_work_mode(4), lambda: c.projector_control(3), lambda: c.mono_strobe_mode(2)):
        with pytest.raises(EmitterLocked):
            fn()
    assert c.sent == []


def test_safe_idle_allowed_and_ordered():
    c = Fake()
    c.safe_idle()
    assert c.sent == [(0x27, (1,)), (0x1F, (1,)), (0x21, (1,)), (0x1B, (1,))]


def test_unlock_then_emit():
    c = Fake()
    c.unlock_emitters(yes=True)
    c.mono_strobe_mode(2)
    assert c.sent == [(0x1F, (2,))]


def test_identity_parsing():
    c = Fake()
    assert c.serial() == "0A0B0C0D0E0F00"                 # a made-up serial: 7 bytes, upper-case hex
    assert c.firmware_version().startswith("E3HXV116_")
    assert c.trigger_mode() == 5


def test_period_and_lighttime_encoding():
    c = Fake()
    c.scan_trigger_period_us(33000)
    c.led_strobe_light_time_us(0, 1500)
    assert c.sent == [(0x1D, (0, 0, 0x80, 0xE8)), (0x50, (0, 1, 0x05, 0xDC))]


def test_laser_luminance_level_is_locked_and_clamped():
    c = Fake()
    with pytest.raises(EmitterLocked):
        c.laser_luminance_level(3)
    assert c.sent == []
    c.unlock_emitters(yes=True)
    c.laser_luminance_level(9); c.laser_luminance_level(-1)
    assert c.sent == [(0x39, (3,)), (0x39, (0,))]
