# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The laser scan with the scanner moved by hand, tracked by the markers on the board."""
from scandalous.interfaces.driver import get_driver
from scandalous.interfaces.mode import ScanMode


class Handheld(ScanMode):
    id, name, version = "handheld", "Laser scan (handheld, markers)", "1.0"
    emitter = "laser"
    handheld = brightness = skippable = True
    emitter_on, emitter_off = "Laser on", "Laser off"
    trigger_mode = 1
    note = ("Lasers on (class 2 line lasers): keep them away from eyes. "
            "Put the object on the marker board, hold the scanner about 45 cm away and sweep slowly; "
            "keep markers in view.")

    @property
    def reconstructor(self):
        return get_driver().reconstructor()
