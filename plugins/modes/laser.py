# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The laser scan with the scanner held still: points accumulate in the camera frame."""
from scandalous.interfaces.driver import get_driver
from scandalous.interfaces.mode import ScanMode


class Laser(ScanMode):
    id, name, version = "laser", "Laser scan (static)", "1.0"
    emitter = "laser"
    brightness = True
    emitter_on, emitter_off = "Laser on", "Laser off"
    trigger_mode = 1
    note = ("Lasers on (class 2 line lasers): keep them away from eyes. "
            "Hold the scanner still; points accumulate in the 3D view.")

    @property
    def reconstructor(self):
        return get_driver().reconstructor()
