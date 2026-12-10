# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The projector's speckle pattern matched between the cameras, tracked by the markers on the board."""
from scandalous.interfaces.driver import get_driver
from scandalous.interfaces.mode import ScanMode


class LedScan(ScanMode):
    id, name, version = "led_scan", "LED structured-light scan", "1.0"
    emitter = "projector"
    handheld = keeps_reconstructor = True       # a turned-over object is still lit by the projector
    emitter_on, emitter_off = "Projector on", "Projector off"
    trigger_mode = 3
    note = ("Projector on (structured-light speckle). Put the object on the marker board, "
            "hold the scanner about 45 cm away and sweep slowly; keep markers in view.")

    @property
    def reconstructor(self):
        return get_driver().speckle_reconstructor()
