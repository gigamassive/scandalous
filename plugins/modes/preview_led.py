# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The cameras with the white strobe LEDs."""
from scandalous.interfaces.mode import ScanMode


class PreviewLed(ScanMode):
    id, name, version = "preview_led", "Preview + mono LEDs", "1.0"
    emitter = "laser"
    note = "White strobe LEDs flash with the mono cameras. No lasers, no projector."
