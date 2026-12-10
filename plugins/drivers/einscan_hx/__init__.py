# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The EinScan HX driver (original, type E3; USB 3267:5752), loaded as a plugin by the `driver` extension point.

Everything specific to the scanner lives here: the HID protocol with FORBIDDEN and the emitter lock (hid.py), the
cameras, mode presets, buttons, laser fans, calibration and reconstruction. The core imports nothing from here.

Safety contract: FORBIDDEN is exactly {0xEE, 0xEF, 0xF3, 0xF6}, emitters stay locked behind `unlock_emitters(yes=True)`,
and every path that starts emitters ends in `safe_idle()`.
"""
from .device import Scanner
from .hid import EmitterLocked, FORBIDDEN, HxControl, HxError
from .frames import FrameKind, split_frame
from .driver import HxDriver

__all__ = ["Scanner", "EmitterLocked", "FORBIDDEN", "HxControl", "HxError", "FrameKind", "split_frame", "HxDriver"]

PLUGIN = HxDriver          # what the `driver` extension point loads from this folder
