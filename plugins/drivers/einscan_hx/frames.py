# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The HX frame format: the interleaved stereo packing and the colour mark.

The canonical implementation lives in the core (scandalous.scanning.frames), because the recordings and the replay code depend on
the format and the core must not import the driver. This module re-exports it so the driver's own code (and anything
importing scandalous_plugins.drivers.einscan_hx.frames) sees the same names.
"""
from scandalous.scanning.frames import COLOR_MARK, FRAME_BYTES, H, W, FrameKind, frame_counter, split_frame, stereo_left_right

__all__ = ["W", "H", "FRAME_BYTES", "COLOR_MARK", "FrameKind", "split_frame", "frame_counter", "stereo_left_right"]
