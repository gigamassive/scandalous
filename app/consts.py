# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Constants the app's modules share."""
import os

from scandalous import paths


REPLAY_DEFAULT = os.path.join(paths.CAPTURE, "frames_led.raw")


LASER_REPLAY_DEFAULT = os.path.join(paths.RAW_LASER, "s1.raw")


HANDHELD_REPLAY_DEFAULT = os.path.join(paths.CAPTURE, "laser_20261117_174611.raw")   # DJI Mic 2 box on the board


# Frames between two crossings of a spot that both count (scandalous.scanning.live_support): 1.4 s at the 30 frames a
# second a scan gets through (measured: 3999 frames in 135 s).
LIVE_GAP = 40
IMAGE_HZ = 15.0      # camera previews are throttled; reconstruction sees every processed frame
