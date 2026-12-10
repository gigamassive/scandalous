# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laser-scan brightness levels: each level is a laser power (HID DeviceLuminance, device 1).

Laser power is the only control that changes the image. At 10 % the line peaks are well exposed (0 % clipped), at
25 % about 10 % are clipped, and from 50 % to 100 % the image is identical with over half of the peaks clipped. V4L2
Gain and Brightness have no effect at any value, and laser on-time has none between 1 and 10 ms. So the levels mostly
cover 10-50 %, with 100 % kept as a top step.
"""
LEVELS = {1: 10, 2: 15, 3: 20, 4: 25, 5: 30, 6: 35, 7: 40, 8: 50, 9: 100}       # level: laser power %
DEFAULT = 8             # 50 %: at 25 % the line is hard to see while scanning
LOW, HIGH = min(LEVELS), max(LEVELS)


def clamp(level):
    return max(LOW, min(HIGH, int(level)))


def apply(ctl, level):
    """Set the laser power for `level`. Returns a short description."""
    level = clamp(level)
    ctl.device_luminance(1, LEVELS[level])
    return f"level {level}: laser {LEVELS[level]}%"
