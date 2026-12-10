# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode HX UVC frames (2,621,440 bytes, advertised as Y16 1280x1024).

Each 2560-byte row alternates 4 bytes of slot A and 4 bytes of slot B, and within each 4-byte group the pixel
order is reversed (32-bit words, byte-swapped).
  mono frame   : A = mono camera A, B = mono camera B (stereo pair)
  colour frame : A = filler AA AA 55 55, B = colour sensor (raw Bayer)
Which mono camera is left vs right is fixed by the calibration extrinsics (calib.py).
"""
import enum

import numpy as np

W, H = 1280, 1024
FRAME_BYTES = W * H * 2
COLOR_MARK = b"\xaa\xaa\x55\x55"


class FrameKind(enum.Enum):
    MONO = "mono"
    COLOR = "color"


def split_frame(buf):
    """Return (kind, images). MONO -> (A, B), COLOR -> (bayer,). Arrays are uint8 HxW views."""
    a = np.frombuffer(buf, np.uint8)
    if a.size != FRAME_BYTES:
        raise ValueError(f"frame is {a.size} bytes, expected {FRAME_BYTES}")
    slots = a.reshape(H, W // 4, 2, 4)
    A = slots[:, :, 0, ::-1].reshape(H, W)
    B = slots[:, :, 1, ::-1].reshape(H, W)
    if bytes(buf[:4]) == COLOR_MARK:
        return FrameKind.COLOR, (B,)
    return FrameKind.MONO, (A, B)


def frame_counter(buf):
    """Byte 4 increments per frame of each kind (observed); width unknown, treat as u8."""
    return buf[4]


def stereo_left_right(mono):
    """Mono slots (A, B) -> (left, right) in the calibration's image coordinates.

    Checked against LeftCCF/RightCCF: slot A is the left camera as-is; slot B is the right camera
    mounted upside down (rotate 180). Flat surface triangulated at 466 +/- 2 mm, reprojection 0.17 px.
    """
    A, B = mono
    return A, B[::-1, ::-1]
