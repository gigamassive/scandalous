# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""On-device calibration in the 12 KiB user area (read with HID F5, 512-byte blocks).

Partially decoded. Three records at 0, 1536 and 3072, each:
  u16 header, then float64 LE: @2 fx, @10 fy, @34 cx, @42 cy, @66..114 six coefficients,
  @162 T (3, mm), @186 3x3 matrix (orthonormal only in the 3072 record).
Records 0 and 1536 hold non-distortion coefficients and a non-rotation matrix; meaning still unknown.
"""
import struct

import numpy as np

RECORD_OFFSETS = (0, 1536, 3072)


def parse_record(blob, off):
    d = lambda o: struct.unpack_from("<d", blob, off + o)[0]
    m = np.array(struct.unpack_from("<9d", blob, off + 186)).reshape(3, 3)
    return {
        "header": struct.unpack_from("<H", blob, off)[0],
        "fx": d(2), "fy": d(10), "cx": d(34), "cy": d(42),
        "coeffs": list(struct.unpack_from("<6d", blob, off + 66)),
        "T_mm": list(struct.unpack_from("<3d", blob, off + 162)),
        "M": m,
        "M_is_rotation": bool(np.allclose(m @ m.T, np.eye(3), atol=1e-3)),
    }


def parse_user_area(blob):
    return [parse_record(blob, o) for o in RECORD_OFFSETS if o + 258 <= len(blob)]
