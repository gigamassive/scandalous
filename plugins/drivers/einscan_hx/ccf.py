# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera calibration: the driver's own cameras.json, and the decoder for the vendor's files and on-device records.

Record = 33 float64 LE (264 bytes), optionally followed by 64 int32 random padding:
  [0] fx [1] fy [2,3] 0 [4] cx [5] cy [6,7] 0 [8] skew
  [10..14] distortion k1 k2 p1 p2 k3 (OpenCV order)   [15..19] 0
  [20..22] T (mm) [23..31] R row-major (world -> camera; world = calibration board)   [32] RMS?
"""
import json
import os
import struct

import numpy as np

CAMERAS = "cameras.json"
# cameras.json holds the 33 numbers of each camera, decoded (`load_camera`). The vendor's files (`load_ccf`) are not
# kept in the repo; tools/import_calibration.py turns a unit's files into cameras.json.
VENDOR_FILE = {"left": "LeftCCF.txt", "right": "RightCCF.txt", "tex": "TexCCF.txt"}

# The Left/Right files and device records 0/1536 are obfuscated by adding fixed integers to [8], [10..14] and
# [23..31]. With these subtracted the rotations are orthonormal to 1e-15 and the stereo baseline is 176-178 mm.
_FILE_OFF = {8: -2, 10: 0, 11: 6, 12: 2, 13: 7, 14: 13,
             **dict(zip(range(23, 32), (-2, -4, -11, -9, 0, 5, -11, -12, 0)))}
_DEV_OFF = {8: 5, 10: 9, 11: 6, 12: 4, 13: 17, 14: 7,
            **dict(zip(range(23, 32), (-2, -1, -10, -7, 8, 0, -10, -8, 0)))}


class Camera:
    def __init__(self, v):
        self.raw = v
        self.K = np.array([[v[0], v[8], v[4]], [0, v[1], v[5]], [0, 0, 1]])
        self.dist = np.array(v[10:15])
        self.R = np.array(v[23:32]).reshape(3, 3)
        self.T = np.array(v[20:23])
        self.rms = v[32]

    def __repr__(self):
        return f"Camera(f=({self.K[0,0]:.1f},{self.K[1,1]:.1f}) c=({self.K[0,2]:.1f},{self.K[1,2]:.1f}) dist={np.round(self.dist,4)})"


def _decode(v, offsets):
    v = np.array(v, float)
    for i, o in offsets.items():
        v[i] -= o
    return Camera(v)


def load_ccf(path, obfuscated=None):
    b = open(path, "rb").read()
    v = struct.unpack_from("<33d", b, 0)
    if obfuscated is None:
        obfuscated = len(b) > 264
    return _decode(v, _FILE_OFF) if obfuscated else Camera(np.array(v))


def load_camera(calib, name):
    """Camera `name` ("left", "right" or "tex") from the calibration folder's cameras.json."""
    path = os.path.join(calib, CAMERAS)
    with open(path) as f:
        cameras = json.load(f)["cameras"]
    if name not in cameras:
        raise KeyError(f"{path}: no camera {name!r}")
    return Camera(np.array(cameras[name], float))


def from_device_record(blob, off):
    """Records at user-area offsets 0 and 1536 are obfuscated; 3072 is plain."""
    v = struct.unpack_from("<33d", blob, off + 2)
    return _decode(v, _DEV_OFF) if off in (0, 1536) else Camera(np.array(v))


def stereo(a, b):
    """Pose of camera b relative to camera a: x_b = R x_a + t."""
    R = b.R @ a.R.T
    return R, b.T - R @ a.T
