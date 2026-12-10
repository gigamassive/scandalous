# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The laser planes: the driver's own factory_planes.json, and the decoder for the vendor's plane files.

`load_factory_fans` reads calib/laser/factory_planes.json: per fan, the planes as unit normal + offset. `load_planes`
decodes the vendor's files (plane_equation_left.txt = fan "-1", _right = fan "1"; not kept in the repo). Plane index
0..6 follows file order, which for fan -1 is the self-calibrated fan's order reversed. The factory planes are tilted
0.2-1.2 degrees against the driver's stereo geometry, enough for pairing at 1 mm to take a wrong pair one plane over;
tools/laser_refit_planes.py refits them to scan recordings, and `load_fans` uses its planes_refit.json when it is there.
"""
import json
import os
import struct

import numpy as np

FILE_FOR_FAN = {"-1": "plane_equation_left.txt", "1": "plane_equation_right.txt"}


def load_planes(path):
    """Decode a vendor plane file. -> (version, planes (n, 4) as unit normal + offset: n.x + d = 0)."""
    # The file (binary, LE), from static analysis of the vendor's loader:
    #   int32   version            (1 in _left, 2 in _right on the example unit; the loader only checks _left == 1)
    #   int32   n                  planes in this fan (7)
    #   n x {   float64[10]        per-plane fit block (not needed for reconstruction)
    #           float64[4]  a b c d  plane a*x + b*y + c*z + d = 0, LEFT camera frame, mm; a is normalised to 1 }
    #   int32   8
    #   float32[36]                8 refits of the middle plane (a b c d each) + 4 trailing floats
    b = open(path, "rb").read()
    ver, n = struct.unpack_from("<2i", b, 0)
    if n <= 0 or len(b) < 8 + n * 112:
        raise ValueError(f"{path}: bad plane file (n={n}, {len(b)} bytes)")
    P = np.array([struct.unpack_from("<4d", b, 8 + i * 112 + 80) for i in range(n)])
    return ver, P / np.linalg.norm(P[:, :3], axis=1, keepdims=True)


class PlaneSet:
    """A fan as an explicit list of calibrated planes; same interface as fan.Fan for reconstruct_fans."""

    def __init__(self, planes):
        self.P = np.asarray(planes, float)
        self.jmin, self.jmax = 0, len(self.P) - 1

    @classmethod
    def load(cls, path):
        return cls(load_planes(path)[1])

    def index_residual(self, X):
        """Nearest plane index and |distance| (mm) of each point X (N,3) to it."""
        D = np.abs(X @ self.P[:, :3].T + self.P[:, 3][None, :])
        j = D.argmin(1)
        return j, D[np.arange(len(X)), j]


def load_vendor_fans(vendor_dir):
    """The fans from a folder of the vendor's own plane files (a unit's own calibration)."""
    return {k: PlaneSet.load(os.path.join(vendor_dir, f)) for k, f in FILE_FOR_FAN.items()}


FACTORY = "factory_planes.json"


def load_factory_fans(calib):
    """The unit's factory laser planes, from the calibration folder's laser/factory_planes.json."""
    with open(os.path.join(calib, "laser", FACTORY)) as f:
        return {k: PlaneSet(P) for k, P in json.load(f)["planes"].items()}


REFIT = "planes_refit.json"


def load_fans(calib):
    """The unit's laser planes: the factory planes, with every plane that has been refitted to this unit's own scans
    (calib/laser/planes_refit.json) taken from there instead."""
    fans = load_factory_fans(calib)
    path = os.path.join(calib, "laser", REFIT)
    if os.path.exists(path):
        for key, planes in json.load(open(path))["planes"].items():
            P = fans[key].P.copy()
            for j, plane in planes.items():
                P[int(j)] = plane
            fans[key] = PlaneSet(P)
    return fans


def fit_plane(X, guess, rounds=6, floor=0.3):
    """Plane through the points X (N,3) that most of them lie on. -> (unit normal + offset (4,), kept (N,) bool).

    A scan's lines on one laser plane hold a minority of points that belong elsewhere (a wrong pair, a reflection),
    so the fit is repeated on the points within 2.5 robust standard deviations (at least `floor` mm) of the last one.
    `guess` (4,) only settles which way the normal points."""
    X = np.asarray(X, float)
    keep = np.ones(len(X), bool)
    for _ in range(rounds):
        c = X[keep].mean(0)
        n = np.linalg.svd(X[keep] - c, full_matrices=False)[2][2]
        n = n * (1 if n @ np.asarray(guess, float)[:3] >= 0 else -1)
        d = -n @ c
        r = X @ n + d
        mid = np.median(r[keep])                    # strays on one side pull the fit towards them: measure from the bulk
        sd = 1.4826 * np.median(np.abs(r[keep] - mid))
        keep = np.abs(r - mid) < max(2.5 * sd, floor)
    return np.r_[n, d], keep
