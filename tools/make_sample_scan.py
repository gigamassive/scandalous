#!/usr/bin/env python3
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the sample scan file (samples/sample.scandalous) the README tells a newcomer to open.

    tools/make_sample_scan.py [PATH]     default: samples/sample.scandalous

The file holds one made-up scan and the mesh the app's own mesher builds from it, so a fresh install with no scanner
and no API key has something real to open: a 60 x 40 x 20 mm block with a step cut from one corner and a 12 mm hole
through it, standing on the board, as a scanner circling above would see it. Run it again when the file format changes.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path)
import os
import sys

import numpy as np

from scandalous.files import scanfile as SF
from scandalous.scanning.scan import mesh_scan

SIZE = np.array([60.0, 40.0, 20.0])
STEP = np.array([40.0, 22.0, 10.0])         # the corner beyond this point is cut away
HOLE, HOLE_R = np.array([18.0, 20.0]), 6.0
BOARD = np.array([0, 0, 0, 0, 0, 1.0])      # the plane z = 0, normal up


def block(rng, n):
    """Points on the block's surface and their outward normals."""
    P, N = [], []
    for axis in range(3):
        for side in (0, 1):
            X = rng.uniform(0, SIZE, (n, 3)); X[:, axis] = side * SIZE[axis]
            m = np.zeros((n, 3)); m[:, axis] = 2 * side - 1
            P.append(X); N.append(m)
    P, N = np.vstack(P), np.vstack(N)
    keep = ~np.all(P > STEP - 1e-9, axis=1)                                    # the corner that is cut away
    keep &= ~((np.abs(P[:, 2] - SIZE[2]) < 1e-9) & (np.linalg.norm(P[:, :2] - HOLE, axis=1) < HOLE_R))   # the hole's mouth
    P, N = [P[keep]], [N[keep]]
    for axis in range(3):                                                      # the three faces of the step
        lo, hi = STEP.copy(), SIZE.copy(); hi[axis] = lo[axis]
        m = np.zeros(3); m[axis] = 1.0
        P.append(rng.uniform(lo, hi, (n // 6, 3))); N.append(np.tile(m, (n // 6, 1)))
    a, z = rng.uniform(0, 2 * np.pi, n // 3), rng.uniform(0, SIZE[2], n // 3)   # the wall of the hole
    P.append(np.c_[HOLE + HOLE_R * np.c_[np.cos(a), np.sin(a)], z]); N.append(np.c_[-np.cos(a), -np.sin(a), 0 * a])
    return np.vstack(P), np.vstack(N)


def a_scan(n=4000, seed=0):
    """The block as scanned from eight places around and above it, with a little noise."""
    rng = np.random.default_rng(seed)
    P, N = block(rng, n)
    c = np.r_[SIZE[:2] / 2, 0.0]
    eyes = np.array([c + [380 * np.cos(a), 380 * np.sin(a), h] for a in np.radians(np.arange(0, 360, 45))
                     for h in (220.0, 420.0)])
    facing = np.einsum("nki,ni->nk", eyes[None] - P[:, None], N)
    seen = (facing.max(1) > 0) & (N[:, 2] > -0.5)                              # the underside lies on the board
    best = facing[seen].argmax(1)
    Q = (P[seen] + rng.normal(0, 0.03, (int(seen.sum()), 3))).astype(np.float32)
    order = np.argsort(best, kind="stable")
    return {"points": Q[order], "origins": eyes[best][order].astype(np.float32),
            "frames": (np.arange(len(Q)) // 60).astype(np.int32),               # sixty points to a frame, in sweep order
            "board": BOARD.copy(), "markers": np.zeros((0, 3), np.float32), "setup": np.array("board")}


def build(path, log=lambda *_: None):
    scan = a_scan()
    V, F = mesh_scan(scan, voxel=0.8, log=log)          # the block already stands level on z = 0: no placement to apply
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    SF.save(path, parts=[], scan=scan, mesh=(V, F, None), placement=np.eye(4), board=scan["board"],
            info={"sample": True, "note": "a made-up block with a step and a hole, written by tools/make_sample_scan.py"})
    return scan, V, F


def main(argv):
    path = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                      "samples", "sample.scandalous")
    scan, V, F = build(path)
    print(f"wrote {path}: {len(scan['points']):,} points, {len(F):,} triangles")


if __name__ == "__main__":
    main(sys.argv)
