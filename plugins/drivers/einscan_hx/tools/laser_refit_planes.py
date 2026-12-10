#!/usr/bin/env python3
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Refit the 2 x 7 laser planes to this unit's own scan recordings.

    laser_refit_planes.py scan_a.raw scan_b.raw ... [--every N] [--out FILE]

Any handheld scan recording serves; no scanner is needed. Its lines are paired with the factory planes at 2 mm, each
plane is refitted to its points, and the pairing is repeated at 1 mm. Writes calib/laser/planes_refit.json, which
planes.load_fans uses. A plane with too few points, or whose refit is no tighter than the factory plane, is left out.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path)
import argparse
import json
import os

import numpy as np

from scandalous_plugins.drivers.einscan_hx import paths
from scandalous.scanning.frames import FRAME_BYTES, split_frame, stereo_left_right
from scandalous_plugins.drivers.einscan_hx.laser import reconstruct_planes
from scandalous_plugins.drivers.einscan_hx.planes import REFIT, PlaneSet, fit_plane
from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor, blank_markers

MIN_LINE = 40          # points: shorter lines are the ones most often mispaired
MIN_POINTS = 5000      # per plane, to refit it at all
ROUNDS = ((2.0, "factory planes, 2 mm"), (1.0, "refit, 1 mm"), (1.0, "refit, 1 mm"))


def frames(paths_, every):
    """Left and right images with the markers blanked, of every `every`-th mono frame of each recording."""
    out = []
    for path in paths_:
        n = os.path.getsize(path) // FRAME_BYTES
        with open(path, "rb") as f:
            for k in range(0, n, every):
                f.seek(k * FRAME_BYTES)
                mono = split_frame(f.read(FRAME_BYTES))[1]
                if mono is None:
                    continue
                l, r = [np.array(x) for x in stereo_left_right(mono)]
                voids = tuple(blank_markers(img)[1] for img in (l, r))
                out.append((l, r, voids))
    return out


def collect(rig, fans, imgs, tol):
    """Points of every long line, by (fan, plane)."""
    pts = {}
    for l, r, voids in imgs:
        P, info = reconstruct_planes(rig, fans, l, r, tol_in=tol, return_info=True, voids=voids)
        start = 0
        for j, _, n in info.get("lines", ()):
            if n >= MIN_LINE:
                pts.setdefault((info["fan"], j), []).append(P[start:start + n])
            start += n
    return {k: np.vstack(v) for k, v in pts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--every", type=int, default=8, help="use every N-th frame (default 8)")
    ap.add_argument("--out", default=os.path.join(paths.LASER_CALIB, REFIT))
    a = ap.parse_args()
    recon = LaserReconstructor(planes="factory")
    factory = {k: f.P.copy() for k, f in recon.fans.items()}
    imgs = frames(a.recordings, a.every)
    print(f"{len(imgs)} frames from {len(a.recordings)} recording(s)", flush=True)
    planes, stats = {k: P.copy() for k, P in factory.items()}, {}
    for tol, label in ROUNDS:
        pts = collect(recon.rig, {k: PlaneSet(P) for k, P in planes.items()}, imgs, tol)
        print(f"pairing with {label}: {sum(map(len, pts.values()))} points on long lines", flush=True)
        for (fan, j), X in sorted(pts.items()):
            if len(X) < MIN_POINTS:
                continue
            plane, keep = fit_plane(X, factory[fan][j])
            was = X @ factory[fan][j, :3] + factory[fan][j, 3]
            now = X @ plane[:3] + plane[3]
            if np.median(np.abs(now)) >= np.median(np.abs(was)):
                continue
            planes[fan][j] = plane
            stats[(fan, j)] = {"points": len(X), "kept": round(float(keep.mean()), 3),
                               "factory_offset_mm": round(float(np.median(was)), 3),
                               "factory_abs_mm": round(float(np.median(np.abs(was))), 3),
                               "refit_abs_mm": round(float(np.median(np.abs(now))), 3),
                               "tilt_deg": round(float(np.degrees(np.arccos(min(1.0, plane[:3] @ factory[fan][j, :3])))), 3),
                               "depth_mm": [round(float(v)) for v in np.percentile(X[:, 2], [2, 98])]}
    for (fan, j), s in sorted(stats.items()):
        print(f"fan {fan:>2} plane {j}: {s['points']:7d} points at {s['depth_mm'][0]}-{s['depth_mm'][1]} mm, median distance "
              f"{s['factory_abs_mm']:.2f} -> {s['refit_abs_mm']:.2f} mm (factory plane {s['factory_offset_mm']:+.2f} mm off, "
              f"tilted {s['tilt_deg']:.2f} deg)")
    doc = {"about": "laser planes refitted to scan recordings by plugins/drivers/einscan_hx/tools/laser_refit_planes.py; unit normal + offset, "
                    "left-camera frame, mm of the stereo calibration (before scandalous.scanning.scan.SCALE)",
           "recordings": [os.path.basename(p) for p in a.recordings], "every": a.every,
           "planes": {fan: {str(j): [float(v) for v in planes[fan][j]] for (f, j) in sorted(stats) if f == fan}
                      for fan in sorted(planes)},
           "stats": {f"{fan}/{j}": s for (fan, j), s in sorted(stats.items())}}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
