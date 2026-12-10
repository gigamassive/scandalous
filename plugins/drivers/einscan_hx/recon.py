# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame laser reconstruction with the calibrated stereo rig and laser fans.

The scanner-independent point-cloud cleanup (remove_outliers, multi_frame_support, bad_pose_frames, surface_consensus,
refine_frames, write_ply) lives in the core (scandalous.scanning.recon); the HX driver imports it from there and re-exports it so the
existing `scandalous.scanning.recon` names keep working.
"""
import json
import os

import numpy as np

from . import paths
from .ccf import load_camera
from .fan import Fan
from .frames import stereo_left_right
from .laser import StereoRig, reconstruct_fans, reconstruct_planes
from .planes import load_factory_fans, load_fans
from scandalous.scanning.recon import (
    bad_pose_frames, multi_frame_support, refine_frames, remove_outliers, surface_consensus, write_ply)

__all__ = ["LaserReconstructor", "bad_pose_frames", "multi_frame_support", "refine_frames", "remove_outliers",
           "surface_consensus", "write_ply"]


class LaserReconstructor:
    def __init__(self, calib=paths.CALIB, zmin=250, zmax=800, planes="vendor"):
        """planes: "vendor" = the unit's factory planes (calib/laser/factory_planes.json) with the planes
        refitted to this unit's scans (calib/laser/planes_refit.json) in place of theirs, "factory" = the factory
        planes alone, "fans" = the driver's self-calibrated fan models (calib/laser/fans.json)."""
        self.rig = StereoRig(load_camera(calib, "left"), load_camera(calib, "right"), zmin=zmin, zmax=zmax)
        self.mode = planes
        if planes == "vendor":
            self.fans = load_fans(calib)
        elif planes == "factory":
            self.fans = load_factory_fans(calib)
        else:
            self.fans = {k: Fan.from_json(v) for k, v in json.load(open(os.path.join(calib, "laser", "fans.json"))).items()}

    takes_known_markers = True
    uses_worker_pool = True     # the app's _start_pool puts its laser lines on worker processes (scandalous.scanning.pool)

    def __call__(self, mono, mask_markers=True, known=None):
        """mono = (slot A, slot B) from split_frame -> (points Nx3 mm in left-camera frame, info).

        Marker dots are bright and would be picked up as laser peaks, so they are blacked out first.
        known: marker centres (K,3) in the left-camera frame, from the tracked pose and the marker map. A marker partly
        hidden by the object is a crescent, not a dot, so the detector misses it; it is blacked out where the map
        says it is.
        """
        l, r = [np.array(x) for x in stereo_left_right(mono)]
        voids = (None, None)
        if mask_markers:
            voids = tuple(blank_markers(img)[1] for img in (l, r))
            if known is not None and len(known):
                for img, void, (uv, rad) in zip((l, r), voids, project_markers(self.rig, known)):
                    blank_known(img, void, uv, rad)
        if self.mode in ("vendor", "factory"):
            return reconstruct_planes(self.rig, self.fans, l, r, return_info=True, voids=voids)
        return reconstruct_fans(self.rig, self.fans, l, r, return_info=True, voids=voids)



def blank_markers(img, scale=2.2):
    import cv2
    from scandalous.scanning.markers import detect
    """Black out the marker dots in `img` (in place). -> (img, bool image of the blanked pixels)."""
    pts, rad = detect(img)
    void = np.zeros(img.shape[:2], np.uint8)
    for (x, y), r in zip(pts, rad):
        cv2.circle(void, (int(round(x)), int(round(y))), int(np.ceil(r * scale)) + 2, 1, -1)
    img[void > 0] = 0
    return img, void > 0


MARKER_RADIUS = 3.0     # mm, the white dot of an EinScan marker


def project_markers(rig, X, radius=MARKER_RADIUS):
    """Marker centres X (K,3, left-camera frame) -> ((uv, radius px) in the left image, the same in the right)."""
    import cv2
    from .ccf import stereo
    X = np.asarray(X, np.float64).reshape(-1, 3)
    Rr, t = stereo(rig.L, rig.R)
    out = []
    for cam, R, T in ((rig.L, np.eye(3), np.zeros(3)), (rig.R, Rr, np.asarray(t, float).ravel())):
        Xc = X @ R.T + T
        front = Xc[:, 2] > 50
        uv = cv2.projectPoints(Xc[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)[0].reshape(-1, 2) \
            if front.any() else np.zeros((0, 2))
        out.append((uv, cam.K[0, 0] * radius / Xc[front, 2]))
    return out


def blank_known(img, void, uv, rad, thr=170, grow=1.6, pad=3):
    """Black out what is left of known markers in `img` (in place, after blank_markers) and add it to `void`.

    A bright blob is taken for a marker fragment when it lies wholly inside the disc where a known marker projects.
    A laser line that crosses the disc reaches far outside it and is left alone, and so is the object's surface when
    it hides the marker completely."""
    import cv2
    H, W = img.shape[:2]
    n, lab, stats, cen = cv2.connectedComponentsWithStats((img > thr).astype(np.uint8), connectivity=8)
    if n <= 1 or len(uv) == 0:
        return img, void
    R = np.asarray(rad) * grow + pad
    hit = np.zeros(n, bool)
    for i in range(1, n):
        x0, y0, w, h = stats[i, :4]
        d = np.hypot(uv[:, 0] - cen[i, 0], uv[:, 1] - cen[i, 1])
        j = int(np.argmin(d))
        corners = np.array([[x0, y0], [x0 + w, y0], [x0, y0 + h], [x0 + w, y0 + h]], float)
        hit[i] = d[j] < R[j] and np.all(np.hypot(*(corners - uv[j]).T) < R[j] + 1)
    if hit.any():
        m = cv2.dilate(hit[lab].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        img[m] = 0
        void |= m
    return img, void

