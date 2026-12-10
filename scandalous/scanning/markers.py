# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Retro-reflective marker detection and stereo triangulation.

Markers (EinScan stickers) appear as small, bright, round blobs under the synced mono LEDs. Laser lines are also
bright but long and thin, so shape filters separate them.
"""
import cv2
import numpy as np


def detect(img, thr=170, min_area=30, max_area=1500, min_fill=0.6, max_aspect=3.2, ring_ratio=0.35):
    """Return Nx2 float32 sub-pixel centres (distorted image coordinates) and radii.

    EinScan markers are white dots on a black ring; seen obliquely they are ellipses. Accept compact bright blobs
    whose outline is well described by an ellipse and whose surrounding annulus is dark (rejects specular glints and
    laser fragments).
    """
    img = np.asarray(img)
    _, th = cv2.threshold(img, thr, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = img.astype(np.float32)
    H, W = img.shape
    out, rad = [], []
    for c in contours:
        a = cv2.contourArea(c)
        if a < min_area or a > max_area or len(c) < 6:
            continue
        (cx, cy), (MA, ma), ang = cv2.fitEllipse(c)
        major, minor = max(MA, ma), min(MA, ma)
        if minor < 3 or major / minor > max_aspect:
            continue
        if a / (np.pi / 4 * MA * ma) < min_fill:      # outline must fill its fitted ellipse
            continue
        # dark ring: mean of an annulus 1.3-2.0x the ellipse vs the blob
        r_out = int(major) + 2
        x0, x1, y0, y1 = int(max(0, cx - r_out)), int(min(W, cx + r_out + 1)), int(max(0, cy - r_out)), int(min(H, cy + r_out + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        t = np.deg2rad(ang); dx, dy = xx - cx, yy - cy
        u = (dx * np.cos(t) + dy * np.sin(t)) / (MA / 2); v = (-dx * np.sin(t) + dy * np.cos(t)) / (ma / 2)
        rr = np.sqrt(u * u + v * v)
        win = f[y0:y1, x0:x1]
        inner, ring = win[rr < 0.8], win[(rr > 1.3) & (rr < 2.0)]
        if len(inner) == 0 or len(ring) == 0 or np.median(ring) > ring_ratio * np.median(inner):
            continue
        w = np.clip(win - np.median(ring), 0, None) * (rr < 1.25)
        s = w.sum()
        if s <= 0:
            continue
        out.append(((xx * w).sum() / s, (yy * w).sum() / s)); rad.append(np.sqrt(a / np.pi))
    return np.array(out, np.float32).reshape(-1, 2), np.array(rad, np.float32)


def triangulate(rig, left_img, right_img, max_dy=1.5):
    """Detect markers in both images, match along rectified rows, triangulate. Returns Mx3 (left-camera frame, mm)."""
    pl, rl_ = detect(left_img)
    pr, rr_ = detect(right_img)
    if len(pl) == 0 or len(pr) == 0:
        return np.zeros((0, 3))
    ql, qr = rig.rectify_pts(pl, 0), rig.rectify_pts(pr, 1)
    pts, used = [], set()
    for i, p in enumerate(ql):
        dy = np.abs(qr[:, 1] - p[1])
        disp = p[0] - qr[:, 0]
        z = rig.depth(disp)
        ok = np.nonzero((dy < max_dy) & (z > rig.zmin) & (z < rig.zmax))[0]
        if len(ok) != 1:          # ambiguous or missing -> skip (markers are plentiful)
            continue
        j = int(ok[0])
        if j in used:
            continue
        used.add(j)
        pts.append(rig.to3d(np.array([p[0]]), np.array([p[1]]), np.array([disp[j]]))[0])
    return np.array(pts).reshape(-1, 3)
