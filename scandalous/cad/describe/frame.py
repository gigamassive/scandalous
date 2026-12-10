# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The board frame the scan is measured in, and the named shapes fitted to points."""
import cv2
import numpy as np
from scipy.optimize import least_squares


def to_board(points, board):
    """Scan points -> the board frame the rest of this module works in (z up from the marker board, mm).
    board: the scan's "board" entry (a point on the board and its normal). -> (P, frame); frame goes to from_board."""
    b = np.asarray(board, float).ravel()
    if b.size < 6:
        raise ValueError("this scan has no marker board: a CAD model needs the part scanned lying on the board")
    c, n = b[:3], b[3:6] / np.linalg.norm(b[3:6])
    P = np.asarray(points, float)
    if np.median((P - c) @ n) < 0:                                             # the normal towards the part
        n = -n
    e1 = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(n, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    B = np.stack([e1, np.cross(n, e1), n], axis=1)
    return (P - c) @ B, (c, B)


def from_board(X, frame):
    """Points in the board frame -> back in the scan's own frame."""
    c, B = frame
    return np.asarray(X, float) @ B.T + c


def mesh(shape, tol=0.05):
    """A cadquery shape as triangles (V (N,3), F (M,3)), wound outward: for drawing it."""
    V, T = shape.tessellate(tol, 0.2)
    return np.array([[v.x, v.y, v.z] for v in V]), np.array(T, np.int32)


def sdf_rrect(p, q):
    """Signed distance of points q (N,2) from a rounded rectangle p = cx, cy, turn, w, h, r (negative inside)."""
    cx, cy, t, w, h, r = p
    d = q - [cx, cy]
    ct, st = np.cos(t), np.sin(t)
    u = np.abs(np.c_[d @ [ct, st], d @ [-st, ct]]) - [w / 2 - r, h / 2 - r]
    return np.linalg.norm(np.maximum(u, 0), axis=1) + np.minimum(u.max(1), 0) - r


def fit_rrect(pts, scale=0.1, around=None):
    """Rounded rectangle through boundary points -> (cx, cy, turn, w, h, r) with w >= h, median miss.
    around: points whose bounding rectangle the answer must stay close to (a footprint), for when the boundary
    points cover only part of the outline."""
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(pts if around is None else around, np.float32))
    if w < h:
        w, h, a = h, w, a + 90
    p0 = [cx, cy, np.radians(a), w, h, min(w, h) / 8]
    lo, hi = ([0.5, 0.5], [1e3, 1e3]) if around is None else ([0.85 * w, 0.85 * h], [1.03 * w + 0.5, 1.03 * h + 0.5])
    r = least_squares(lambda p: sdf_rrect(p, pts), p0, loss="soft_l1", f_scale=scale,
                      bounds=([-np.inf] * 3 + lo + [0.01], [np.inf] * 3 + hi + [min(w, h) / 2]))
    p = r.x
    if p[3] < p[4]:
        p = np.array([p[0], p[1], p[2] + np.pi / 2, p[4], p[3], p[5]])
    p[5] = min(p[5], p[4] / 2)
    return p, float(np.median(np.abs(sdf_rrect(p, pts))))


def fit_circle(pts, scale=0.1):
    """Circle through boundary points -> (cx, cy, r), median miss."""
    c = pts.mean(0)
    r0 = np.linalg.norm(pts - c, axis=1).mean()
    r = least_squares(lambda p: np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) - p[2], [c[0], c[1], r0], loss="soft_l1",
                      f_scale=scale)
    return r.x, float(np.median(np.abs(r.fun)))


def robust_plane(x, y, z, iters=4, scale=0.1):
    A = np.c_[x, y, np.ones(len(x))]
    w = np.ones(len(x))
    for _ in range(iters):
        p = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
        w = 1.0 / np.sqrt(1.0 + ((A @ p - z) / scale) ** 2)
    return p


def _round_drop(r, d):
    return np.where(d < r, r - np.sqrt(np.maximum(r * r - (r - d) ** 2, 0)), 0.0)


def edge_profile(dist, drop, dmax=7.0, step=0.25):
    """How a face falls away towards its edge: the median drop at each distance in from the edge, read as a round
    (radius) and as a chamfer (width, slope) -> dict with both readings and how well each fits."""
    bins = np.arange(step, dmax, step)
    keep = [((dist >= b) & (dist < b + step)).sum() > 10 for b in bins]
    bins = bins[keep]
    if len(bins) < 6:
        return {"kind": "sharp", "size": 0.0, "round": 0.0, "chamfer": 0.0, "miss_round": 0.0, "miss_chamfer": 0.0}
    med = np.array([np.median(drop[(dist >= b) & (dist < b + step)]) for b in bins])
    mid = bins + step / 2
    base = float(np.median(med))                                               # most of the band is plain face
    flat = np.flatnonzero(np.abs(med - base) < 0.05)
    if len(flat):                                                              # the edge ends where the face is first flat:
        end = min(flat[0] + 5, len(med))                                       # what lies further in is not the edge
        med, mid = med[:end], mid[:end]
    ro = least_squares(lambda p: _round_drop(p[0], mid - p[1]) + p[2] - med, [1.0, 0.0, 0.0], loss="soft_l1",
                       f_scale=0.05, bounds=([0.05, -0.5, -0.3], [dmax, 0.8, 0.5])).x
    ch = least_squares(lambda p: np.maximum(p[0] - mid, 0) * p[1] + p[2] - med, [2.0, 1.0, 0.0], loss="soft_l1",
                       f_scale=0.05, bounds=([0.05, 0.2, -0.3], [dmax, 5.0, 0.5])).x
    mr = float(np.abs(_round_drop(ro[0], mid - ro[1]) + ro[2] - med).mean())
    mc = float(np.abs(np.maximum(ch[0] - mid, 0) * ch[1] + ch[2] - med).mean())
    big = float(np.nanmax(med[:4]) - base)                                     # how far the edge really drops
    lo, hi = sorted((mr, mc))
    if big < 0.25:
        kind = "sharp"
    elif lo > 0.5 * hi or hi - lo < 0.005:                                     # neither reading is clearly the better
        kind = "ambiguous"
    else:
        kind = "round" if mr < mc else "chamfer"
    size = {"sharp": 0.0, "round": ro[0], "chamfer": ch[0], "ambiguous": max(ro[0], ch[0])}[kind]
    return {"kind": kind, "round": float(ro[0]), "chamfer": float(ch[0]), "miss_round": mr, "miss_chamfer": mc,
            "size": float(size)}
