# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Marker-based pose tracking: frame markers (camera frame) -> scanner pose in a world frame built from the markers."""
import numpy as np
from scipy.spatial import cKDTree


def kabsch(A, B, w=None):
    """Rigid R, t minimising |R A + t - B|."""
    w = np.ones(len(A)) if w is None else w
    ca, cb = (A * w[:, None]).sum(0) / w.sum(), (B * w[:, None]).sum(0) / w.sum()
    H = ((A - ca) * w[:, None]).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


class MarkerMap:
    MIN_SEED = 6        # a map started from fewer markers can stop tracking for good: it only grows while tracking

    def __init__(self, match_mm=3.0, min_matches=4):
        self.pts = np.zeros((0, 3)); self.cnt = np.zeros(0)
        self.match_mm, self.min_matches = match_mm, min_matches
        self.R, self.t = np.eye(3), np.zeros(3)   # last pose (camera -> world)
        self.lost = 0

    def _assoc(self, Xw, tol):
        if len(self.pts) == 0:
            return np.full(len(Xw), -1)
        d, j = cKDTree(self.pts).query(Xw)
        j = np.where(d < tol, j, -1)
        # one map marker per frame marker
        seen = {}
        for i, jj in enumerate(j):
            if jj < 0:
                continue
            if jj in seen and d[seen[jj]] <= d[i]:
                j[i] = -1
            else:
                if jj in seen:
                    j[seen[jj]] = -1
                seen[jj] = i
        return j

    def _from_distances(self, X):
        """Relocalise without a pose prior: match by pairwise-distance signatures, verify with RANSAC."""
        if len(self.pts) < 4 or len(X) < 4:
            return None
        D_map = np.linalg.norm(self.pts[:, None] - self.pts[None], axis=2)
        D_frm = np.linalg.norm(X[:, None] - X[None], axis=2)
        best = None
        rng = np.random.default_rng(0)
        for _ in range(200):
            a, b, c = rng.choice(len(X), 3, replace=False)
            dab, dac, dbc = D_frm[a, b], D_frm[a, c], D_frm[b, c]
            if min(dab, dac, dbc) < 10:
                continue
            ia, ib = np.nonzero(np.abs(D_map - dab) < 1.0)
            for p, q in zip(ia, ib):
                cand = np.nonzero((np.abs(D_map[p] - dac) < 1.0) & (np.abs(D_map[q] - dbc) < 1.0))[0]
                for r in cand:
                    R, t = kabsch(X[[a, b, c]], self.pts[[p, q, r]])
                    j = self._assoc(X @ R.T + t, self.match_mm)
                    k = int((j >= 0).sum())
                    if best is None or k > best[0]:
                        best = (k, R, t)
            if best and best[0] >= max(6, int(0.7 * len(X))):
                break
        return best if best and best[0] >= self.min_matches else None

    def update(self, X):
        """X: Mx3 markers in the camera frame. Returns (ok, R, t, n_matched, rms)."""
        if len(X) < 3:
            self.lost += 1
            return False, self.R, self.t, 0, np.nan
        if len(self.pts) == 0:                     # first frame with enough markers defines the world
            if len(X) < self.MIN_SEED:
                self.lost += 1
                return False, self.R, self.t, 0, np.nan
            self.pts, self.cnt = X.copy(), np.ones(len(X))
            return True, self.R, self.t, len(X), 0.0
        R, t = self.R, self.t
        for tol in (self.match_mm * 3, self.match_mm, self.match_mm):
            j = self._assoc(X @ R.T + t, tol)
            m = j >= 0
            if m.sum() < self.min_matches:
                break
            R, t = kabsch(X[m], self.pts[j[m]])
        j = self._assoc(X @ R.T + t, self.match_mm); m = j >= 0
        if m.sum() < self.min_matches:
            reloc = self._from_distances(X)
            if reloc is None:
                self.lost += 1
                return False, self.R, self.t, int(m.sum()), np.nan
            _, R, t = reloc
            j = self._assoc(X @ R.T + t, self.match_mm); m = j >= 0
            R, t = kabsch(X[m], self.pts[j[m]])
        Xw = X @ R.T + t
        rms = float(np.sqrt(np.mean(np.sum((Xw[m] - self.pts[j[m]]) ** 2, axis=1))))
        # refine map: running average for matched, add unmatched (only when the pose is well supported)
        jm = j[m]
        self.pts[jm] = (self.pts[jm] * self.cnt[jm, None] + Xw[m]) / (self.cnt[jm, None] + 1)
        self.cnt[jm] += 1
        if m.sum() >= 5 and rms < 1.0:
            new = Xw[~m]
            if len(new):
                far = cKDTree(self.pts).query(new)[0] > 2 * self.match_mm
                self.pts = np.vstack([self.pts, new[far]]); self.cnt = np.r_[self.cnt, np.ones(far.sum())]
        self.R, self.t, self.lost = R, t, 0
        return True, R, t, int(m.sum()), rms


def view_angles(eye, center):
    """(elevation, azimuth) in degrees of a camera at `eye` looking at `center` (z up), as pyqtgraph's orbit view uses them."""
    d = np.asarray(eye, float) - np.asarray(center, float)
    return float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))), float(np.degrees(np.arctan2(d[1], d[0])))


def board_axes(n, previous=None):
    """Right-handed axes (columns) with z along the board normal `n`. Pass the previous x axis to keep the view from
    spinning about the normal when the plane estimate is refined."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    x = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0]) if previous is None else np.asarray(previous, float)
    x = x - (x @ n) * n
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(n, x), n]


def board_plane(pts, tol_mm=2.0, iters=500, min_inliers=8, seed=0):
    """RANSAC plane through the largest coplanar set of map markers (the marker board) -> (centroid, unit normal) or None."""
    pts = np.asarray(pts, float)
    if len(pts) < min_inliers:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((pts - s[0]) @ n) < tol_mm
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inliers:
        return None
    q = pts[best]
    c = q.mean(0)
    return c, np.linalg.svd(q - c, full_matrices=False)[2][2]
