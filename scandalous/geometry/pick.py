# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Point-picking helpers for the PointPickDialog.

Pure-NumPy functions so the picking maths can be tested without Qt or OpenGL.
"""
import numpy as np


def nearest_on_ray(ray_origin, ray_dir, points):
    """Index and perpendicular distance of the cloud point closest to a ray, taken as the whole line through its origin.
    ray_origin, ray_dir: (3,), the direction need not be unit length; points: (N, 3).
    -> (idx, dist), dist in the units of `points`; (-1, inf) when `points` is empty or badly shaped, or the direction is
    zero."""
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        return -1, float("inf")
    o = np.asarray(ray_origin, float).ravel()
    d = np.asarray(ray_dir, float).ravel()
    d_norm = np.linalg.norm(d)
    if d_norm < 1e-12:
        return -1, float("inf")
    d = d / d_norm
    v = pts - o                                   # (N, 3) vectors from origin to each point
    t = v @ d                                     # (N,) projections along ray
    closest = o + t[:, None] * d                  # (N, 3) foot-of-perpendicular per point
    perp = np.linalg.norm(pts - closest, axis=1)  # (N,) perpendicular distances
    idx = int(np.argmin(perp))
    return idx, float(perp[idx])


def unproject_ray(screen_x, screen_y, viewport_w, viewport_h, mvp_inv):
    """Ray (origin, unit direction) through a screen pixel.
    screen_x, screen_y: pixel column and row (top-left origin, y down); viewport_w, viewport_h: the viewport in pixels;
    mvp_inv: (4, 4) row-major inverse of the Model-View-Projection matrix, so that world_h = mvp_inv @ clip_h.
    -> (origin (3,) on the near clip plane, in world space; unit direction (3,) towards the far clip plane). A matrix
    that cannot place the pixel gives direction (0, 0, 1)."""
    M = np.asarray(mvp_inv, float).reshape(4, 4)
    W = max(int(viewport_w), 1)
    H = max(int(viewport_h), 1)
    ndcX = 2.0 * screen_x / W - 1.0
    ndcY = 1.0 - 2.0 * screen_y / H

    def _unmap(ndcZ):
        v = M @ np.array([ndcX, ndcY, ndcZ, 1.0])
        w = v[3]
        if abs(w) < 1e-12:
            return None
        return v[:3] / w

    near = _unmap(-1.0)
    far = _unmap(1.0)
    if near is None or far is None:
        return np.zeros(3), np.array([0.0, 0.0, 1.0])
    d = far - near
    n = np.linalg.norm(d)
    if n < 1e-9:
        return near, np.array([0.0, 0.0, 1.0])
    return near, d / n


def ray_mesh(ray_origin, ray_dir, V, F):
    """Where a ray first meets a triangle mesh.

    Returns (face index, u, v) with the hit at ``V[F[i,0]]*(1-u-v) + V[F[i,1]]*u + V[F[i,2]]*v``, or None when the
    ray misses. The barycentric form lets the caller place the hit on the same mesh in another frame.
    """
    V, F = np.asarray(V, float), np.asarray(F)
    if V.ndim != 2 or F.ndim != 2 or len(F) == 0:
        return None
    o, d = np.asarray(ray_origin, float).ravel(), np.asarray(ray_dir, float).ravel()
    a = V[F[:, 0]]
    e1, e2 = V[F[:, 1]] - a, V[F[:, 2]] - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = 1.0 / np.where(ok, det, 1.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    if not hit.any():
        return None
    i = int(np.flatnonzero(hit)[np.argmin(t[hit])])
    return i, float(u[i]), float(v[i])


def project(points, mvp, viewport_w, viewport_h):
    """World points -> screen pixels (top-left origin, y down), the inverse of unproject_ray.

    mvp : (4, 4) row-major Model-View-Projection matrix. Returns (xy (N, 2), in_front (N,) bool); a point behind
    the camera has in_front False and its xy means nothing.
    """
    P = np.atleast_2d(np.asarray(points, float))
    H = np.c_[P, np.ones(len(P))] @ np.asarray(mvp, float).reshape(4, 4).T
    front = H[:, 3] > 1e-9
    w = np.where(front, H[:, 3], 1.0)
    return np.c_[(H[:, 0] / w + 1) / 2 * viewport_w, (1 - H[:, 1] / w) / 2 * viewport_h], front


class Surface:
    """A mesh many rays are cast at, as the pointer and a brush stroke do: `hit(origin, dir)` is ray_mesh, but tests
    only the triangles near the ray. A full search of a million triangles takes a tenth of a second or more, too slow
    to run for every ray of a brush stroke over a large scan.

    Triangle centres are kept in a k-d tree; the ray is walked through the mesh's box in steps of the usual triangle
    size and the triangles centred near each step are tested exactly. The few triangles much larger than usual are
    always tested. `near(points, r)` gives the vertices within r of any of the points: what a brush covers."""

    def __init__(self, V, F):
        from scipy.spatial import cKDTree
        self.V, self.F = np.asarray(V, float), np.asarray(F)
        self.lo, self.hi = (self.V.min(0), self.V.max(0)) if len(self.V) else (np.zeros(3), np.zeros(3))
        if len(self.F):
            T = self.V[self.F]
            centres = T.mean(1)
            size = np.linalg.norm(T - centres[:, None], axis=2).max(1)      # how far a triangle reaches from its centre
            self.step = max(float(np.percentile(size, 99.9)), 1e-6)
            self.large = np.flatnonzero(size > self.step)
            self.tree = cKDTree(centres)
        else:
            self.step, self.large, self.tree = 1.0, np.zeros(0, np.int64), None
        self._vtree = None

    def point(self, h):
        i, u, v = h
        a, b, c = self.V[self.F[i]]
        return a * (1 - u - v) + b * u + c * v

    def _span(self, o, d):
        """The stretch of the ray inside the mesh's box (grown by a step): (t0, t1), or None when it misses the box."""
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (self.lo - self.step - o) / d, (self.hi + self.step - o) / d
        flat = np.abs(d) < 1e-12
        if np.any(flat & ((o < self.lo - self.step) | (o > self.hi + self.step))):
            return None
        t0 = np.where(flat, -np.inf, np.minimum(a, b)).max()
        t1 = np.where(flat, np.inf, np.maximum(a, b)).min()
        return (max(t0, 0.0), t1) if t1 >= max(t0, 0.0) else None

    def hit(self, origin, direction):
        """-> (face index, u, v) as ray_mesh gives, or None off the mesh."""
        if self.tree is None:
            return None
        o, d = np.asarray(origin, float).ravel(), np.asarray(direction, float).ravel()
        d = d / max(np.linalg.norm(d), 1e-12)
        span = self._span(o, d)
        if span is None:
            return None
        t = np.arange(span[0], span[1] + self.step, self.step)
        # a triangle the ray crosses has its centre within `step` of the crossing, which is within step / 2 of a sample
        near = self.tree.query_ball_point(o + t[:, None] * d, 1.5 * self.step, return_sorted=False)
        ids = np.unique(np.concatenate([np.asarray(n, np.int64) for n in near] + [self.large]))
        if not len(ids):
            return None
        h = ray_mesh(o, d, self.V, self.F[ids])
        return None if h is None else (int(ids[h[0]]), h[1], h[2])

    def near(self, points, r):
        """Indices of the vertices within r of any of `points` (n, 3)."""
        from scipy.spatial import cKDTree
        points = np.asarray(points, float).reshape(-1, 3)
        if not len(points) or not len(self.V):
            return np.zeros(0, np.int64)
        if self._vtree is None:
            self._vtree = cKDTree(self.V)
        got = self._vtree.query_ball_point(points, r, return_sorted=False)
        return np.unique(np.concatenate([np.asarray(g, np.int64) for g in got]))


def refine(V, F, edge, most=400_000):
    """The same surface in triangles with no edge longer than `edge`: each longer triangle is split into four at its
    edge midpoints until none is left (or `most` triangles are reached). A CAD model's flat faces are a few large
    triangles, with no points inside them for a brush to shade. -> (V, F)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    while len(F) and len(F) < most:
        T = V[F]
        long = np.linalg.norm(T - T[:, [1, 2, 0]], axis=2).max(1) > edge
        if not long.any():
            break
        f = F[long]
        pairs = np.sort(np.stack([f, f[:, [1, 2, 0]]], 2).reshape(-1, 2), axis=1)   # each triangle's edges ab, bc, ca
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)                   # a shared edge gets one midpoint
        m = (len(V) + inv.reshape(-1)).reshape(-1, 3)
        V = np.vstack([V, V[uniq].mean(1)])
        a, b, c = f.T
        ab, bc, ca = m.T
        F = np.vstack([F[~long], np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return V, F
