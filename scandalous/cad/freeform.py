# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Freeform surfaces: a smoothed cubic B-spline height field over a local plane, for regions no plane, cylinder, cone or
sphere fits (an egg, a wave top, organic shapes).

    surf, rms, share = fit_bspline(X, N)       # None when the region is not a height field or fits badly

The surface is z(u, v) in a frame (e1, e2, n) whose n is the region's mean outward normal, fitted by penalised least
squares with robust reweighting so stray points do not bend it. It converts exactly to an OpenCascade
Geom_BSplineSurface with (u, v) in millimetres (scandalous.cad.step.bspline_face)."""
import numpy as np
from scipy.interpolate import NdBSpline
from scipy.sparse import csr_matrix, diags, identity, kron
from scipy.sparse.linalg import spsolve

K = 3


def _clamped_knots(lo, hi, spacing):
    n = max(int(np.ceil((hi - lo) / spacing)), 1)
    inner = np.linspace(lo, hi, n + 1)
    return np.r_[[lo] * K, inner, [hi] * K]


def _second_diff(n):
    return diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))


class BSplineSurface:
    kind = "bspline"

    def __init__(self, origin, e1, e2, n, tu, tv, C):
        self.o = np.asarray(origin, float)
        self.e1, self.e2, self.n = (np.asarray(x, float) for x in (e1, e2, n))
        self.tu, self.tv, self.C = np.asarray(tu, float), np.asarray(tv, float), np.asarray(C, float)
        self._spl = NdBSpline((self.tu, self.tv), self.C, K, extrapolate=True)

    @property
    def domain(self):
        return (self.tu[K], self.tu[-K - 1]), (self.tv[K], self.tv[-K - 1])

    def _local(self, X):
        Y = np.asarray(X, float) - self.o
        return Y @ self.e1, Y @ self.e2, Y @ self.n

    def height(self, u, v, d=(0, 0)):
        return self._spl(np.c_[u, v], nu=d)

    def _foot(self, X, iters=5):
        """Closest surface point of each X (Gauss-Newton on the parameters, kept inside the domain)."""
        u0, v0, w = self._local(X)
        (ua, ub), (va, vb) = self.domain
        u, v = np.clip(u0, ua, ub), np.clip(v0, va, vb)
        for _ in range(iters):
            s, su, sv = self.height(u, v), self.height(u, v, (1, 0)), self.height(u, v, (0, 1))
            d0, d1, d2 = u0 - u, v0 - v, w - s
            a11, a12, a22 = 1 + su * su, su * sv, 1 + sv * sv
            b1, b2 = d0 + su * d2, d1 + sv * d2
            det = a11 * a22 - a12 * a12
            u = np.clip(u + (a22 * b1 - a12 * b2) / det, ua, ub)
            v = np.clip(v + (a11 * b2 - a12 * b1) / det, va, vb)
        s, su, sv = self.height(u, v), self.height(u, v, (1, 0)), self.height(u, v, (0, 1))
        m = np.c_[-su, -sv, np.ones_like(su)]
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        return np.c_[u, v, s], np.c_[u0, v0, w], m

    def normal(self, X):
        """Outward unit normal of the surface at each point's closest surface point."""
        _, _, m = self._foot(X)
        return m[:, :1] * self.e1 + m[:, 1:2] * self.e2 + m[:, 2:3] * self.n

    def _world(self, L):
        return self.o + L[:, :1] * self.e1 + L[:, 1:2] * self.e2 + L[:, 2:3] * self.n

    def dist(self, X):
        """Signed distance, positive on the outside (the side n points to)."""
        if len(X) == 0:
            return np.zeros(0)
        Q, P, m = self._foot(X)
        return np.einsum("ij,ij->i", P - Q, m)

    def project(self, X):
        if len(X) == 0:
            return np.asarray(X, float).reshape(0, 3)
        Q, _, _ = self._foot(X)
        return self._world(Q)

    def poles(self):
        """World-space control points (nu, nv, 3): Greville abscissae in u and v, coefficients as heights."""
        gu = np.array([self.tu[i + 1:i + K + 1].mean() for i in range(self.C.shape[0])])
        gv = np.array([self.tv[j + 1:j + K + 1].mean() for j in range(self.C.shape[1])])
        U, Vv = np.meshgrid(gu, gv, indexing="ij")
        L = np.c_[U.ravel(), Vv.ravel(), self.C.ravel()]
        return self._world(L).reshape(self.C.shape + (3,))

    def params(self):
        (ua, ub), (va, vb) = self.domain
        return {"origin": self.o.round(4).tolist(), "normal": self.n.round(6).tolist(),
                "u_axis": self.e1.round(6).tolist(), "domain_mm": [[round(float(ua), 3), round(float(ub), 3)], [round(float(va), 3), round(float(vb), 3)]],
                "control_points": list(self.C.shape), "knot_spacing_mm": round(float(self.tu[K + 1] - self.tu[K]), 3)}


def fit_bspline(X, N, spacing=None, smooth=0.002, rounds=4, min_points=200, max_points=200_000, steep=0.1,
                min_height_field=0.9, seed=0):
    """Fit a height-field B-spline to points X with outward normals N.
    -> (BSplineSurface, rms of the kept points, share of points kept) or None.
    spacing: knot spacing in mm (default: the region's size / 40, within 1..4 mm; fine enough for a dome's steep rim). smooth: penalty weight per point.
    A region whose normals do not mostly face one way (closed or folded shapes) is not a height field: None."""
    X = np.asarray(X, float); N = np.asarray(N, float)
    if len(X) < min_points:
        return None
    if len(X) > max_points:
        k = np.random.default_rng(seed).choice(len(X), max_points, replace=False)
        X, N = X[k], N[k]
    n = N.mean(0)
    if np.linalg.norm(n) < 0.3:
        return None
    n /= np.linalg.norm(n)
    facing = N @ n > steep
    if facing.mean() < min_height_field:
        return None
    X = X[facing]
    from scandalous.cad.surfaces import _perp_frame
    e1, e2 = _perp_frame(n)
    o = X.mean(0)
    Y = X - o
    u, v, w = Y @ e1, Y @ e2, Y @ n
    ext = max(np.ptp(u), np.ptp(v))
    if ext < 3.0:
        return None
    if spacing is None:
        spacing = float(np.clip(ext / 40, 1.0, 4.0))
    tu = _clamped_knots(u.min() - spacing, u.max() + spacing, spacing)
    tv = _clamped_knots(v.min() - spacing, v.max() + spacing, spacing)
    nu, nv = len(tu) - K - 1, len(tv) - K - 1
    B = NdBSpline.design_matrix(np.c_[u, v], (tu, tv), K)
    B = csr_matrix((B.data, B.indices, B.indptr), shape=(len(u), nu * nv))    # scipy trims unused trailing columns
    Du, Dv = _second_diff(nu), _second_diff(nv)
    P = kron(Du.T @ Du, identity(nv)) + kron(identity(nu), Dv.T @ Dv) + 1e-8 * identity(nu * nv)
    lam = smooth * len(u) / (nu * nv)
    keep = np.ones(len(u), bool)
    for _ in range(rounds):
        Bk = B[keep]
        c = spsolve((Bk.T @ Bk + lam * P).tocsc(), Bk.T @ w[keep])
        surf = BSplineSurface(o, e1, e2, n, tu, tv, c.reshape(nu, nv))
        d = surf.dist(X)                     # along the surface normal: steep sides are not penalised
        sig = 1.4826 * np.median(np.abs(d[keep] - np.median(d[keep])))
        new = np.abs(d) <= max(3 * sig, 0.1)
        if (new == keep).all():
            break
        keep = new
    d = surf.dist(X[keep])
    return surf, float(np.sqrt(np.mean(d ** 2))), float(keep.mean() * facing.mean())
