# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laser fan model: all planes of a fan contain one axis (point p0, direction u) and are spaced by a fixed angle.

plane j: normal n(phi_j) = cos(phi_j) e1 + sin(phi_j) e2  (e1, e2 orthonormal, both perpendicular to u),
         n . X = n . p0,   phi_j = phi0 + j * dphi.
"""
import numpy as np


class Fan:
    def __init__(self, u, p0, e1, e2, phi0, dphi, jmin=-100, jmax=100):
        self.u, self.p0, self.e1, self.e2, self.phi0, self.dphi = u, p0, e1, e2, phi0, dphi
        self.jmin, self.jmax = int(jmin), int(jmax)   # physically present planes

    @classmethod
    def fit(cls, planes):
        """planes: list of (n, d). Returns Fan and per-plane residuals."""
        N = np.array([n for n, _ in planes]); D = np.array([d for _, d in planes])
        u = np.linalg.svd(N)[2][2]                         # direction perpendicular to all normals
        # p0 perpendicular to u with n_j . p0 = d_j
        A = np.vstack([N, u]); b = np.r_[D, 0.0]
        p0 = np.linalg.lstsq(A, b, rcond=None)[0]
        e1 = N[0] - (N[0] @ u) * u; e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        phis = np.unwrap(np.arctan2(N @ e2, N @ e1))
        order = np.argsort(phis); phis = phis[order]
        steps = np.diff(phis)
        dphi = np.median(steps) if len(steps) else 0.05
        idx = np.round((phis - phis[0]) / dphi)
        k, c = np.polyfit(idx, phis, 1)                   # phi = c + k * j
        fan = cls(u, p0, e1, e2, c, k)
        return fan, phis - (c + k * idx), idx

    def angle_of(self, X):
        """Angle of the plane through the axis and each point X (N,3)."""
        V = X - self.p0
        V = V - np.outer(V @ self.u, self.u)
        # plane normal is perpendicular to both u and V: n = u x V (normalised)
        n = np.cross(self.u, V)
        return np.arctan2(n @ self.e2, n @ self.e1)

    def index_residual(self, X):
        """Nearest plane index and the distance (mm) of each point to that plane."""
        phi = self.angle_of(X)
        j = np.round(_wrap(phi - self.phi0) / self.dphi)
        # handle normal sign ambiguity (n and -n describe the same plane)
        phi2 = phi + np.pi
        j2 = np.round(_wrap(phi2 - self.phi0) / self.dphi)
        r1 = np.abs(_wrap(phi - (self.phi0 + j * self.dphi))); r2 = np.abs(_wrap(phi2 - (self.phi0 + j2 * self.dphi)))
        use2 = r2 < r1
        j = np.where(use2, j2, j); r = np.where(use2, r2, r1)
        dist = r * np.linalg.norm(np.cross(X - self.p0, self.u), axis=1)
        j = j.astype(int)
        dist = np.where((j < self.jmin) | (j > self.jmax), np.inf, dist)
        return j, dist

    def to_json(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in self.__dict__.items()}

    @classmethod
    def from_json(cls, d):
        return cls(*(np.array(d[k]) if k in ("u", "p0", "e1", "e2") else d[k] for k in ("u", "p0", "e1", "e2", "phi0", "dphi")),
                   d.get("jmin", -100), d.get("jmax", 100))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
