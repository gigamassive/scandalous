# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan mesh -> CAD surfaces: regions fitted with exact primitives (plane, cylinder, cone, sphere), design intent
snapped, and a "snapped" mesh whose vertices lie on the fitted surfaces.

    model = fit_model(V, F)            # regions, primitives, intent
    model.report()                     # list of dicts, one per surface
    V2 = model.snapped()               # same faces, vertices moved onto their surfaces (sharp edges, exact shapes)

A region no primitive fits becomes a freeform B-spline patch (scandalous.cad.freeform) or keeps its scanned shape."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------- primitives

@dataclass
class Plane:
    n: np.ndarray           # unit normal (outward)
    d: float                # n . x = d

    kind = "plane"

    def dist(self, X):
        return X @ self.n - self.d

    def project(self, X):
        return X - self.dist(X)[:, None] * self.n

    def params(self):
        return {"normal": self.n.round(5).tolist(), "offset": round(float(self.d), 4)}


@dataclass
class Cylinder:
    c: np.ndarray           # a point on the axis
    a: np.ndarray           # unit axis
    r: float

    kind = "cylinder"

    def _radial(self, X):
        v = X - self.c
        h = v @ self.a
        q = v - h[:, None] * self.a
        return h, q, np.linalg.norm(q, axis=1)

    def dist(self, X):
        return self._radial(X)[2] - self.r

    def project(self, X):
        h, q, rr = self._radial(X)
        u = q / np.maximum(rr, 1e-9)[:, None]
        return self.c + h[:, None] * self.a + self.r * u

    def params(self):
        return {"axis_point": self.c.round(4).tolist(), "axis": self.a.round(5).tolist(), "radius": round(float(self.r), 4),
                "diameter": round(2 * float(self.r), 4)}


@dataclass
class Cone:
    apex: np.ndarray
    a: np.ndarray           # unit axis, from the apex into the cone's opening
    alpha: float            # half-angle, radians

    kind = "cone"

    def _radial(self, X):
        v = X - self.apex
        h = v @ self.a
        q = v - h[:, None] * self.a
        return h, q, np.linalg.norm(q, axis=1)

    def dist(self, X):
        h, _, rr = self._radial(X)
        return rr * np.cos(self.alpha) - h * np.sin(self.alpha)

    def project(self, X):
        """Along the axis: keep each point's radius and set its height on the cone (so unseen tips are rebuilt)."""
        h, q, rr = self._radial(X)
        return self.apex + (rr / np.tan(self.alpha))[:, None] * self.a + q

    def params(self):
        return {"apex": self.apex.round(4).tolist(), "axis": self.a.round(5).tolist(),
                "half_angle_deg": round(float(np.degrees(self.alpha)), 3)}


@dataclass
class Sphere:
    c: np.ndarray
    r: float

    kind = "sphere"

    def dist(self, X):
        return np.linalg.norm(X - self.c, axis=1) - self.r

    def project(self, X):
        v = X - self.c
        return self.c + self.r * v / np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]

    def params(self):
        return {"center": self.c.round(4).tolist(), "radius": round(float(self.r), 4)}


# ---------------------------------------------------------------- fitting

def fit_plane(X, w=None):
    w = np.ones(len(X)) if w is None else w
    c = (X * w[:, None]).sum(0) / w.sum()
    Q = (X - c) * np.sqrt(w)[:, None]
    n = np.linalg.svd(Q, full_matrices=False)[2][-1]
    return Plane(n, float(n @ c))


def _axis_from_normals(N):
    """Axis of a surface of revolution from its normals: they lie on a cone (or great circle) about the axis, so the
    axis is the normal of the plane through the normal vectors. -> (axis, mean n.axis)."""
    C = N - N.mean(0)
    a = np.linalg.svd(C, full_matrices=False)[2][-1]
    s = float(np.mean(N @ a))
    if s < 0:
        a, s = -a, -s
    return a, s


def _axis_point(X, N, a):
    """Least-squares point closest to all normal lines (they all cross the axis), pinned to the mean height."""
    M = np.eye(3)[None] - N[:, :, None] * N[:, None, :]
    A = M.sum(0) + np.outer(a, a) * len(X)
    b = np.einsum("nij,nj->i", M, X) + a * (X @ a).mean() * len(X)
    return np.linalg.solve(A, b)


def _unit(v):
    return v / np.linalg.norm(v)


def _angles(a):
    return np.array([np.arccos(np.clip(a[2], -1, 1)), np.arctan2(a[1], a[0])])


def _from_angles(t):
    return np.array([np.sin(t[0]) * np.cos(t[1]), np.sin(t[0]) * np.sin(t[1]), np.cos(t[0])])


def fit_cylinder(X, N, axis=None):
    a = axis if axis is not None else _axis_from_normals(N)[0]
    c = _axis_point(X, N, a)
    r = float(np.median(Cylinder(c, a, 0.0).dist(X)))
    if axis is not None:
        def res(p):
            return Cylinder(np.r_[p[:3]], a, p[3]).dist(X)
        p = least_squares(res, np.r_[c, r], loss="soft_l1", f_scale=0.1).x
        return Cylinder(p[:3], a, float(p[3]))

    def res(p):
        return Cylinder(p[:3], _from_angles(p[3:5]), p[5]).dist(X)
    p = least_squares(res, np.r_[c, _angles(a), r], loss="soft_l1", f_scale=0.1).x
    return Cylinder(p[:3], _from_angles(p[3:5]), float(p[5]))


def fit_cone(X, N, axis=None, alpha=None):
    """Cone through X (normals N). axis / alpha (radians) fix those parameters. None if it is not a cone."""
    a = _unit(np.asarray(axis, float)) if axis is not None else _axis_from_normals(N)[0]
    c = _axis_point(X, N, a)
    h = (X - c) @ a
    rr = np.linalg.norm((X - c) - h[:, None] * a, axis=1)
    k, r0 = np.polyfit(h, rr, 1)                      # r = r0 + k h along the axis
    if k < 0:
        a, k = -a, -k                                 # the axis points from the apex into the opening
    if k < 1e-3:
        return None
    apex = c - (r0 / k) * a                           # r = 0 there (flipping a flips h and k together)
    fixed_axis = axis is not None

    def unpack(p):
        ax = a if fixed_axis else _from_angles(p[3:5])
        al = alpha if alpha is not None else p[-1]
        return Cone(p[:3], ax, al)
    p0 = np.r_[apex] if fixed_axis else np.r_[apex, _angles(a)]
    if alpha is None:
        p0 = np.r_[p0, np.arctan(k)]
    p = least_squares(lambda p: unpack(p).dist(X), p0, loss="soft_l1", f_scale=0.1).x
    cone = unpack(p)
    if not (0.02 < cone.alpha < 1.5) or np.median((X - cone.apex) @ cone.a) <= 0:
        return None
    return cone


def fit_sphere(X):
    A = np.c_[2 * X, np.ones(len(X))]
    b = (X ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + c @ c, 1e-9)))
    p = least_squares(lambda p: Sphere(p[:3], p[3]).dist(X), np.r_[c, r], loss="soft_l1", f_scale=0.1).x
    return Sphere(p[:3], float(p[3]))


def _ransac_line(h, r, tol, iters=400, seed=0):
    """Robust line r = r0 + k h through 2D points. -> (k, r0, inlier mask)."""
    rng = np.random.default_rng(seed)
    bm = None
    n = len(h)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if abs(h[j] - h[i]) < 1e-6:
            continue
        k = (r[j] - r[i]) / (h[j] - h[i])
        r0 = r[i] - k * h[i]
        m = np.abs(r - (r0 + k * h)) * np.cos(np.arctan(k)) <= tol
        if bm is None or m.sum() > bm.sum():
            bm = m
    if bm is None or bm.sum() < 3:
        return None
    k, r0 = np.polyfit(h[bm], r[bm], 1)
    m = np.abs(r - (r0 + k * h)) * np.cos(np.arctan(k)) <= tol
    return k, r0, m


def fit_revolved(X, N, axes, tol=0.15, cone_min_deg=3.0):
    """Cylinder or cone by RANSAC, robust to many outliers (e.g. reflections floating inside a hole). For each
    candidate axis direction: the axis position from the points' centre across it (then from the normals' lines), then
    a robust line of radius against height. Refined on the inliers with the axis free. -> (surface, rms, inlier share)."""
    best = None
    for a in axes:
        a = _unit(np.asarray(a, float))
        if abs(a @ a) < 0.5:
            continue
        for centre in ("points", "normals"):
            if centre == "points":
                q = X - np.outer(X @ a, a)
                c = np.median(q, axis=0)
            else:
                c = _axis_point(X, N, a)
            for _ in range(2):        # re-centre on the wall points of the first pass
                h = (X - c) @ a
                rr = np.linalg.norm((X - c) - h[:, None] * a, axis=1)
                got = _ransac_line(h, rr, tol)
                if got is None:
                    break
                k, r0, m = got
                if m.sum() < 30:
                    break
                c = _axis_point(X[m], N[m], a) if centre == "normals" else c
            if got is None or m.sum() < 30:
                continue
            k, r0, m = got
            if abs(np.degrees(np.arctan(k))) < cone_min_deg:
                surf = Cylinder(c, a, float(np.median(rr[m])))
            else:
                ax = a if k > 0 else -a
                surf = Cone(c - (r0 / k) * a, ax, float(np.arctan(abs(k))))
            score = m.sum()
            if best is None or score > best[0]:
                best = (score, surf, m)
    if best is None:
        return None
    _, surf, m = best
    # refine with the axis free, on the inliers, then re-select inliers once
    for _ in range(2):
        try:
            if surf.kind == "cylinder":
                surf = fit_cylinder_from(surf, X[m])
            else:
                surf = fit_cone_from(surf, X[m])
        except Exception:
            break
        m = np.abs(surf.dist(X)) <= tol
    d = surf.dist(X[m])
    return surf, float(np.sqrt(np.mean(d ** 2))), float(m.mean())


def fit_cylinder_from(c0, X):
    def res(p):
        return Cylinder(p[:3], _from_angles(p[3:5]), p[5]).dist(X)
    p = least_squares(res, np.r_[c0.c, _angles(c0.a), c0.r], loss="soft_l1", f_scale=0.05).x
    return Cylinder(p[:3], _from_angles(p[3:5]), float(p[5]))


def fit_cone_from(c0, X):
    def res(p):
        return Cone(p[:3], _from_angles(p[3:5]), p[5]).dist(X)
    p = least_squares(res, np.r_[c0.apex, _angles(c0.a), c0.alpha], loss="soft_l1", f_scale=0.05).x
    return Cone(p[:3], _from_angles(p[3:5]), float(p[5]))


def fit_sphere_ransac(X, tol=0.15, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(X), 4, replace=False)
        try:
            A = np.c_[2 * X[idx], np.ones(4)]
            sol = np.linalg.solve(A, (X[idx] ** 2).sum(1))
        except np.linalg.LinAlgError:
            continue
        c = sol[:3]; r = np.sqrt(max(sol[3] + c @ c, 0))
        if not np.isfinite(r) or r <= 0:
            continue
        m = np.abs(np.linalg.norm(X - c, axis=1) - r) <= tol
        if best is None or m.sum() > best[0]:
            best = (m.sum(), m)
    if best is None or best[0] < 30:
        return None
    sph = fit_sphere(X[best[1]])
    m = np.abs(sph.dist(X)) <= tol
    return sph, float(np.sqrt(np.mean(sph.dist(X[m]) ** 2))), float(m.mean())


def trimmed_fit(fitter, X, N, rounds=3, keep_mm=0.15, min_share=0.3):
    """Fit, then refit on the points within max(keep_mm, 2.5 x the robust spread) of the surface, a few times.
    -> (surface, rms of the kept points) or None when the fit fails or keeps too few points."""
    m = np.ones(len(X), bool)
    surf = None
    for _ in range(rounds):
        try:
            got = fitter(X[m], N[m])
        except Exception:
            return None if surf is None else (surf, robust_rms(surf.dist(X[m])))
        if got is None:
            break
        surf = got
        d = np.abs(surf.dist(X))
        tol = max(keep_mm, 2.5 * 1.4826 * float(np.median(d)))
        m = d <= tol
        if m.mean() < min_share or m.sum() < 20:
            return None
    if surf is None:
        return None
    return surf, float(np.sqrt(np.mean(surf.dist(X[m]) ** 2)))


def robust_rms(d):
    d = np.abs(d)
    return float(np.sqrt(np.mean(np.minimum(d, 3 * np.median(d) + 1e-9) ** 2)))


# ---------------------------------------------------------------- mesh helpers

def face_normals(V, F):
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    return n / np.maximum(2 * area, 1e-12)[:, None], area


def face_adjacency(F):
    """(i, j) pairs of faces sharing an edge."""
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    fid = np.tile(np.arange(len(F)), 3)
    e.sort(1)
    key = e[:, 0].astype(np.int64) * (int(F.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k, f = key[o], fid[o]
    same = k[1:] == k[:-1]
    return np.c_[f[:-1][same], f[1:][same]]


def smooth_vertex_normals(V, F, rings=3):
    fn, area = face_normals(V, F)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn * area[:, None])
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1.0
    for _ in range(rings):
        vn = vn + A @ vn
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn


# ---------------------------------------------------------------- the model

@dataclass
class Region:
    faces: np.ndarray
    surface: object
    rms: float
    area: float
    snapped: dict = field(default_factory=dict)


class Model:
    def __init__(self, V, F, regions, labels):
        self.V, self.F, self.regions, self.labels = V, F, regions, labels

    def report(self):
        out = []
        for i, r in enumerate(self.regions):
            out.append({"id": i, "kind": r.surface.kind, "area_mm2": round(r.area, 1), "rms_mm": round(r.rms, 4),
                        **r.surface.params(), **({"snapped": r.snapped} if r.snapped else {})})
        return out

    def dimensions(self, min_area=50.0):
        """Measurements a designer would ask for: distances between opposite parallel planes, and for every cone and
        cylinder that ends in a plane, its depth from that plane and its diameter there."""
        out = []
        planes = [(i, r) for i, r in enumerate(self.regions) if r.surface.kind == "plane" and r.area >= min_area]
        for a in range(len(planes)):
            for b in range(a + 1, len(planes)):
                (i, ri), (j, rj) = planes[a], planes[b]
                if ri.surface.n @ rj.surface.n < -0.9995 and ri.surface.d + rj.surface.d > 0.5:
                    out.append({"what": "plane distance", "surfaces": [i, j],
                                "mm": round(float(ri.surface.d + rj.surface.d), 3)})
        for i, r in enumerate(self.regions):
            s = r.surface
            if s.kind not in ("cone", "cylinder"):
                continue
            base = s.apex if s.kind == "cone" else s.c
            best = None
            for j, rp in planes:
                if abs(rp.surface.n @ s.a) < 0.999:
                    continue
                h = float(-rp.surface.dist(base[None])[0]) * float(np.sign(rp.surface.n @ s.a))
                if h > 0 and (best is None or h < best[1]):
                    best = (j, h)
            if best is None:
                continue
            j, h = best
            item = {"what": f"{s.kind} at plane", "surfaces": [i, j]}
            if s.kind == "cone":
                item.update(depth_mm=round(h, 3), diameter_mm=round(2 * h * float(np.tan(s.alpha)), 3),
                            half_angle_deg=round(float(np.degrees(s.alpha)), 2))
            else:
                item.update(diameter_mm=round(2 * s.r, 3))
            out.append(item)
        return out

    def snapped(self, iters=8):
        """Vertices moved onto the surfaces of the faces around them; where two or three surfaces meet, alternating
        projections put the vertex on their intersection (an exact edge or corner). Unassigned faces' vertices stay."""
        V = self.V.copy()
        pairs = np.c_[self.F.ravel(), np.repeat(self.labels, 3)]
        pairs = np.unique(pairs[pairs[:, 1] >= 0], axis=0)
        first = np.searchsorted(pairs[:, 0], pairs[:, 0])
        rank = np.arange(len(pairs)) - first
        pairs, rank = pairs[rank < 3], rank[rank < 3]
        groups = [(pairs[rank == k, 0], pairs[rank == k, 1]) for k in range(3)]
        for _ in range(iters):
            for vi, li in groups:
                for r in np.unique(li):
                    m = vi[li == r]
                    V[m] = self.regions[r].surface.project(V[m])
        return V


def _grow_planes(V, F, fn, area, adj_list, flat_order, plane_angle, plane_tol, min_area):
    cos_t = np.cos(np.radians(plane_angle))
    C = V[F].mean(1)
    label = np.full(len(F), -1)
    planes = []
    for seed in flat_order:
        if label[seed] != -1:
            continue
        n, d = fn[seed], float(fn[seed] @ C[seed])
        members = [seed]
        label[seed] = -2
        q = deque([seed])
        next_refit = 32
        while q:
            f = q.popleft()
            for g in adj_list[f]:
                if label[g] != -1:
                    continue
                if fn[g] @ n >= cos_t and abs(C[g] @ n - d) <= plane_tol:
                    label[g] = -2
                    members.append(g)
                    q.append(g)
                    if len(members) >= next_refit:
                        pl = fit_plane(C[members], area[members])
                        if pl.n @ n < 0:
                            pl = Plane(-pl.n, -pl.d)
                        n, d = pl.n, pl.d
                        next_refit *= 2
        members = np.array(members)
        if area[members].sum() >= min_area:
            pl = fit_plane(C[members], area[members])
            if pl.n @ fn[members].mean(0) < 0:
                pl = Plane(-pl.n, -pl.d)
            label[members] = len(planes)
            planes.append(Region(members, pl, robust_rms(pl.dist(V[np.unique(F[members])])), float(area[members].sum())))
        else:
            label[members] = -3            # tried, not a plane
    label[label < 0] = -1
    return label, planes


def _perp_frame(n):
    """Two unit vectors completing n to an orthonormal frame."""
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _main_axes(regions):
    """An orthonormal frame from the largest planes: the biggest plane's normal, then the most perpendicular big one."""
    pl = sorted([r for r in regions if r.surface.kind == "plane"], key=lambda r: -r.area)
    if not pl:
        return np.eye(3)
    e1 = pl[0].surface.n
    e2 = None
    for r in pl[1:]:
        if abs(r.surface.n @ e1) < 0.2:
            e2 = _unit(r.surface.n - (r.surface.n @ e1) * e1)
            break
    if e2 is None:
        e2 = _unit(np.cross(e1, [1.0, 0, 0] if abs(e1[0]) < 0.9 else [0, 1.0, 0]))
    return np.stack([e1, e2, np.cross(e1, e2)])


def _snap_dir(v, E, snap_deg):
    cands = list(E) + [_unit(E[i] + s * E[j]) for i in range(3) for j in range(i + 1, 3) for s in (1, -1)]
    cands = np.array(cands + [-c for c in cands])
    best = cands[np.argmax(cands @ v)]
    return best if np.degrees(np.arccos(np.clip(best @ v, -1, 1))) <= snap_deg else None


class Samples:
    """Where a region's fit gets its data: the scan points that lie on the region's faces when the scan is given (the
    mesh fills unseen areas with guesses, e.g. pip bottoms, which must not bend the fit), else the mesh vertices."""

    def __init__(self, V, F, vn, fn, P=None, reach=0.3):
        self.V, self.F, self.vn = V, F, vn
        self.face_of = None
        if P is not None and len(P):
            from scipy.spatial import cKDTree
            P = np.asarray(P, float)
            C = V[F].mean(1)
            d, f = cKDTree(C).query(P, k=4, workers=-1)
            off = np.abs(np.einsum("nkj,nkj->nk", P[:, None, :] - C[f], fn[f]))      # distance to each face's plane
            best = np.argmin(np.where(d < 1.5, off, np.inf), axis=1)
            fi = f[np.arange(len(P)), best]
            ok = off[np.arange(len(P)), best] <= reach
            self.P, self.PN, self.face_of = P[ok], fn[fi[ok]], fi[ok]
            near = d[:, 0] < 1.5                            # any point near the region, however far off its mesh
            self.Pw, self.PNw, self.face_wide = P[near], fn[f[near, 0]], f[near, 0]

    def get(self, faces, min_points=30, wide=False):
        """wide: every scan point whose nearest face is in the region (for curved surfaces, whose mesh may be a guess
        where the laser saw little, e.g. a pip's bowl), to be trimmed by the fit itself."""
        if self.face_of is not None:
            if wide:
                m = np.isin(self.face_wide, faces)
                if m.sum() >= min_points:
                    return self.Pw[m], self.PNw[m]
            m = np.isin(self.face_of, faces)
            if m.sum() >= min_points:
                return self.P[m], self.PN[m]
        vi = np.unique(self.F[faces])
        return self.V[vi], self.vn[vi]


def fit_model(V, F, P=None, plane_angle=4.0, plane_tol=0.25, min_area=4.0, curved_tol=0.2, min_faces=40, min_inliers=0.3, snap_deg=2.0,
              log=print):
    """V, F: the scan's mesh; P: the scan points (optional, recommended) that the surfaces are fitted to."""
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    fn_raw, area = face_normals(V, F)
    vn = smooth_vertex_normals(V, F)
    fn = vn[F].mean(1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    adj = face_adjacency(F)
    order = np.argsort(np.r_[adj[:, 0], adj[:, 1]], kind="stable")
    src, dst = np.r_[adj[:, 0], adj[:, 1]][order], np.r_[adj[:, 1], adj[:, 0]][order]
    starts = np.searchsorted(src, np.arange(len(F) + 1))
    adj_list = [dst[starts[i]:starts[i + 1]] for i in range(len(F))]
    # flatness: how far a face's normal is from its neighbours' (smaller = flatter); seeds in flattest-first order
    dev = np.zeros(len(F)); cnt = np.zeros(len(F))
    dots = np.einsum("ij,ij->i", fn[adj[:, 0]], fn[adj[:, 1]])
    np.add.at(dev, adj[:, 0], 1 - dots); np.add.at(dev, adj[:, 1], 1 - dots)
    np.add.at(cnt, adj[:, 0], 1); np.add.at(cnt, adj[:, 1], 1)
    flat_order = np.argsort(dev / np.maximum(cnt, 1), kind="stable")
    # planes first: a face joins while its normal is within plane_angle of the region's plane and its centre within
    # plane_tol mm of it; planes smaller than min_area are discarded
    label, regions = _grow_planes(V, F, fn, area, adj_list, flat_order, plane_angle, plane_tol, min_area)
    samples = Samples(V, F, vn, fn, P)
    for r in regions:                      # refit the planes to the measured points
        X, _ = samples.get(r.faces)
        pl = fit_plane(X)
        r.surface = pl if pl.n @ r.surface.n > 0 else Plane(-pl.n, -pl.d)
        r.rms = robust_rms(r.surface.dist(X))
    log(f"planes: {len(regions)}")
    label, regions = _merge_coplanar(F, label, regions, samples)
    E = _main_axes(regions)
    part_size = float(np.linalg.norm(np.ptp(V, axis=0)))
    label, regions = _merge_facets(V, F, fn, area, adj, label, regions, samples, E, curved_tol, min_inliers, log,
                                   part_size=part_size)
    # curved pieces: connected components of what is left
    rest = np.nonzero(label < 0)[0]
    if len(rest):
        keep = (label[adj[:, 0]] < 0) & (label[adj[:, 1]] < 0)
        g = coo_matrix((np.ones(keep.sum()), (adj[keep, 0], adj[keep, 1])), shape=(len(F), len(F)))
        _, comp = connected_components(g, directed=False)
        for c in np.unique(comp[rest]):
            faces = rest[comp[rest] == c]
            if len(faces) < min_faces:
                continue
            X, N = samples.get(faces, wide=True)
            # drop points lying on the planes this piece borders (a hole's rim pulls in the face around it)
            fset = np.zeros(len(F), bool); fset[faces] = True
            nb = np.unique(np.r_[label[adj[fset[adj[:, 0]], 1]], label[adj[fset[adj[:, 1]], 0]]])
            for pl in nb[nb >= 0]:
                off = np.abs(regions[pl].surface.dist(X)) > 0.2
                X, N = X[off], N[off]
            if len(X) < 30:
                continue
            pl = fit_plane(X)
            if robust_rms(pl.dist(X)) <= plane_tol / 2:          # a flat piece the plane pass split up
                if pl.n @ N.mean(0) < 0:
                    pl = Plane(-pl.n, -pl.d)
                label[faces] = len(regions)
                regions.append(Region(faces, pl, robust_rms(pl.dist(X)), float(area[faces].sum())))
                continue
            best = _prefer_freeform(_fit_curved(X, N, E, curved_tol, min_inliers, part_size), X, N, curved_tol)
            if best is None:
                continue                     # fits nothing: left unassigned, keeps its scanned shape
            surf, rms, _ = best
            faces = _facing(surf, faces, V, F, fn)
            label[faces] = len(regions)
            regions.append(Region(faces, surf, rms, float(area[faces].sum())))
        label, regions = _absorb_facets(F, label, regions, samples, area, log)
        log(f"surfaces: {len(regions)} ({sum(r.surface.kind == 'plane' for r in regions)} planes)")
    # design intent: directions within snap_deg of the part's main axes (or the 45 degree diagonals between them)
    snap_intent(samples, regions, snap_deg)
    part_size = float(np.linalg.norm(np.ptp(V, axis=0)))
    keep = [i for i, r in enumerate(regions)
            if not (r.surface.kind in ("cylinder", "sphere") and r.surface.r > part_size / 2)]
    if len(keep) < len(regions):          # a refit with a snapped axis can turn a near-flat piece into a huge cylinder
        regions = [regions[i] for i in keep]
        label = np.full(len(F), -1)
        for i, r in enumerate(regions):
            label[r.faces] = i
    # the rounded band a mesher leaves at every crease joins a neighbour, so each edge in snapped() is the exact
    # intersection of two surfaces
    label = _absorb_bands(V, F, fn, regions, label, adj)
    return Model(V, F, regions, label)


def _fit_curved(X, N, E, curved_tol, min_inliers, part_size=np.inf):
    """Best cylinder/cone (or, clearly better, sphere) for points X, or None. Radii beyond 3x the piece or half the
    part are slightly bent flat areas, not real cylinders."""
    size = min(float(np.linalg.norm(np.ptp(X, axis=0))), part_size / 6)
    rev = fit_revolved(X, N, list(E) + [_axis_from_normals(N)[0]])
    if rev is not None and (
            (rev[0].kind == "cone" and not 3 <= np.degrees(rev[0].alpha) <= 80)
            or (rev[0].kind == "cylinder" and rev[0].r > 3 * size)):
        rev = None                   # nearly flat or degenerate: not a real cone/cylinder
    sph = fit_sphere_ransac(X)
    if sph is not None and sph[0].r > 3 * size:
        sph = None
    # a sphere has to fit clearly more of the points: partial views of holes fit spheres loosely
    best = rev if (sph is None or (rev is not None and rev[2] + 0.1 >= sph[2])) else sph
    if best is None or best[2] < min_inliers or best[1] > curved_tol:
        return None
    return best


def _fit_freeform(X, N, curved_tol, min_share=0.85):
    """A B-spline height-field patch for points no primitive fits, or None (see scandalous.cad.freeform)."""
    from scandalous.cad.freeform import fit_bspline
    got = fit_bspline(X, N)
    if got is None or got[1] > curved_tol or got[2] < min_share:
        return None
    return got


def _facing(surf, faces, V, F, fn, min_cos=0.8):
    """A freeform patch keeps only the faces that face like it: the bands where it meets walls belong to the walls."""
    if surf.kind != "bspline":
        return faces
    C = V[F[faces]].mean(1)
    return faces[np.einsum("ij,ij->i", fn[faces], surf.normal(C)) > min_cos]


def _prefer_freeform(prim, X, N, curved_tol):
    """The primitive fit, unless there is none or a freeform patch fits clearly (2x) better: a wave crest looks like a
    loose cylinder. A real cylinder, cone or sphere fits as well as any patch, to the scan noise."""
    ff = _fit_freeform(X, N, curved_tol)
    if ff is not None and (prim is None or ff[1] < 0.5 * prim[1]):
        return ff
    return prim


def _absorb_facets(F, label, regions, samples, area, log, tol=0.05, share=0.3, near=2.0):
    """Pieces of a freeform patch cut off from it by unassigned bands join it: small planes lying on it (flat spots of
    a wave), and curved pieces next to it that one refitted patch fits as well (a dome's steep rim, which fitted a
    sphere band)."""
    from scipy.spatial import cKDTree
    ff = [i for i, r in enumerate(regions) if r.surface.kind == "bspline"]
    if not ff:
        return label, regions
    drop = set()
    for i in sorted(ff, key=lambda k: -regions[k].area):
        if i in drop:
            continue
        Xi, Ni = samples.get(regions[i].faces, wide=True)
        tree = cKDTree(Xi[::max(len(Xi) // 20000, 1)])
        for j, r in enumerate(regions):
            if j == i or j in drop or r.surface.kind == "plane" or r.area > 2 * regions[i].area:
                continue
            Xj, Nj = samples.get(r.faces, wide=True)
            if tree.query(Xj[::max(len(Xj) // 2000, 1)], distance_upper_bound=near)[0].min() > near:
                continue
            got = _fit_freeform(np.vstack([Xi, Xj]), np.vstack([Ni, Nj]), curved_tol=max(1.5 * regions[i].rms, tol))
            if got is None:
                continue
            faces = np.concatenate([regions[i].faces, r.faces])
            regions[i] = Region(faces, got[0], got[1], float(area[faces].sum()))
            Xi, Ni = np.vstack([Xi, Xj]), np.vstack([Ni, Nj])
            tree = cKDTree(Xi[::max(len(Xi) // 20000, 1)])
            drop.add(j)
        s = regions[i].surface
        joined = []
        for j, r in enumerate(regions):
            if r.surface.kind != "plane" or j in drop or r.area > share * regions[i].area or r.surface.n @ s.n < 0.1:
                continue
            X, _ = samples.get(r.faces)
            if robust_rms(s.dist(X)) <= max(tol, 2 * r.rms):
                joined.append(j)
        if joined:
            faces = np.concatenate([regions[i].faces] + [regions[j].faces for j in joined])
            X, N = samples.get(faces, wide=True)
            got = _fit_freeform(X, N, 2 * max(regions[i].rms, tol))
            if got is not None:
                regions[i] = Region(faces, got[0], got[1], float(area[faces].sum()))
            else:
                regions[i] = Region(faces, s, regions[i].rms, float(area[faces].sum()))
            drop.update(joined)
    if not drop:
        return label, regions
    regions = [r for j, r in enumerate(regions) if j not in drop]
    label = np.full(len(F), -1)
    for k, r in enumerate(regions):
        label[r.faces] = k
    log(f"{len(drop)} flat facets joined freeform patches")
    return label, regions


def _merge_coplanar(F, label, regions, samples, deg=2.0, tol=0.25):
    """Plane pieces on the same plane (normal within `deg`, offset within `tol` mm) become one surface."""
    pl = [i for i, r in enumerate(regions) if r.surface.kind == "plane"]
    if len(pl) < 2:
        return label, regions
    n = np.array([regions[i].surface.n for i in pl]); d = np.array([regions[i].surface.d for i in pl])
    same = (n @ n.T > np.cos(np.radians(deg))) & (np.abs(d[:, None] - d[None]) < tol)
    _, comp = connected_components(coo_matrix(same.astype(float)), directed=False)
    if comp.max() + 1 == len(pl):
        return label, regions
    new = [r for r in regions if r.surface.kind != "plane"]
    for c in np.unique(comp):
        members = [pl[k] for k in np.nonzero(comp == c)[0]]
        faces = np.concatenate([regions[i].faces for i in members])
        if len(members) == 1:
            new.append(regions[members[0]])
            continue
        X, _ = samples.get(faces)
        p = fit_plane(X)
        big = max(members, key=lambda i: regions[i].area)
        if p.n @ regions[big].surface.n < 0:
            p = Plane(-p.n, -p.d)
        new.append(Region(faces, p, robust_rms(p.dist(X)), float(sum(regions[i].area for i in members))))
    new.sort(key=lambda r: (r.surface.kind != "plane", -r.area))
    label = np.full(len(F), -1)
    for i, r in enumerate(new):
        label[r.faces] = i
    return label, new


def _merge_facets(V, F, fn, area, adj, label, regions, samples, E, curved_tol, min_inliers, log, crease_deg=8.0,
                  part_size=np.inf):
    """Planes that meet without a crease are facets of one curved surface (a large-radius cylinder looks flat over a
    few degrees): group them, and where a cylinder, cone or sphere fits the group better than any one plane, it
    replaces them."""
    la, lb = label[adj[:, 0]], label[adj[:, 1]]
    m = (la >= 0) & (lb >= 0) & (la != lb)
    if not m.any():
        return label, regions
    smooth = np.einsum("ij,ij->i", fn[adj[m, 0]], fn[adj[m, 1]]) > np.cos(np.radians(crease_deg))
    pairs, counts = np.unique(np.sort(np.c_[la[m][smooth], lb[m][smooth]], axis=1), axis=0, return_counts=True)
    pairs = pairs[counts >= 3]
    if not len(pairs):
        return label, regions
    n = len(regions)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    replaced = {}
    for c in np.unique(comp):
        members = np.nonzero(comp == c)[0]
        if len(members) < 2:
            continue
        faces = np.concatenate([regions[i].faces for i in members])
        X, N = samples.get(faces, wide=True)
        if len(X) < 30:
            continue
        got = _fit_curved(X, N, E, curved_tol, min_inliers, part_size)
        if max(regions[i].area for i in members) <= max(100.0, 0.3 * float(area[faces].sum())):
            got = _prefer_freeform(got, X, N, curved_tol)    # never swallowing a large flat face
        if got is None:
            continue
        surf, rms, _ = got
        plane_rms = robust_rms(fit_plane(X).dist(X))
        if rms < 0.6 * plane_rms:
            faces = _facing(surf, faces, V, F, fn)
            replaced[c] = (members, Region(faces, surf, rms, float(area[faces].sum())))
    if not replaced:
        return label, regions
    drop = set(np.concatenate([m for m, _ in replaced.values()]).tolist())
    keep = [i for i in range(n) if i not in drop]
    new = [regions[i] for i in keep] + [r for _, r in replaced.values()]
    label = np.full(len(F), -1)
    for i, r in enumerate(new):
        label[r.faces] = i
    log(f"{len(drop)} flat facets merged into {len(replaced)} curved surfaces")
    return label, new


def snap_intent(samples, regions, snap_deg=2.0):
    """Snap directions onto the part's main axes / 45 degree diagonals, cone angles to whole degrees, refit the rest."""
    E = _main_axes(regions)
    for r in regions:
        s = r.surface
        X, N = samples.get(r.faces, wide=s.kind != "plane")
        if s.kind != "plane":
            keep = np.abs(s.dist(X)) <= 0.15
            X, N = X[keep], N[keep]
        if s.kind == "plane":
            t = _snap_dir(s.n, E, snap_deg)
            if t is not None:
                d = float(np.median(X @ t))
                r.snapped = {"normal": t.round(6).tolist(), "offset": round(d, 4),
                             "tilt_deg": round(float(np.degrees(np.arccos(np.clip(t @ s.n, -1, 1)))), 3)}
                r.surface = Plane(t, d)
        elif s.kind in ("cylinder", "cone"):
            t = _snap_dir(s.a, E, snap_deg)
            if t is None:
                continue
            if s.kind == "cylinder":
                c = fit_cylinder(X, N, axis=t)
                r.surface = c
                r.snapped = {"axis": t.round(6).tolist(), "radius": round(c.r, 4)}
            else:
                alpha = np.radians(round(np.degrees(s.alpha)))
                c = fit_cone(X, N, axis=t if t @ s.a > 0 else -t, alpha=alpha)
                if c is not None:
                    r.surface = c
                    r.snapped = {"axis": c.a.round(6).tolist(), "half_angle_deg": round(float(np.degrees(alpha)), 3),
                                 "apex": c.apex.round(4).tolist()}
        r.rms = robust_rms(r.surface.dist(X))


def _absorb_bands(V, F, fn, regions, label, adj, max_dist=0.6, rounds=30):
    """Faces between regions join the neighbouring surface they lie closest to (within max_dist mm)."""
    C = V[F].mean(1)
    label = label.copy()
    for _ in range(rounds):
        free = label < 0
        if not free.any():
            break
        a, b = adj[:, 0], adj[:, 1]
        e = np.r_[np.c_[a, b], np.c_[b, a]]
        e = e[free[e[:, 0]] & ~free[e[:, 1]]]
        if not len(e):
            break
        cand = np.c_[e[:, 0], label[e[:, 1]]]
        cand = np.unique(cand, axis=0)
        d = np.full(len(cand), np.inf)
        for r in np.unique(cand[:, 1]):
            m = cand[:, 1] == r
            s = regions[r].surface
            d[m] = np.abs(s.dist(C[cand[m, 0]]))
            if s.kind == "bspline":          # its extrapolated edge would otherwise pull in the walls it meets
                d[m] = np.where(np.einsum("ij,ij->i", fn[cand[m, 0]], s.normal(C[cand[m, 0]])) > 0.8, d[m], np.inf)
        o = np.lexsort((d, cand[:, 0]))
        cand, d = cand[o], d[o]
        first = np.r_[True, cand[1:, 0] != cand[:-1, 0]]
        cand, d = cand[first], d[first]
        ok = d <= max_dist
        if not ok.any():
            break
        label[cand[ok, 0]] = cand[ok, 1]
    return label
