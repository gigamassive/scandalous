# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laser stripes -> surface by weighted fusion into an oriented-point voxel field (the vendor's method, notes §1.1-1.4).

Each pair of consecutive points on one frame's laser stripe is a short segment. Every voxel near it takes the segment's
closest point c and normal n with weight w = exp(-d^2 / sigma^2) * (1 + s.n) / 2 (d = |c - voxel centre|, s = unit
direction to the scanner), so a stripe seen head-on counts fully and one seen at a grazing angle hardly at all. Voxels
seen by fewer than `min_frames` frames or with weight below `min_weight` get no value, nor do those the scanner looked
through (see_through); marching cubes runs on the rest. Holes stay open: close_mesh() closes the surface with Poisson
and puts every vertex the scan saw back onto the fused surface."""
import os

import numpy as np
import numpy as _np

from scandalous import gpu
from scandalous.geometry.mesh import estimate_normals, largest_components, marching_cubes, poisson_surface, safe_voxel, weld

MAX_SEGMENT = 1.2      # mm: consecutive stripe points farther apart than this are not joined (median spacing ~0.4)


def stripe_segments(P, frames, max_len=MAX_SEGMENT):
    """Index pairs (i, i+1) of consecutive points of one frame, closer than max_len. Points keep stripe order through
    capture and cleanup (masks only), so neighbours in the array are neighbours on the stripe unless the gap says not."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.zeros((0, 2), np.int64)
    i = np.nonzero((np.asarray(frames)[1:] == np.asarray(frames)[:-1])
                   & (np.linalg.norm(np.diff(P, axis=0), axis=1) <= max_len))[0]
    return np.c_[i, i + 1]


def _offsets(radius):
    k = int(np.ceil(radius))
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return g[np.linalg.norm(g, axis=1) <= radius + 0.87]


def _reached(seg, offs, P, O, N, lo, voxel, S, sig2):
    """Every (segment, voxel) pair where the voxel is within S of the segment and between its end planes:
    (index into seg, voxel ijk, weight w, normal n, offset v from the voxel centre to the segment's closest point)."""
    np = gpu.cupy() if hasattr(P, "get") else _np                  # the arrays' own module: this runs on either
    seg, offs, lo = np.asarray(seg), np.asarray(offs), np.asarray(lo)
    ia, ib = seg[:, 0], seg[:, 1]
    A, B = P[ia], P[ib]
    mid = np.floor(((A + B) / 2 - lo) / voxel).astype(np.int64)
    # First a cheap test of every (segment, voxel of the ball) pair, as two matrix products and no per-pair vectors:
    # with m = the middle voxel's centre - A and o = the ball's offsets in mm, (C - A).AB = m.AB + o.AB and
    # |C - A|^2 = m.m + 2 o.m + o.o. It lets through a hair more than belongs (eps); the exact test below decides.
    eps = 1e-9
    AB, m, o = B - A, lo + (mid + 0.5) * voxel - A, offs * float(voxel)
    L2 = np.einsum("ij,ij->i", AB, AB)[:, None]
    along = np.einsum("ij,ij->i", m, AB)[:, None] + AB @ o.T
    far2 = np.einsum("ij,ij->i", m, m)[:, None] + 2 * (m @ o.T) + np.einsum("ij,ij->i", o, o)[None]
    near = np.where(L2 > 0, (along >= -eps) & (along < L2 + eps) & (far2 - along * along / np.maximum(L2, 1e-12) <= S * S + eps),
                    far2 <= S * S + eps)
    sid, oi = np.nonzero(near)
    vox = mid[sid] + offs[oi]
    C = lo + (vox + 0.5) * voxel
    AB = AB[sid]; L2 = np.einsum("ij,ij->i", AB, AB)
    t = np.where(L2 > 0, np.einsum("ij,ij->i", C - A[sid], AB) / np.maximum(L2, 1e-12), 0.0)
    # between the planes at A and B (half-open, so a voxel past a shared end point counts once)
    inside = np.where(L2 > 0, (t >= 0) & (t < 1), True)
    t = np.clip(t, 0, 1)
    Q = A[sid] + t[:, None] * AB
    v = Q - C
    d2 = np.einsum("ij,ij->i", v, v)
    keep = inside & (d2 <= S * S)
    sid, t, v, d2, vox = sid[keep], t[keep], v[keep], d2[keep], vox[keep]
    n = (1 - t)[:, None] * N[ia[sid]] + t[:, None] * N[ib[sid]]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    s = O[ia[sid]] - (C[keep] + v)              # towards the scanner from the closest point
    s /= np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)
    w = np.exp(-d2 / sig2) * np.clip(1 + np.einsum("ij,ij->i", s, n), 0, 2) / 2
    return sid, vox, w, n, v


def _fuse_piece(seg, ball, P, O, frames, N, lo, voxel, S, sig2, strides):
    """What the segments of some whole frames add to the voxels they reach: (voxel keys, sums per voxel) or None.
    Sums per voxel: w n (3), w v (3), w, count, distinct frames. `ball` is the radius in voxels each segment needs
    around its middle voxel: a voxel within S of a segment is within S + length / 2 of its middle, so segments are
    taken in groups of equal ball and a short one (most are a third of MAX_SEGMENT) tests few voxels."""
    np = gpu.cupy() if hasattr(P, "get") else _np                  # the arrays' own module: this runs on either
    got = []
    for b in _np.unique(ball):
        m = ball == b
        sid, vox, w, n, v = _reached(seg[m], _offsets(b), P, O, N, lo, voxel, S, sig2)
        if len(sid):
            got.append((frames[np.asarray(seg[m, 0])][sid], vox, w, n, v))
    if not got:
        return None
    fr, vox, w, n, v = (np.concatenate(x) for x in zip(*got))
    key = vox @ np.asarray(strides)
    u, inv = np.unique(key, return_inverse=True)
    acc = np.zeros((len(u), 9))
    fk = np.unique(inv * 1_000_003 + fr.astype(np.int64) % 1_000_003) // 1_000_003   # distinct frames
    acc[:, 8] = np.bincount(fk, None, len(u))
    for j in range(3):
        acc[:, j] = np.bincount(inv, w * n[:, j], len(u))
        acc[:, 3 + j] = np.bincount(inv, w * v[:, j], len(u))
    acc[:, 6] = np.bincount(inv, w, len(u))
    acc[:, 7] = np.bincount(inv, None, len(u))
    return gpu.cpu(u), gpu.cpu(acc)


FOLD_ROWS = 4_000_000   # voxel rows of finished pieces held before they are summed into the field so far


def _ahead(pool, fn, jobs, ahead):
    """fn(job) for each job in order, on the pool, with at most `ahead` jobs started and not yet taken."""
    import collections
    waiting, jobs = collections.deque(), iter(jobs)
    for j in jobs:
        waiting.append(pool.submit(fn, j))
        if len(waiting) >= ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def _fold(parts):
    """Sum the pieces' voxels into one field: (voxel keys, sums per voxel), or (None, None) when there is nothing.

    A scan passes over a voxel many times, so the pieces together hold many times the rows of the field. To bound the
    memory of the build they are summed in as they arrive, a few million rows at a time."""
    u, tot, keys, accs, rows = None, None, [], [], 0

    def fold():
        nonlocal u, tot, keys, accs, rows
        k = np.concatenate(keys + ([u] if u is not None else []))
        a = np.concatenate(accs + ([tot] if tot is not None else []))
        keys, accs, rows = [], [], 0
        u, inv = np.unique(k, return_inverse=True)
        del k
        tot = np.zeros((len(u), a.shape[1]))
        for j in range(a.shape[1]):
            tot[:, j] = np.bincount(inv, a[:, j], len(u))

    for p in parts:
        if p is None:
            continue
        keys.append(p[0]); accs.append(p[1]); rows += len(p[0])
        if rows >= max(FOLD_ROWS, len(u) if u is not None else 0):
            fold()
    if keys:
        fold()
    return u, tot


def fuse(P, O, frames, N=None, voxel=0.2, support=2.5, sigma=1.0, min_frames=2, min_weight=0.5,
         carve=8.0, carve_margin=4.0, carve_cell=3.0, carve_ratio=3.0, normal_radius=1.0, chunk=20_000, workers=None):
    """-> dict(key (M,) linear voxel index, sdf (M,), normal (M,3), weight (M,), count (M,), lo (3,), shape, voxel).

    P, O: points and the scanner position that saw each; frames: frame id per point (stripe order kept).
    support, sigma: in units of r = max(0.2, voxel) (vendor: N=3 -> sigma r, support ~2.5 r).
    workers: threads for the fusing (None: the GPU when there is one, else up to 8 threads; 1: one thread, no GPU)."""
    P = np.asarray(P, float); O = np.asarray(O, float); frames = np.asarray(frames)
    if N is None:
        N, _ = estimate_normals(P, O, 16, radius=normal_radius)
    r = max(0.2, voxel)
    S, sig2 = support * r, (sigma * r) ** 2
    seg = stripe_segments(P, frames)
    lone = np.setdiff1d(np.arange(len(P)), seg.ravel())        # points with no stripe neighbour: zero-length segments
    seg = np.r_[seg, np.c_[lone, lone]]
    lo = P.min(0) - S - 2 * voxel
    shape = tuple(np.ceil((P.max(0) + S + 2 * voxel - lo) / voxel).astype(np.int64) + 1)
    strides = np.array([shape[1] * shape[2], shape[2], 1], np.int64)
    # The work is cut into pieces of whole frames, about `chunk` segments each, so the count of distinct frames per
    # voxel adds up across pieces. The pieces run on several cores: numpy releases the interpreter for the heavy steps.
    seg = seg[np.argsort(frames[seg[:, 0]], kind="stable")]
    length = np.linalg.norm(P[seg[:, 1]] - P[seg[:, 0]], axis=1)
    ball = np.ceil((S + length / 2) / voxel * 2) / 2                           # in voxels, in steps of half a voxel
    first = np.r_[0, np.nonzero(np.diff(frames[seg[:, 0]]))[0] + 1, len(seg)]  # where each frame's segments start
    cuts = [0]
    for f in first[1:]:
        if f - cuts[-1] >= chunk or f == len(seg):
            cuts.append(int(f))
    jobs = [(seg[a:b], ball[a:b]) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    cp = gpu.cupy() if workers != 1 else None
    if cp is not None:                                            # on the GPU: one piece after another, no threads
        try:
            dev = (cp.asarray(P), cp.asarray(O), cp.asarray(frames), cp.asarray(N), lo, voxel, S, sig2, strides)
            parts = [_fuse_piece(*j, *dev) for j in jobs]
            del dev
        except Exception:                                         # a full device, say: the threads do it
            cp = None
        gpu.free()
    args = (P, O, frames, N, lo, voxel, S, sig2, strides)
    if cp is not None:
        u, tot = _fold(parts)
        del parts
    elif len(jobs) > 1 and workers != 1:
        from concurrent.futures import ThreadPoolExecutor
        n = workers or min(8, os.cpu_count() or 1)
        with ThreadPoolExecutor(n) as pool:                       # a few pieces ahead of the summing, never all of them
            u, tot = _fold(_ahead(pool, lambda j: _fuse_piece(*j, *args), jobs, 2 * n))
    else:
        u, tot = _fold(_fuse_piece(*j, *args) for j in jobs)
    if u is None:
        return None
    ok = (tot[:, 8] >= min_frames) & (tot[:, 6] >= max(min_weight, 1e-6))
    u, tot = u[ok], tot[ok]
    if len(u) == 0:
        return None
    if carve:
        centres = lo + (np.stack(np.unravel_index(u, shape), -1) + 0.5) * voxel
        rays, hits = see_through(P, O, centres, cell=carve_cell * r, depth=carve, margin=carve_margin * r)
        free = rays / np.maximum(hits, 1)
        ok = free <= carve_ratio
        u, tot, free = u[ok], tot[ok], free[ok]
    else:
        free = np.zeros(len(u))
    nh = tot[:, :3] / np.maximum(np.linalg.norm(tot[:, :3], axis=1, keepdims=True), 1e-12)
    vbar = tot[:, 3:6] / tot[:, 6:7]
    sdf = -np.einsum("ij,ij->i", nh, vbar)
    return {"key": u, "sdf": sdf, "normal": nh, "weight": tot[:, 6], "count": tot[:, 7], "frames": tot[:, 8], "free": free,
            "lo": lo, "shape": shape, "voxel": voxel}


def see_through(P, O, X, cell=0.6, depth=8.0, margin=0.8, chunk=50_000):
    """For query points X: (rays through the `cell`-mm cube around each, most laser points in it or a neighbouring cube).
    A ray runs from each point back towards the scanner that saw it; the stretch from `margin` to `margin + depth` mm in front of the point counts
    once per cube it crosses. Both counts scale with how densely the area was scanned, so their ratio does not."""
    P = np.asarray(P, float); O = np.asarray(O, float); X = np.asarray(X, float)
    lo = np.minimum(P.min(0), X.min(0)) - margin - depth - cell
    dims = np.floor((np.maximum(P.max(0), X.max(0)) + margin + depth + cell - lo) / cell).astype(np.int64) + 1
    strides = np.array([dims[1] * dims[2], dims[2], 1], np.int64)

    def cells(Y):
        return np.floor((Y - lo) / cell).astype(np.int64) @ strides
    hits_k, hits_n = np.unique(cells(P), return_counts=True)
    steps = np.arange(margin, margin + depth, cell / 3)
    ray_k = []
    for a in range(0, len(P), chunk):
        p, o = P[a:a + chunk], O[a:a + chunk]
        u = o - p
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        k = cells(p[:, None, :] + steps[None, :, None] * u[:, None, :])
        k.sort(axis=1)
        first = np.ones_like(k, bool); first[:, 1:] = k[:, 1:] != k[:, :-1]     # one vote per ray and cell
        ray_k.append(k[first])
    rk, rn = np.unique(np.concatenate(ray_k), return_counts=True)

    def lookup(keys, counts, q):
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        return np.where(keys[pos] == q, counts[pos], 0)
    q = cells(X)
    nb = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3) @ strides
    hits = np.max([lookup(hits_k, hits_n, q + d) for d in nb], axis=0)      # gaps between laser lines are not empty
    return lookup(rk, rn, q), hits


def subset(field, keep):
    out = dict(field)
    for k in ("key", "sdf", "normal", "weight", "count", "frames", "free"):
        out[k] = field[k][keep]
    return out


def field_mesh(field, min_faces=200):
    """Open surface (V, F) where the fused field has a zero crossing between known voxels, facing along the normals."""
    shape, voxel = field["shape"], field["voxel"]
    ijk = np.stack(np.unravel_index(field["key"], shape), -1)
    a, b = ijk.min(0) - 1, ijk.max(0) + 2
    sub = tuple(b - a + 1)
    rel = ijk - a
    big = 10.0 * voxel
    F = np.full(sub, big, np.float32)
    known = np.zeros(sub, bool)
    F[rel[:, 0], rel[:, 1], rel[:, 2]] = field["sdf"]
    known[rel[:, 0], rel[:, 1], rel[:, 2]] = True
    V, Fc = marching_cubes(F, field["lo"] + a * voxel, voxel, known)
    if len(Fc) == 0:
        return V, Fc
    V, Fc = weld(V, Fc, tol=voxel * 1e-3)
    V, Fc = largest_components(V, Fc, min_faces)
    # face along the fused normals (marching cubes winds by the field's sign, which pyqtgraph may flip)
    n = sample_normals(field, V[Fc].mean(1))
    t = V[Fc]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if np.einsum("ij,ij->i", fn, n).sum() < 0:
        Fc = Fc[:, [0, 2, 1]]
    return V, Fc


def _lookup(field, X):
    """Indices into the field's arrays of the voxels containing X (-1 where unknown)."""
    shape, voxel = field["shape"], field["voxel"]
    ijk = np.floor((np.asarray(X, float) - field["lo"]) / voxel).astype(np.int64)
    inb = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
    key = np.where(inb, np.ravel_multi_index(np.clip(ijk, 0, np.array(shape) - 1).T, shape), -1)
    pos = np.searchsorted(field["key"], key)
    pos = np.clip(pos, 0, len(field["key"]) - 1)
    hit = inb & (field["key"][pos] == key)
    return np.where(hit, pos, -1)


def sample_normals(field, X):
    i = _lookup(field, X)
    out = np.zeros((len(i), 3))
    out[i >= 0] = field["normal"][i[i >= 0]]
    return out


def fused_points(field):
    """The field's surface as oriented points: each known voxel near the zero level, moved onto it."""
    ijk = np.stack(np.unravel_index(field["key"], field["shape"]), -1)
    C = field["lo"] + (ijk + 0.5) * field["voxel"]
    near = np.abs(field["sdf"]) < 0.75 * field["voxel"]
    X = C[near] - field["sdf"][near, None] * field["normal"][near]
    return X, field["normal"][near]


def close_mesh(field, extra=None, voxel=None, reach=1.0, smooth=10):
    """Closed surface: Poisson over the fused points (plus `extra` = (points, normals), e.g. a floor) for topology, then
    every vertex within `reach` mm of the fused surface moved onto it, so seen areas keep the fusion's accuracy."""
    X, Nx = fused_points(field)
    if extra is not None and len(extra[0]):
        X, Nx = np.vstack([X, extra[0]]), np.vstack([Nx, extra[1]])
    from scandalous.geometry.mesh import POISSON_MAX_VOXELS
    v = safe_voxel(X, voxel or max(field["voxel"], 0.3), band=6, max_voxels=POISSON_MAX_VOXELS)
    V, F = poisson_surface(X, Nx, voxel=v)
    V, _ = snap_to_points(V, *fused_points(field), reach=reach)
    if smooth:
        from scandalous.geometry.mesh import taubin
        V = taubin(V, F, smooth)
    return V, F


def snap_to_points(V, X, N, reach=1.5, k=6):
    """Move each vertex within `reach` mm of the fused surface points X onto their local plane: the weighted mean of
    the k nearest tangent planes, weighted by distance. Vertices farther away (areas no laser saw) stay. -> (V, moved)."""
    from scipy.spatial import cKDTree
    V = np.array(V, float)
    if len(X) == 0:
        return V, np.zeros(len(V), bool)
    d, i = cKDTree(X).query(V, k=min(k, len(X)), distance_upper_bound=reach, workers=-1)
    if d.ndim == 1:
        d, i = d[:, None], i[:, None]
    ok = np.isfinite(d)
    moved = ok.any(1)
    ii = np.where(ok, i, 0)
    w = np.where(ok, np.exp(-(d / (reach / 2)) ** 2), 0.0)
    n = (w[..., None] * N[ii]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    off = np.einsum("nkj,nj->nk", V[:, None, :] - X[ii], n)               # signed offset from each neighbour's plane
    shift = (w * off).sum(1) / np.maximum(w.sum(1), 1e-12)
    V[moved] -= shift[moved, None] * n[moved]
    return V, moved
