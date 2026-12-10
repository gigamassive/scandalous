# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fused point cloud: one point per grid cell, on the local surface, instead of every raw measurement.

    cloud = fuse(scan["points"], scan["frames"], scan["origins"], cell=0.5)

Raw points are binned into cells of `cell` mm; a cell needs `min_points` measurements from `min_frames` frames. Each
cell's mean is moved onto a plane fitted to the cell means within `reach` cells, by at most `max_move` cells, so a step
or a small feature stays where it was measured. Cells with almost no neighbours, cells hanging off the surface and cells
whose measurements form a cloud, not a sheet, are dropped. Smaller cells keep finer detail and more noise."""
import numpy as np

from scandalous import gpu
from scipy.spatial import cKDTree

CELLS = {"High (0.2 mm)": 0.2, "Medium (0.3 mm)": 0.3, "Low (0.5 mm)": 0.5}     # by the mesh resolution names


def _cells(P, cell):
    """-> (inverse index per point, number of cells)."""
    ijk = np.floor(P / cell).astype(np.int64)
    ijk -= ijk.min(0)
    span = ijk.max(0) + 1
    key = (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2]
    _, inv = np.unique(key, return_inverse=True)
    return inv.ravel(), int(inv.max()) + 1


SUPPORT_MM = 1.5        # a cell is backed by the measurements this close to it, whatever the cell size
MOVE_MM = 0.3           # a point may always be moved this far onto its plane


def _backed(P, frames, size, min_points, min_frames):
    """Per point: does a block of `size` mm around it hold min_points measurements from min_frames frames? Two grids
    half a block apart are tried, so a surface on a block boundary is not split below the threshold."""
    good = np.zeros(len(P), bool)
    for shift in (0.0, 0.5):
        inv, n = _cells(P + shift * size, size)
        ok = np.bincount(inv, minlength=n) >= min_points
        if frames is not None and min_frames > 1:
            top = int(np.max(frames)) + 1
            pair = np.unique(inv.astype(np.int64) * top + np.asarray(frames, np.int64))
            ok &= np.bincount(pair // top, minlength=n) >= min_frames
        good |= ok[inv]
    return good


FLOAT_OFF = 0.3         # mm off the surface around it before a measurement is a candidate floater
FLOAT_BALL = 0.4        # mm: measurements are counted this close to the candidate, and to the spot under it
FLOAT_RATIO = 3.0       # floating: the spot under it holds this many times more measurements than it has around it


def floating(P, cell=0.5, off=FLOAT_OFF, ball=FLOAT_BALL, ratio=FLOAT_RATIO):
    """-> mask (N,): measurements that hang off a well-measured surface.

    Laser scans leave a few percent of their measurements up to a few millimetres off the surface. Binned into cells each of them would become a point of the cloud as good as any other. Here
    the surface around every measurement is taken as the robust plane through the cell means within 1.5 mm. A
    measurement more than `off` from it is floating when the spot on the surface straight under it holds `ratio`
    times more measurements than the measurement has around itself. A ridge or a step is off the plane too, but it
    is as well measured as what lies under it, and stays."""
    P = np.asarray(P, np.float64)
    if len(P) < 50:
        return np.zeros(len(P), bool)
    inv, n = _cells(P, cell)
    count = np.bincount(inv, minlength=n).astype(np.float64)
    C = np.stack([np.bincount(inv, P[:, a], n) for a in range(3)], 1) / count[:, None]
    kk = min(32, n)
    dist, idx = cKDTree(C).query(C, kk, distance_upper_bound=SUPPORT_MM, workers=-1)
    there = np.isfinite(dist)
    idx = np.where(there, idx, 0)
    X = C[idx]
    base = np.where(there, count[idx] * np.exp(-(dist / (0.5 * SUPPORT_MM)) ** 2), 0.0)
    w = base.copy()
    for _ in range(3):
        m = (w[:, :, None] * X).sum(1) / np.maximum(w.sum(1), 1e-12)[:, None]
        D = X - m[:, None]
        N = np.linalg.eigh(np.einsum("nk,nki,nkj->nij", w, D, D))[1][:, :, 0]
        w = base / (1.0 + (np.einsum("nki,ni->nk", D, N) / 0.15) ** 2)
    d = np.einsum("ni,ni->n", P - m[inv], N[inv])
    cand = np.nonzero(np.abs(d) > off)[0]
    out = np.zeros(len(P), bool)
    if len(cand) == 0:
        return out
    tree = cKDTree(P)
    own = tree.query_ball_point(P[cand], ball, return_length=True, workers=-1)
    under = tree.query_ball_point(P[cand] - d[cand, None] * N[inv[cand]], ball, return_length=True, workers=-1)
    out[cand] = under > ratio * own
    return out


def _onto_planes(C, w0, cell, reach, k, iters, limit):
    """Move each point onto the plane fitted to the points around it. -> (moved points, plane normals, how far each
    point was off its plane, number of neighbours, median support of the neighbours, share of the measurements around
    that lie on the plane, measurements within SUPPORT_MM / 2 of the point)."""
    radius = max(reach * cell, SUPPORT_MM)
    kk = min(k, len(C))
    dist, idx = cKDTree(C).query(C, kk, distance_upper_bound=radius, workers=-1)
    return gpu.run(_plane_fits, C, w0, dist, idx, cell, reach, iters, limit, radius, kk)


def _plane_fits(xp, C, w0, dist, idx, cell, reach, iters, limit, radius, kk):
    """The arithmetic of _onto_planes, on the GPU (xp = cupy) or the CPU (xp = numpy)."""
    C, w0, dist, idx = xp.asarray(C), xp.asarray(w0), xp.asarray(dist), xp.asarray(idx)
    there = xp.isfinite(dist)
    idx = xp.where(there, idx, 0)
    X = C[idx]                                                        # (M, k, 3) neighbours, self included
    # the fit reaches `reach` cells where the surface is dense, and as far as the 8th neighbour where it is sparse
    eighth = xp.where(there, dist, radius)[:, min(8, kk - 1)]
    sigma = 0.6 * xp.maximum(reach * cell, eighth)
    base = xp.where(there, w0[idx] * xp.exp(-(dist / sigma[:, None]) ** 2), 0.0)
    w = base.copy()
    scale = max(0.3 * cell, 0.1)
    for _ in range(iters):                                            # plane fit, outlying points weighted down
        m = (w[:, :, None] * X).sum(1) / xp.maximum(w.sum(1), 1e-12)[:, None]
        D = X - m[:, None]
        N = xp.linalg.eigh(xp.einsum("nk,nki,nkj->nij", w, D, D))[1][:, :, 0]
        w = base / (1.0 + (xp.einsum("nki,ni->nk", D, N) / scale) ** 2)
    off = xp.einsum("ni,ni->n", C - m, N)
    mass = xp.where(there, w0[idx], 0.0)                               # how much of what is around lies on the plane
    sheet = (mass * (xp.abs(xp.einsum("nki,ni->nk", D, N)) < max(scale, 0.15))).sum(1) / xp.maximum(mass.sum(1), 1e-12)
    others = xp.where(there & (xp.arange(kk)[None] > 0), w0[idx], xp.nan)
    others[xp.isnan(others).all(1), 0] = 0.0                          # no neighbours at all: nothing around
    move = xp.where(xp.abs(off) > limit, 0.0, off)                    # not one plane here: leave the point alone
    close = xp.where(there & (dist <= SUPPORT_MM / 2), w0[idx], 0.0).sum(1)       # measurements right around the point
    out = (C - move[:, None] * N, N, off, there.sum(1) - 1, xp.nanmedian(others, axis=1), sheet, close)
    return tuple(gpu.cpu(a) for a in out)


def fuse(points, frames=None, origins=None, cell=0.5, min_points=4, min_frames=2, reach=2.5, max_move=1.0,
         k=24, iters=3, passes=3, min_sheet=0.3, return_index=False, floaters=True, min_patch=4.0):
    """-> dict(points (M,3) float32, normals (M,3) float32, counts (M,) raw measurements behind each point,
    and origins (M,3) when given: the mean scanner position that saw the cell; normals then face it).

    return_index adds "cell": for each raw point, the row of its fused point, or -1 when its cell was dropped."""
    if floaters and len(points):                                      # stray measurements never become points
        stay = ~floating(points)
        out = fuse(np.asarray(points)[stay], None if frames is None or len(frames) != len(points) else
                   np.asarray(frames)[stay], None if origins is None or len(origins) != len(points) else
                   np.asarray(origins)[stay], cell, min_points, min_frames, reach, max_move, k, iters, passes,
                   min_sheet, return_index, floaters=False, min_patch=min_patch)
        if origins is not None and "origins" not in out:
            out["origins"] = np.zeros((0, 3), np.float32)
        if return_index:
            full = np.full(len(points), -1, np.int64)
            full[stay] = out["cell"]
            out["cell"] = full
        return out
    P = np.asarray(points, np.float64)
    empty = {"points": np.zeros((0, 3), np.float32), "normals": np.zeros((0, 3), np.float32),
             "counts": np.zeros(0, np.int32)}
    if origins is not None:
        empty["origins"] = np.zeros((0, 3), np.float32)
    if return_index:
        empty["cell"] = np.full(len(P), -1, np.int64)
    if len(P) == 0:
        return empty
    inv, n = _cells(P, cell)
    count = np.bincount(inv, minlength=n)
    C = np.stack([np.bincount(inv, P[:, a], n) for a in range(3)], 1) / count[:, None]
    # Support is judged in mm, not in cells: a side wall seen at a grazing angle has a measurement every millimetre
    # or so, and a per-cell count would throw it away as soon as the cells get finer than that.
    if frames is not None and len(frames) != len(P):
        frames = None
    backed = _backed(P, frames, max(SUPPORT_MM, 2 * cell), min_points, min_frames)
    ok = np.bincount(inv, backed, n) > 0
    if ok.sum() < 4:
        return empty
    row = np.full(n, -1, np.int64)
    row[ok] = np.arange(ok.sum())
    C, w0 = C[ok], count[ok].astype(np.float64)
    M = len(C)

    # Passes over the same surface disagree by a few tenths of a millimetre, most of all on walls seen at a grazing
    # angle, so the cell means form a slab, not a sheet. One move onto the local plane thins the slab; repeating it
    # from the moved points settles it into one sheet.
    limit = max(max_move * cell, MOVE_MM)
    Q, drop = C, np.zeros(M, bool)
    for p in range(passes):
        Q, N, off, neighbours, around, sheet, close = _onto_planes(Q, w0, cell, reach, k, iters, limit)
        if p == 0:                                                    # judged against where the measurements were
            # `close`: a lone measurement a millimetre off a wall is "backed" by the wall's block, but nothing
            # measured is near it
            drop = ((neighbours < 4) | ((np.abs(off) > limit) & (w0 < 0.5 * around)) | (sheet < min_sheet)
                    | (close < min_points))
    keep = ~drop

    # A surface that runs along a cell boundary fills the cells on both sides of it, and both points land on the same
    # spot of the plane. Points closer than half a cell are one point.
    Q, N, w0, keep_rows = Q[keep], N[keep], w0[keep], np.nonzero(keep)[0]
    pairs = cKDTree(Q).query_pairs(0.5 * cell, output_type="ndarray")
    group = np.arange(len(Q))
    if len(pairs):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(Q), len(Q)))
        group = connected_components(g, directed=False)[1]
    G = int(group.max()) + 1 if len(group) else 0
    wsum = np.bincount(group, w0, G)
    Q = np.stack([np.bincount(group, w0 * Q[:, a], G) for a in range(3)], 1) / wsum[:, None]
    N = N * np.sign(np.einsum("ni,ni->n", N, N[np.unique(group, return_index=True)[1]][group]) + 1e-12)[:, None]
    N = np.stack([np.bincount(group, w0 * N[:, a], G) for a in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    # What is left of a floating clump is a few points hanging in the air. A surface is a connected sheet: points
    # joined at twice the cell spacing form patches, and a patch smaller than `min_patch` mm2 is not a surface.
    alive = np.ones(G, bool)
    if min_patch > 0 and G > 1:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        link = cKDTree(Q).query_pairs(2.2 * cell, output_type="ndarray")
        g = coo_matrix((np.ones(len(link)), (link[:, 0], link[:, 1])), shape=(G, G))
        patch = connected_components(g, directed=False)[1]
        alive = (np.bincount(patch) * cell * cell)[patch] >= min_patch
        if not alive.any():
            alive[:] = True                                           # a tiny cloud: nothing to compare against
    renum = np.cumsum(alive) - 1
    Q, N, wsum = Q[alive], N[alive], wsum[alive]

    out = {}
    if origins is not None and len(origins) == len(P):
        Og = np.asarray(origins, np.float64)
        O = np.stack([np.bincount(inv, Og[:, a], n) for a in range(3)], 1)[ok][keep_rows]
        O = (np.stack([np.bincount(group, O[:, a], G) for a in range(3)], 1) / np.bincount(group, w0, G)[:, None])[alive]
        N = np.where((np.einsum("ni,ni->n", N, O - Q) < 0)[:, None], -N, N)
        out["origins"] = O.astype(np.float32)
    out.update(points=Q.astype(np.float32), normals=N.astype(np.float32), counts=np.rint(wsum).astype(np.int32))
    if return_index:
        final = np.full(M, -1, np.int64)
        final[keep_rows] = np.where(alive[group], renum[group], -1)
        r = row[inv]
        out["cell"] = np.where(r >= 0, final[np.maximum(r, 0)], -1)
    return out


def fuse_scan(scan, cell=0.5, carve=True, **kw):
    """Fused cloud of a cleaned scan dict (scandalous.scanning.scan.HandheldSession.cleaned): fuse() of its points, frames and origins.
    With origins, points that other frames looked straight through are removed first (scandalous.geometry.carve)."""
    P = np.asarray(scan["points"])
    frames = np.asarray(scan["frames"]) if "frames" in scan and len(scan["frames"]) == len(P) else None
    origins = np.asarray(scan["origins"]) if "origins" in scan and len(scan["origins"]) == len(P) else None
    if carve and origins is not None and len(P):
        from scandalous.geometry.carve import seen_through
        keep = seen_through(P, origins)
        out = fuse(P[keep], None if frames is None else frames[keep], origins[keep], cell=cell, **kw)
        if "cell" in out:                                  # return_index: rows of the scan, carved ones included
            full = np.full(len(P), -1, np.int64)
            full[keep] = out["cell"]
            out["cell"] = full
        return out
    return fuse(P, frames, origins, cell=cell, **kw)


def backed_scan(scan, cloud):
    """The scan without the measurements that fuse_scan(..., return_index=True) left out of `cloud`: what was
    carved, floating, unsupported or in a dropped patch. The mesher then never sees them either."""
    used = np.asarray(cloud["cell"]) >= 0
    N = len(used)
    return {k: (np.asarray(v)[used] if k not in ("board", "level", "markers") and np.ndim(v) >= 1 and len(v) == N else v)
            for k, v in scan.items()}


def write_cloud(path, cloud, board=None):
    """Write a fused cloud as a PLY with normals. With a board plane the file lies flat like the saved meshes
    (scandalous.scanning.scan.level_on_board)."""
    from scandalous.scanning.recon import write_ply
    P, N = np.asarray(cloud["points"], np.float64), np.asarray(cloud["normals"], np.float64)
    if board is not None and len(np.asarray(board)) == 6 and len(P) >= 3:
        from scandalous.scanning.scan import level_on_board
        from scandalous.scanning.tracking import kabsch
        L = level_on_board(P, board)
        pick = np.linspace(0, len(P) - 1, min(len(P), 2000)).astype(int)
        R, _ = kabsch(P[pick], L[pick])                   # levelling is rigid: the same turn applies to the normals
        P, N = L, N @ R.T
    write_ply(path, P, normals=N)
