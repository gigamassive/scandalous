# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merge scans of one object taken in different orientations into one point set.

The object moves on the marker board between scans, so the board's markers say nothing about how the scans relate: they
are aligned by the object's own shape. A candidate alignment is judged by two things: surfaces should coincide with
matching normals, and neither scan may put surface where the other saw empty space (which rejects laying the top of one
scan onto the bottom of the other). A coarse search over rotations is refined with trimmed point-to-plane ICP. Symmetric
objects fit more than one way, so candidates stay ranked and the caller may pick another; fits the shape cannot tell
apart are ordered by the details on the surface both scans saw (a die's pips)."""
import itertools
import os
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy.spatial import cKDTree

from scandalous.geometry.mesh import estimate_normals

COARSE_MM = 5.0
MAX_GRID = 96
AMBIGUOUS = 0.9         # a second distinct fit scoring this close to the best one means the shape alone cannot decide
PLAUSIBLE = 0.8         # fits scoring at least this share of the best one are offered as alternatives
GOOD_FIT = 0.3          # below this score the scans probably do not fit together at all
N_ROTATIONS = 5000      # measured on real DJI box scans: 2000 rotations with 24 refined fits missed one pair of five
N_REFINED = 100
DETAIL_POOL = 0.6       # fits scoring at least this share of the best one are compared on their details. A cube tipped
                        # onto a side shares four of its five seen faces, 0.8 of the best: right at PLAUSIBLE
DETAIL_REACH = 3.0      # mm: surfaces this close, facing the same way, are the same surface seen by both scans
DETAIL_DEEP = 1.0       # mm: they should coincide; further apart than this, a detail of one lies on plain surface of the other
DETAIL_SHARED = 0.3     # below this share of a scan seen by both, there is too little to compare
DETAIL_FLOOR = 0.01     # a fit must disagree at least this much for a better one to replace it (scan noise is below it)
DETAIL_CLEAR = 0.5      # ... and the better one must disagree at most this share of what any other fit does
COARSE_CONFLICT = 0.2    # weight of surface-in-seen-empty overlap in the coarse search; 0.5 hid the right fit on the printed gauge


@dataclass
class Alignment:
    R: np.ndarray
    t: np.ndarray
    score: float        # overlap minus conflicts, as a fraction of the smaller scan
    overlap: float      # fraction of the smaller scan lying on the other scan
    conflict: float     # fraction of points lying where the other scan saw empty space
    rms: float          # mm, over the overlapping points
    turned: float = 0.0  # > 0: found by turning the scan over on the board; how well the two outlines then match (0..1)
    proud: float = 0.0   # mm2 of either outline standing clear of the other, drawn finely: small details out of place
    detail: float = float("nan")    # share of the surface both scans saw that lies more than DETAIL_DEEP apart; nan: not
                                    # compared, or too little seen by both
    by_detail: bool = False         # put first because its details agree clearly better than any other fit's


def main_clusters(P, cell=4.0, min_frac=0.02):
    """Mask of the points in connected groups holding at least `min_frac` of the largest group: drops stray bits."""
    P = np.asarray(P, float)
    if len(P) == 0:
        return np.zeros(0, bool)
    ijk = np.floor((P - P.min(0)) / cell).astype(np.int64)
    grid = np.zeros(tuple(ijk.max(0) + 1), bool)
    grid[tuple(ijk.T)] = True
    labels = ndimage.label(grid, np.ones((3, 3, 3), int))[0][tuple(ijk.T)]
    counts = np.bincount(labels)
    return counts[labels] >= min_frac * counts.max()


def object_mask(scan, board_cut=1.5):
    """Which of the scan's points are the object alone: the board and stray groups left out. -> indices."""
    P = np.asarray(scan["points"])
    idx = np.arange(len(P))
    board = np.asarray(scan["board"], float)
    if len(board) == 6:
        idx = idx[(P - board[:3]) @ board[3:] > board_cut]
    return idx[main_clusters(P[idx])]


def object_markers(scan, idx=None, off_board=1.5, near=3.0):
    """The scan's markers that can place it against another scan: those stuck on the object. Markers on the board
    stay where they are when the object is turned over between scans, so aligning by them lays the scans on top of
    each other exactly as they were scanned, the top and the underside as one. So does anything else the
    tracker took for a marker away from the object. A scan with no board (in place) keeps all its markers.
    idx: the object's points, from object_mask. -> (n, 3) float32."""
    M = np.asarray(scan.get("markers", np.zeros((0, 3), np.float32)), np.float32).reshape(-1, 3)
    board = np.asarray(scan.get("board", np.zeros(0)), float)
    if len(board) != 6 or not len(M):
        return M
    from scandalous.scanning.scan import board_frame
    c, n = board_frame(board)
    M = M[np.abs((M - c) @ n) > off_board]
    P = np.asarray(scan["points"])[object_mask(scan) if idx is None else idx]
    if not len(M) or not len(P):
        return M[:0]
    return M[cKDTree(P).query(M)[0] < near]


def object_part(scan, board_cut=1.5, idx=None):
    """(points, origins, frames) of the object alone: the board and stray groups removed."""
    idx = object_mask(scan, board_cut) if idx is None else idx
    P, O, FR = [np.asarray(scan[k]) for k in ("points", "origins", "frames")]
    return P[idx].astype(float), O[idx].astype(float), FR[idx]


def _colours(scans, kept):
    """The scans' colours for the points kept of each, in the merged scan's order: (rgb, seen), or None when no scan
    has any. A scan with no colour pass leaves its points unseen."""
    if not any("colors" in s for s in scans):
        return None
    rgb = [np.asarray(s["colors"], np.uint8)[i] if "colors" in s else np.zeros((len(i), 3), np.uint8) for s, i in zip(scans, kept)]
    seen = [np.asarray(s["colored"], bool)[i] if "colors" in s else np.zeros(len(i), bool) for s, i in zip(scans, kept)]
    return np.vstack(rgb), np.concatenate(seen)


def _cell_keys(ijk):
    """One int64 per row of integer cell coordinates (2 or 3 columns, each within +-1M of zero): rows are equal exactly
    when their keys are, and sorting keys is several times faster than sorting rows."""
    ijk = ijk + (1 << 20)
    key = ijk[:, 0]
    for k in range(1, ijk.shape[1]):
        key = (key << 21) | ijk[:, k]
    return key


def _thin(P, cell):
    ijk = np.floor(P / cell).astype(np.int64)
    _, i = np.unique(_cell_keys(ijk - ijk.min(0)), return_index=True)        # same order as sorting the rows
    return np.sort(i)


def _threads(job, items, most=None):
    """[job(x) for x in items] on up to `most` cores (default: all): the FFTs and tree queries the alignment spends
    its time in run outside Python's lock."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(os.cpu_count() or 1, most or 1 << 10)) as pool:
        return list(pool.map(job, items))


class _Cloud:
    """A scan prepared for matching: thinned points, outward normals, and sample points of the space it saw as empty."""

    def __init__(self, P, O):
        self.full = P                                               # every point: small details live here
        i = _thin(P, 1.5)
        self.P, O = P[i], O[i]
        self.N = estimate_normals(self.P, O, k=16, radius=5.0)[0]
        self.c = self.P.mean(0)
        self.tree = cKDTree(self.P)
        rays = O - self.P
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
        pick = np.random.default_rng(0).permutation(len(self.P))[:15000]
        steps = np.arange(8.0, 160.0, 4.0)
        E = (self.P[pick, None] + steps[None, :, None] * rays[pick, None]).reshape(-1, 3)
        E = E[_thin(E, 3.0)]
        far = self.tree.query(E, distance_upper_bound=6.0)[0]       # never call the neighbourhood of a surface empty
        self.E = E[~np.isfinite(far)]
        self.empty_tree = cKDTree(self.E) if len(self.E) else None


def rotations(n):
    """n rotation matrices spread evenly over all orientations (super-Fibonacci spirals)."""
    s = np.arange(n) + 0.5
    r, q = np.sqrt(s / n), np.sqrt(1 - s / n)
    a, b = 2 * np.pi * s / np.sqrt(2), 2 * np.pi * s / 1.533751168755204
    w, x, y, z = r * np.sin(a), r * np.cos(a), q * np.sin(b), q * np.cos(b)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


class _Grid:
    def __init__(self, a, b):
        reach = max(np.linalg.norm(c.P - c.c, axis=1).max() for c in (a, b))
        self.v = max(COARSE_MM, 4 * reach / (MAX_GRID - 4))
        self.shape = (sfft.next_fast_len(int(4 * reach / self.v) + 4, real=True),) * 3

    def index(self, X):
        ijk = np.floor(X / self.v).astype(np.int64) + self.shape[0] // 2
        return np.ravel_multi_index(np.clip(ijk, 0, self.shape[0] - 1).T, self.shape)

    def fields(self, X, N, E):
        """Spectra of: mean normal x, y, z, occupied, seen empty. X and E are relative to the cloud's centre."""
        size = int(np.prod(self.shape))
        i = self.index(X)
        count = np.bincount(i, minlength=size).astype(float)
        scale = 1 / np.maximum(count, 1)
        occ = count > 0
        out = [(np.bincount(i, N[:, k], minlength=size) * scale).reshape(self.shape).astype(np.float32) for k in range(3)]
        empty = np.zeros(size, bool)
        if len(E):
            empty[self.index(E)] = True
        out += [occ.reshape(self.shape).astype(np.float32), (empty & ~occ).reshape(self.shape).astype(np.float32)]
        return [sfft.rfftn(f) for f in out]


def _coarse(moving, fixed, n_rot, log):
    grid = _Grid(moving, fixed)
    A = grid.fields(fixed.P - fixed.c, fixed.N, fixed.E - fixed.c)
    f = [np.fft.fftfreq(s) for s in grid.shape[:2]] + [np.fft.rfftfreq(grid.shape[2])]
    u, v, w = np.meshgrid(*f, indexing="ij", sparse=True)
    blur = np.exp(-2 * (np.pi * 1.0) ** 2 * (u * u + v * v + w * w)).astype(np.float32)      # tolerates the rotation step
    A = [a * blur for a in A]
    done = itertools.count()

    def one(R):                                 # the best shift for one rotation
        B = grid.fields((moving.P - moving.c) @ R.T, moving.N @ R.T, (moving.E - moving.c) @ R.T)
        S = sum(A[i] * np.conj(B[i]) for i in range(3)) - COARSE_CONFLICT * (A[3] * np.conj(B[4]) + A[4] * np.conj(B[3]))
        c = sfft.irfftn(S, s=grid.shape)
        p = np.unravel_index(np.argmax(c), c.shape)
        shift = (np.array(p) + grid.shape[0] // 2) % grid.shape[0] - grid.shape[0] // 2
        k = next(done)
        if k % 250 == 0:
            log(f"aligning scans: {100 * k // n_rot}%")
        return float(c[p]), R, fixed.c + shift * grid.v - R @ moving.c

    # 8 threads: about 40% of a rotation's work holds Python's lock, and more threads than that only wait for it
    # (320 rotations of a phone: 2.1 s on one thread, 0.9 s on 4 or 8, 1.6 s on 32)
    return sorted(_threads(one, rotations(n_rot), most=8), key=lambda x: -x[0])


def _distinct(a, b, deg=20.0, mm=12.0):
    angle = np.degrees(np.arccos(np.clip((np.trace(a[0] @ b[0].T) - 1) / 2, -1, 1)))
    return angle > deg or np.linalg.norm(a[1] - b[1]) > mm


def icp(P, N, Q, QN, tree, R, t, reach=(10.0, 6.0, 4.0, 2.5, 1.5, 1.0), iters=6):
    """Trimmed point-to-plane ICP moving (P, N) onto (Q, QN). -> (R, t)."""
    c = Q.mean(0)
    for d in reach:
        for _ in range(iters):
            X, M = P @ R.T + t, N @ R.T
            dist, i = tree.query(X, distance_upper_bound=d)
            ok = np.isfinite(dist)
            ok[ok] = np.einsum("ij,ij->i", M[ok], QN[i[ok]]) > 0.6
            if ok.sum() < 50:
                return R, t
            x, q, n = X[ok] - c, Q[i[ok]] - c, QN[i[ok]]
            A = np.c_[np.cross(x, n), n]
            r = np.einsum("ij,ij->i", q - x, n)
            s = np.linalg.solve(A.T @ A + 1e-6 * np.eye(6), A.T @ r)
            K = np.array([[0, -s[2], s[1]], [s[2], 0, -s[0]], [-s[1], s[0], 0]])
            u, _, vt = np.linalg.svd(np.eye(3) + K)
            dR = u @ vt
            R, t = dR @ R, dR @ (t - c) + c + s[3:]
    return R, t


def _judge(moving, fixed, R, t, near=1.0, clear=2.5):
    X, M = moving.P @ R.T + t, moving.N @ R.T
    d, i = fixed.tree.query(X, distance_upper_bound=near)
    ok = np.isfinite(d)
    ok[ok] = np.einsum("ij,ij->i", M[ok], fixed.N[i[ok]]) > 0.6
    Y = (fixed.P - t) @ R
    d2 = moving.tree.query(Y, distance_upper_bound=near)[0]
    bad = 0
    if fixed.empty_tree is not None:
        bad += np.isfinite(fixed.empty_tree.query(X, distance_upper_bound=clear)[0]).sum()
    if moving.empty_tree is not None:
        bad += np.isfinite(moving.empty_tree.query(Y, distance_upper_bound=clear)[0]).sum()
    small = min(len(X), len(Y))
    overlap = max(ok.sum(), np.isfinite(d2).sum()) / small
    conflict = bad / small
    return Alignment(R, t, float(overlap - 2 * conflict), float(overlap), float(conflict),
                     float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else float("inf"))


def _detail(moving, fixed, R, t):
    """How badly the details of the two scans disagree under a fit: of the surface both saw (close together and facing
    the same way), the share lying more than DETAIL_DEEP apart along the normal, the worse of the two directions.
    A pip laid on a plain face is such surface. nan when too little is seen by both to say."""
    def one(P, N, Q, QN, tree):
        d, i = tree.query(P, distance_upper_bound=DETAIL_REACH)
        ok = np.isfinite(d)
        ok[ok] = np.einsum("ij,ij->i", N[ok], QN[i[ok]]) > 0.8
        if ok.mean() < DETAIL_SHARED:
            return float("nan")
        return float(np.mean(np.abs(np.einsum("ij,ij->i", Q[i[ok]] - P[ok], QN[i[ok]])) > DETAIL_DEEP))
    a = one(moving.P @ R.T + t, moving.N @ R.T, fixed.P, fixed.N, fixed.tree)
    b = one((fixed.P - t) @ R, fixed.N @ R, moving.P, moving.N, moving.tree)
    return max(a, b) if a == a and b == b else float("nan")


def _by_detail(fits, moving, fixed, log=lambda *_: None):
    """The ranked fits, with the one whose details agree clearly best put first.

    The fits compared are the turned-over ones and the fits by shape scoring at least DETAIL_POOL of the best, without
    conflicts. Nothing changes unless the leading fit visibly disagrees (DETAIL_FLOOR) and another fit disagrees at most
    DETAIL_CLEAR as much as every other fit compared: on a plain object, where nothing can be told, the order stays."""
    shape = [a for a in fits if not a.turned]
    best = max((a.score for a in shape), default=0.0)
    pool = [a for a in fits if a.conflict < 0.05 and (a.turned or a.score >= DETAIL_POOL * best)]
    for a in pool:
        a.detail = _detail(moving, fixed, a.R, a.t)
    known = sorted((a for a in pool if a.detail == a.detail), key=lambda a: a.detail)
    lead = fits[0] if fits else None
    if len(known) < 2 or lead is known[0] or not (lead.detail == lead.detail) or lead.detail < DETAIL_FLOOR:
        return fits
    if known[0].detail > DETAIL_CLEAR * known[1].detail:
        return fits
    known[0].by_detail = True
    log(f"of the {len(known)} fits compared, the details agree in one: {100 * known[0].detail:.1f}% of the shared "
        f"surface out of place, against {100 * known[1].detail:.1f}% at best in the others")
    return [known[0]] + [a for a in fits if a is not known[0]]


def _align(moving, fixed, n_rot, keep, log):
    picked = []
    for s, R, t in _coarse(moving, fixed, n_rot, log):
        if all(_distinct((R, t), p) for p in picked):
            picked.append((R, t))
        if len(picked) == keep:
            break
    log("aligning scans: refining the best fits")
    fits = _threads(lambda Rt: _judge(moving, fixed, *icp(moving.P, moving.N, fixed.P, fixed.N, fixed.tree, *Rt)), picked)
    fits.sort(key=lambda a: -a.score)
    out = []
    for a in fits:
        if all(_distinct((a.R, a.t), (b.R, b.t), 8.0, 4.0) for b in out):
            out.append(a)
    return out


ICP_SAMPLES = 2000
ICP_ITERS = 50
ICP_DIST = 3.0        # mm, max correspondence distance
ICP_COS = 0.7071      # cos(45 deg), normal compatibility limit
ICP_TOL = 1e-6        # convergence tolerance on mean motion

# Marker-based alignment constants
MARKER_MIN_SHARED = 4       # minimum shared markers to attempt marker alignment
MARKER_RANSAC_ITERS = 2000  # RANSAC iterations for marker triplet matching
MARKER_INLIER_MM = 5.0      # inlier distance threshold for RANSAC


def _dist_signature(pts, i, j, k):
    """Sorted pairwise distances for a triplet of markers – rotation/translation invariant."""
    d = np.array([np.linalg.norm(pts[i] - pts[j]),
                  np.linalg.norm(pts[i] - pts[k]),
                  np.linalg.norm(pts[j] - pts[k])])
    return np.sort(d)


def _match_markers(fixed_m, moving_m, dist_tol=0.5, min_matches=MARKER_MIN_SHARED):
    """Match two marker constellations (n, 3), in mm, by RANSAC over triplets whose pairwise distances agree.

    -> (fixed_indices, moving_indices) of the one-to-one matches under the rigid fit with the most inliers (ties broken
    by RMS), or (None, None) when fewer than `min_matches` markers agree or either set has fewer than three. `dist_tol`
    (mm) limits how far two triplets' distances may differ."""
    fixed_m = np.asarray(fixed_m, float)
    moving_m = np.asarray(moving_m, float)
    nf, nm = len(fixed_m), len(moving_m)
    if nf < 3 or nm < 3:
        return None, None

    # precompute fixed signatures
    fixed_triplets = []
    for i in range(nf):
        for j in range(i + 1, nf):
            for k in range(j + 1, nf):
                fixed_triplets.append(((i, j, k), _dist_signature(fixed_m, i, j, k)))

    rng = np.random.default_rng(0)
    best_inliers = ([], [])
    best_count = min_matches - 1
    best_rms = np.inf

    for _ in range(MARKER_RANSAC_ITERS):
        # pick a random triplet from moving
        mi, mj, mk = rng.choice(nm, 3, replace=False)
        sig_m = _dist_signature(moving_m, int(mi), int(mj), int(mk))

        # find the closest signature in fixed
        best_d = np.inf
        cand = None
        for (fi, fj, fk), sig_f in fixed_triplets:
            d = np.linalg.norm(sig_m - sig_f)
            if d < best_d:
                best_d = d
                cand = (fi, fj, fk)
        if cand is None or best_d > dist_tol * 3:
            continue

        fi, fj, fk = cand
        # Kabsch on 3 pairs
        fp = fixed_m[[fi, fj, fk]]
        mp = moving_m[[mi, mj, mk]]
        try:
            R_h, t_h = align_from_pairs(fp, mp)
        except (ValueError, np.linalg.LinAlgError):
            continue

        # count inliers
        X = moving_m @ R_h.T + t_h
        tree_f = cKDTree(fixed_m)
        dist, idx = tree_f.query(X, distance_upper_bound=MARKER_INLIER_MM)
        ok_m = np.where(np.isfinite(dist))[0]
        ok_f = idx[ok_m]
        # keep only 1-to-1 matches
        _, uniq = np.unique(ok_f, return_index=True)
        ok_m = ok_m[uniq]
        ok_f = ok_f[uniq]

        cnt = len(ok_m)
        if cnt >= min_matches:
            rms = float(np.sqrt(np.mean((X[ok_m] - fixed_m[ok_f]) ** 2)))
            if cnt > best_count or (cnt == best_count and rms < best_rms):
                best_count = cnt
                best_rms = rms
                best_inliers = (list(ok_f.tolist()), list(ok_m.tolist()))

    if best_count < min_matches:
        return None, None
    return best_inliers


def align_from_markers(fixed_m, moving_m):
    """Align two scans using their marker constellations.

    Returns (R, t) or raises ValueError if fewer than MARKER_MIN_SHARED shared markers are found.
    The result satisfies: moving_m[moving_idx] @ R.T + t ≈ fixed_m[fixed_idx].
    """
    fixed_idx, moving_idx = _match_markers(fixed_m, moving_m)
    if fixed_idx is None:
        raise ValueError("not enough shared markers to align (need at least 4)")
    fp = np.asarray(fixed_m)[fixed_idx]
    mp = np.asarray(moving_m)[moving_idx]
    return align_from_pairs(fp, mp)


def align_from_pairs(fixed_pts, moving_pts, weights=None):
    """Rigid alignment from picked point pairs. fixed_pts, moving_pts: (n, 3) corresponding points; weights: optional
    (n,), None = uniform. -> (R, t) such that moving @ R.T + t ≈ fixed.
    One pair gives a translation only (R = I); three or more a weighted Kabsch fit that is never a reflection. Raises
    ValueError for two pairs (under-constrained) or arrays that are not both (n, 3)."""
    fixed_pts = np.asarray(fixed_pts, float)
    moving_pts = np.asarray(moving_pts, float)
    if fixed_pts.shape != moving_pts.shape or fixed_pts.ndim != 2 or fixed_pts.shape[1] != 3:
        raise ValueError("fixed_pts and moving_pts must both be (n, 3)")
    n = len(fixed_pts)
    if n == 2:
        raise ValueError("two point-pairs are under-constrained; supply 1 or 3+ pairs")
    if n == 1:
        R = np.eye(3)
        t = fixed_pts[0] - moving_pts[0]
        return R, t
    # weighted Kabsch
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    cf = (w[:, None] * fixed_pts).sum(0)
    cm = (w[:, None] * moving_pts).sum(0)
    Pf = fixed_pts - cf
    Pm = moving_pts - cm
    H = Pm.T @ (w[:, None] * Pf)   # (3,3) cross-covariance
    U, _, Vt = np.linalg.svd(H)
    # fix reflection
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cf - R @ cm
    return R, t


def refine_pairs_icp(moving_scan, fixed_scan, R, t):
    """Refine a pair-based (R, t) with point-to-plane ICP using vendor settings.

    moving_scan, fixed_scan : (points, origins) tuples or _Cloud objects.
    Returns (R, t); on failure returns the input (R, t) unchanged.
    """
    if isinstance(moving_scan, _Cloud):
        mov = moving_scan
    else:
        mov = _Cloud(*moving_scan)
    if isinstance(fixed_scan, _Cloud):
        fix = fixed_scan
    else:
        fix = _Cloud(*fixed_scan)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(mov.P), min(ICP_SAMPLES, len(mov.P)), replace=False)
    P_s = mov.P[idx]
    N_s = mov.N[idx]

    R_cur, t_cur = np.array(R, float), np.array(t, float)
    for _ in range(ICP_ITERS):
        X = P_s @ R_cur.T + t_cur
        M = N_s @ R_cur.T
        dist, ii = fix.tree.query(X, distance_upper_bound=ICP_DIST)
        ok = np.isfinite(dist)
        ok[ok] = np.einsum("ij,ij->i", M[ok], fix.N[ii[ok]]) > ICP_COS
        if ok.sum() < 10:
            return R, t   # fallback
        c = fix.P.mean(0)
        x, q, n = X[ok] - c, fix.P[ii[ok]] - c, fix.N[ii[ok]]
        A = np.c_[np.cross(x, n), n]
        r = np.einsum("ij,ij->i", q - x, n)
        try:
            s = np.linalg.solve(A.T @ A + 1e-6 * np.eye(6), A.T @ r)
        except np.linalg.LinAlgError:
            return R, t
        K = np.array([[0, -s[2], s[1]], [s[2], 0, -s[0]], [-s[1], s[0], 0]])
        u, _, vt = np.linalg.svd(np.eye(3) + K)
        dR = u @ vt
        R_new = dR @ R_cur
        t_new = dR @ (t_cur - c) + c + s[3:]
        motion = np.sqrt(np.mean(np.linalg.norm((P_s @ R_new.T + t_new) - X, axis=1) ** 2))
        R_cur, t_cur = R_new, t_new
        if motion < ICP_TOL:
            break
    return R_cur, t_cur


TURNED_MATCH = 0.8      # outlines matching this well, with nothing in the way, are taken as the object turned over


def _board_frame(board, P):
    """A board plane (point, normal) -> (c, A): A's columns are two axes in the plane and the normal towards the object."""
    from scandalous.scanning.scan import board_frame
    c, n = board_frame(board)
    if np.median((P[:: max(len(P) // 5000, 1)] - c) @ n) < 0:
        n = -n
    e1 = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(n, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return c, np.stack([e1, np.cross(n, e1), n], axis=1)


def _outline_cells(xy, cell=2.0):
    """The cells of the board an object stands over: (centres (n, 2), centroid). Only the largest piece, with its
    holes filled: a stray group beside the object, or a gap in the sweep, is not part of its outline."""
    from scipy import ndimage
    ij = np.floor(xy / cell).astype(np.int64)
    lo = ij.min(0)
    grid = np.zeros(ij.max(0) - lo + 1, bool)
    grid[tuple((ij - lo).T)] = True
    grid = ndimage.binary_closing(np.pad(grid, 2), iterations=2)[2:-2, 2:-2]
    lab, n = ndimage.label(grid)
    if n > 1:
        grid = lab == 1 + int(np.argmax(ndimage.sum(grid, lab, range(1, n + 1))))
    grid = ndimage.binary_fill_holes(grid)
    C = (np.argwhere(grid) + lo + 0.5) * cell
    return C, C.mean(0)


def _proud(a, b, cell=0.3, out=0.5):
    """mm2 of two outlines on the board, drawn finely from every point, that stand more than `out` mm clear of each
    other. A button or a port on an edge that is out of place shows here and nowhere else. a, b: (n, 2)."""
    from scipy import ndimage
    lo = np.minimum(a.min(0), b.min(0)) - 3.0
    shape = tuple(np.ceil((np.maximum(a.max(0), b.max(0)) + 3.0 - lo) / cell).astype(np.int64) + 1)

    def outline(xy):
        grid = np.zeros(shape, bool)
        grid[tuple(np.floor((xy - lo) / cell).astype(np.int64).T)] = True
        grid = ndimage.binary_closing(grid, iterations=2)
        lab, n = ndimage.label(grid)
        if n > 1:
            grid = lab == 1 + int(np.argmax(ndimage.sum(grid, lab, range(1, n + 1))))
        return ndimage.binary_fill_holes(grid)

    ga, gb = outline(a), outline(b)
    clear = lambda g, other: int((g & (ndimage.distance_transform_edt(~other) * cell > out)).sum())
    return (clear(ga, gb) + clear(gb, ga)) * cell * cell


def turned_over(moving, fixed, board_m, board_f, keep=2, step=2.0):
    """Fits for a scan of an object that was turned over on its board between two scans.

    The search by shape cannot find these for a flat part: its top and its underside share only the thin sides. The
    second scan is turned upside down through the part's height and its outline on the board, mirrored, is matched to
    the first scan's outline every `step` degrees; the best `keep` are refined on the sides the scans share. moving,
    fixed: _Cloud; board_m, board_f: each scan's board plane in its cloud's frame.
    -> [Alignment], each with `turned` = how well the outlines match and `proud` = how much of the finely drawn outlines
    stands clear of each other, least first: edge details tell apart the two ways round of a symmetric outline."""
    cm, Am = _board_frame(board_m, moving.P)
    cf, Af = _board_frame(board_f, fixed.P)
    Lm, Lf = (moving.P - cm) @ Am, (fixed.P - cf) @ Af
    H = 0.5 * (np.percentile(Lm[:, 2], 99.5) + np.percentile(Lf[:, 2], 99.5))   # resting on its top, its top is at 0
    Cm, gm = _outline_cells(Lm[:, :2])
    Cf, gf = _outline_cells(Lf[:, :2])
    cell = 2.0
    flip = (Cm - gm) * [1.0, -1.0]                                              # turned over about the x axis
    reach = int(np.linalg.norm(flip, axis=1).max() / cell) + 2                  # the turned outline stays within this of gf
    lo = np.minimum(np.floor(Cf.min(0) / cell), np.floor(gf / cell) - reach).astype(np.int64)
    hi = np.maximum(np.floor(Cf.max(0) / cell), np.floor(gf / cell) + reach).astype(np.int64)
    grid = np.zeros(hi - lo + 1, bool)
    grid[tuple((np.floor(Cf / cell).astype(np.int64) - lo).T)] = True
    found = []
    for deg in np.arange(0.0, 360.0, step):
        a = np.radians(deg)
        Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ij = np.floor((flip @ Rz.T + gf) / cell).astype(np.int64) - lo
        own = np.zeros(grid.shape, bool)
        own[tuple(ij.T)] = True                                                 # the cells the turned outline covers
        hit = int((own & grid).sum())
        found.append((hit / (len(Cf) + int(own.sum()) - hit), deg))
    found.sort(reverse=True)
    picked = []
    for iou, deg in found:
        if all(min(abs(deg - d), 360 - abs(deg - d)) > 20 for _, d in picked):
            picked.append((iou, deg))
        if len(picked) == keep:
            break
    out = []
    for iou, deg in picked:
        a = np.radians(deg)
        T = np.array([[np.cos(a), np.sin(a), 0], [np.sin(a), -np.cos(a), 0], [0, 0, -1.0]])   # Rz(a) after the turn-over
        R = Af @ T @ Am.T
        t = cf + Af @ (np.r_[gf, H] - T @ np.r_[gm, 0.0]) - R @ cm
        R, t = icp(moving.P, moving.N, fixed.P, fixed.N, fixed.tree, R, t, reach=(2.5, 1.5, 1.0))
        fit = _judge(moving, fixed, R, t)
        fit.turned = float(iou)
        fit.proud = float(_proud(((moving.full @ R.T + t - cf) @ Af)[:, :2], ((fixed.full - cf) @ Af)[:, :2]))
        out.append(fit)
    return sorted(out, key=lambda f: f.proud)


def register(moving, fixed, n_rot=N_ROTATIONS, keep=N_REFINED, log=lambda *_: None):
    """Ways to place scan `moving` onto scan `fixed`, best first. Each is (points, origins) of the object."""
    return _align(_Cloud(*moving), _Cloud(*fixed), n_rot, keep, log)


def is_ambiguous(fits):
    """The shape alone cannot decide: a second fit scores close to the first, and the details did not settle it."""
    return len(fits) > 1 and not fits[0].by_detail and fits[1].score >= AMBIGUOUS * fits[0].score


def plausible(fits):
    """How many of the ranked fits are worth offering (they lead the list): the fit chosen by its details, if any,
    the turned-over fits, and the fits by shape that score close to the best of those."""
    rest = [a for a in fits if not a.turned]
    best = max((a.score for a in rest), default=0.0)
    close = [a for a in rest if a.score >= PLAUSIBLE * best] if best > 0 else rest[:1]
    chosen = [a for a in fits if a.by_detail and not a.turned and not any(a is b for b in close)]
    return (len(fits) - len(rest)) + len(close) + len(chosen)


def undecided(fits, pick=0):
    """The fit in use disagrees in its details with the other scan and no other fit stood out: the shape fits several
    ways and nothing here can tell which is right."""
    a = fits[pick % len(fits)]
    return plausible(fits) > 1 and not any(b.by_detail for b in fits) and a.detail == a.detail and a.detail >= DETAIL_FLOOR


def next_picks(fits, picks):
    """The next combination of plausible fits after `picks`, wrapping round; None when there is no alternative."""
    sizes = [plausible(f) for f in fits]
    if all(n <= 1 for n in sizes):
        return None
    out = list(picks)
    for k in reversed(range(len(out))):
        out[k] += 1
        if out[k] < sizes[k]:
            return out
        out[k] = 0
    return out


def _polish(parts, markers=None):
    """One pass of fine ICP of every scan after the first onto all the others, so errors do not pile up scan by scan."""
    for k in range(1, len(parts)):
        P, O = parts[k][0], parts[k][1]
        others = [q for j, q in enumerate(parts) if j != k]
        target = _Cloud(np.vstack([q[0] for q in others]), np.vstack([q[1] for q in others]))
        cloud = _Cloud(P, O)
        R, t = icp(cloud.P, cloud.N, target.P, target.N, target.tree, np.eye(3), np.zeros(3), reach=(2.5, 1.5, 1.0))
        parts[k] = (P @ R.T + t, O @ R.T + t, parts[k][2])
        if markers is not None and k < len(markers) and len(markers[k]):
            markers[k] = markers[k] @ R.T + t
    return parts


def merge_scans(scans, picks=None, cache=None, n_rot=N_ROTATIONS, keep=N_REFINED, log=lambda *_: None, pairs=None):
    """Scans (dicts from HandheldSession.cleaned()) -> dict(scan, fits, picks). The first scan stays where it is.

    picks[k] chooses the fit of scan k + 1 (default 0, the best). `cache` keeps the fits between calls, so trying
    another fit only recomputes the scans after it. In the merged scan the board is already removed; `level` holds the
    first scan's board plane for levelling the result. Scans that carry colours ("colors", "colored") keep them.
    pairs[k] is an optional dict {"fixed", "moving", "weights"} of picked point pairs for scan k + 1: the search is
    skipped for that scan and align_from_pairs + refine_pairs_icp are used instead."""
    if len(scans) < 2:
        raise ValueError("a merge needs at least two scans")
    picks = (list(picks or []) + [0] * len(scans))[:len(scans) - 1]
    cache = {} if cache is None else cache
    pairs = list(pairs or [None] * len(scans))
    pairs = (pairs + [None] * len(scans))[:len(scans) - 1]
    kept = [object_mask(s) for s in scans]
    parts = [object_part(s, idx=i) for s, i in zip(scans, kept)]
    # collect per-scan marker positions (world mm); may be absent in older files
    scan_markers = [object_markers(s, i) for s, i in zip(scans, kept)]
    placed = [parts[0]]
    placed_markers = [scan_markers[0]]
    all_fits = []
    for k, (Q, QO, QF) in enumerate(parts[1:]):
        pair_spec = pairs[k] if k < len(pairs) else None
        if pair_spec is not None:
            log(f"aligning scan {k + 2} of {len(scans)} (from pairs)")
            fp = np.asarray(pair_spec["fixed"], float)
            mp = np.asarray(pair_spec["moving"], float)
            ww = pair_spec.get("weights")
            R0, t0 = align_from_pairs(fp, mp, ww)
            fixed_cloud = _Cloud(np.vstack([p[0] for p in placed]), np.vstack([p[1] for p in placed]))
            R_ref, t_ref = refine_pairs_icp((Q, QO), fixed_cloud, R0, t0)
            synth = Alignment(R_ref, t_ref, 1.0, 1.0, 0.0, 0.0)
            all_fits.append([synth])
            placed.append((Q @ R_ref.T + t_ref, QO @ R_ref.T + t_ref, QF))
            M = scan_markers[k + 1]
            placed_markers.append(M @ R_ref.T + t_ref if len(M) else M)
            continue
        # try marker-based alignment first
        placed_m_all = [m for m in placed_markers if len(m)]
        fixed_m = np.vstack(placed_m_all) if placed_m_all else np.zeros((0, 3), float)
        moving_m = scan_markers[k + 1]
        if len(fixed_m) >= MARKER_MIN_SHARED and len(moving_m) >= MARKER_MIN_SHARED:
            try:
                log(f"aligning scan {k + 2} of {len(scans)} (markers)")
                R0, t0 = align_from_markers(fixed_m, moving_m)
                fixed_cloud = _Cloud(np.vstack([p[0] for p in placed]), np.vstack([p[1] for p in placed]))
                R_ref, t_ref = refine_pairs_icp((Q, QO), fixed_cloud, R0, t0)
                synth = Alignment(R_ref, t_ref, 1.0, 1.0, 0.0, 0.0)
                all_fits.append([synth])
                placed.append((Q @ R_ref.T + t_ref, QO @ R_ref.T + t_ref, QF))
                placed_markers.append(moving_m @ R_ref.T + t_ref)
                continue
            except ValueError:
                log(f"marker alignment failed for scan {k + 2}, falling back to shape alignment")

        key = tuple(picks[:k])
        if key not in cache.setdefault(k, {}):
            log(f"aligning scan {k + 2} of {len(scans)}")
            moving = _Cloud(Q, QO)                      # prepared once, for the search by shape and the turn-over
            fixed = _Cloud(np.vstack([p[0] for p in placed]), np.vstack([p[1] for p in placed]))
            fits = _align(moving, fixed, n_rot, keep, log)
            board, first = np.asarray(scans[k + 1].get("board", ()), float), np.asarray(scans[0].get("board", ()), float)
            if len(board) == 6 and len(first) == 6:     # both lay on the board: was the object turned over on it?
                turned = turned_over(moving, fixed, board, first)
                good = [a for a in turned if a.turned >= TURNED_MATCH and a.conflict < 0.05]
                if good:
                    log(f"scan {k + 2} fits turned over: its outline matches {100 * good[0].turned:.0f}%")
                if len(good) > 1:
                    log(f"of the ways round, the details on its edge fit this one best: {good[0].proud:.0f} mm2 of "
                        f"outline out of place, against {good[1].proud:.0f}")
                fits = good + fits                      # what the user was asked to do comes first
            fits = _by_detail(fits, moving, fixed, log)     # ... unless the details say otherwise
            cache[k][key] = fits
        fits = cache[k][key]
        if not fits:
            raise ValueError(f"scan {k + 2} could not be aligned")
        a = fits[picks[k] % len(fits)]
        all_fits.append(fits)
        placed.append((Q @ a.R.T + a.t, QO @ a.R.T + a.t, QF))
        M = scan_markers[k + 1]
        placed_markers.append(M @ a.R.T + a.t if len(M) else M)
    log("fine-tuning the alignment")
    placed = _polish(placed, placed_markers)
    frames, start = [], 0
    for _, _, F in placed:                  # frame numbers must stay unique across scans
        frames.append(np.unique(F, return_inverse=True)[1] + start)
        start = int(frames[-1].max()) + 1
    all_markers = [m for m in placed_markers if len(m)]
    merged_markers = np.vstack(all_markers).astype(np.float32) if all_markers else np.zeros((0, 3), np.float32)
    scan = {"points": np.vstack([p[0] for p in placed]).astype(np.float32),
            "origins": np.vstack([p[1] for p in placed]).astype(np.float32),
            "frames": np.concatenate(frames).astype(np.int32), "board": np.zeros(0),
            "markers": merged_markers,
            "level": np.asarray(scans[0]["board"], float)}
    colours = _colours(scans, kept)                                            # each scan's own colour pass, if it had one
    if colours is not None:
        scan["colors"], scan["colored"] = colours
    return {"scan": scan, "fits": all_fits, "picks": picks}


def describe(result):
    """One line per added scan for the user: how well it fits and whether other fits exist."""
    lines = []
    for k, (fits, pick) in enumerate(zip(result["fits"], result["picks"])):
        a = fits[pick % len(fits)]
        doubt = (": the shape fits several ways and the details do not say which, so check it or use Pick Matching "
                 "Points") if undecided(fits, pick) else ""
        if a.turned:                                    # two sides of an object share little: judged by its outline
            lines.append(f"Scan {k + 2}: turned over, outlines match {100 * a.turned:.0f}%, "
                         f"fit {pick % len(fits) + 1} of {plausible(fits)}{doubt}")
            continue
        note = "poor fit, check the result" if a.score < GOOD_FIT else f"fit {pick + 1} of {plausible(fits)}"
        how = ", chosen by its details" if a.by_detail else ""
        lines.append(f"Scan {k + 2}: {100 * a.overlap:.0f}% overlap{how}, {note}{doubt}")
    return lines
