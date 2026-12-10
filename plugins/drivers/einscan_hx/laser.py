# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-line laser reconstruction for one stereo frame pair.

Per image row, laser peaks are found and refined to sub-pixel by centroid, then grouped into line segments (`peaks`).
Peak coordinates are undistorted and rectified point-wise, with no image remap. Each left segment is paired with a
right segment: by a vote on depth inside the working range (`reconstruct`), or by the calibrated laser planes
(`reconstruct_fans`, `reconstruct_planes`). Pairs are triangulated with the rectified Q matrix.
Output points are in the left camera frame, mm.
"""
import cv2
import numpy as np

from .ccf import stereo

SIZE = (1280, 1024)


class StereoRig:
    def __init__(self, left, right, zmin=250.0, zmax=800.0):
        self.L, self.R = left, right
        Rr, t = stereo(left, right)
        self.R1, self.R2, self.P1, self.P2, self.Q, _, _ = cv2.stereoRectify(
            left.K, left.dist, right.K, right.dist, SIZE, Rr, t.reshape(3, 1), flags=0, alpha=1)
        self.zmin, self.zmax = zmin, zmax

    def rectify_pts(self, pts, cam):
        if len(pts) == 0:
            return pts.reshape(0, 2)
        c, R, P = (self.L, self.R1, self.P1) if cam == 0 else (self.R, self.R2, self.P2)
        return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float32), c.K, c.dist, R=R, P=P).reshape(-1, 2)

    def to3d(self, xl, y, disp):
        """Triangulate from rectified coordinates; returns points in the ORIGINAL left camera frame (mm)."""
        v = np.c_[xl, y, disp, np.ones_like(xl)] @ self.Q.T
        X_rect = v[:, :3] / v[:, 3:4]
        return X_rect @ self.R1          # R1 maps left-camera -> rectified; transpose back

    def depth(self, disp):
        """Depth along the rectified optical axis (used only for range gating)."""
        q = self.Q
        return q[2, 3] / (q[3, 2] * disp + q[3, 3])


def peaks(img, thr=60, half=3, min_len=15, contrast=40, void=None, tidy=True):
    """Return (points Nx2 float32 [x, y], segment_id N int) of sub-pixel laser centres.

    A peak must be a local maximum along x, brighter than `thr`, and `contrast` above the local background (21-px
    median), which rejects lit-but-flat regions and noise. Segments of fewer than `min_len` centres are dropped.

    void: bool image of pixels that hold no laser light by construction (blanked markers). A centre whose window
    reaches into it is dropped: its centroid would be pulled away from the void by a pixel or two (1-2 mm at 45 cm).
    """
    img = np.asarray(img)
    f = img.astype(np.float32)
    bg = cv2.medianBlur(np.ascontiguousarray(img), 21).astype(np.float32)
    good = (f > thr) & (f - bg > contrast)
    mask = good.astype(np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(mask, np.ones((3, 3), np.uint8)), connectivity=8)
    # local maxima along x
    left = np.zeros_like(f); left[:, 1:] = f[:, :-1]
    right = np.zeros_like(f); right[:, :-1] = f[:, 1:]
    ys, xs = np.nonzero(good & (f >= left) & (f > right))
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, int)
    offs = np.arange(-half, half + 1)
    cols = np.clip(xs[:, None] + offs[None, :], 0, img.shape[1] - 1)
    w = f[ys[:, None], cols] - bg[ys, xs][:, None]
    w = np.clip(w, 0, None)
    xsub = xs + (w * offs).sum(1) / np.maximum(w.sum(1), 1e-6)
    seg = lab[ys, xs]
    counts = np.bincount(seg, minlength=n)
    keep = (seg > 0) & (counts[seg] >= min_len)
    if void is not None:
        k = 2 * (half + 1) + 1
        keep &= cv2.dilate(np.asarray(void, np.uint8), np.ones((k, k), np.uint8))[ys, xs] == 0
    P, seg = np.c_[xsub[keep], ys[keep]], seg[keep]
    if tidy and len(P):
        P, seg = tidy_lines(P, seg, min_len)
    return P.astype(np.float32), seg


TIDY_WINDOW, TIDY_DROP = 11, 0.6       # rows of the local fit; px from it beyond which a centre is dropped


def tidy_lines(P, seg, min_len=15, window=TIDY_WINDOW, drop=TIDY_DROP):
    """One smooth centre per row and line. P: (N,2) [x, y] centres, seg: line ids. -> (P, seg) of the kept centres.

    A row with several centres in one line (two maxima in one bright run, or a glint beside the line) keeps the one
    that continues the line from the settled rows within 3 rows of it, and none when no centre does. A parabola is
    then fitted through the rows within +-`window`//2 of every centre; a centre further than `drop` px from its fit
    is dropped, and the fitted value replaces the measured one. Lines left with fewer than `min_len` centres are
    dropped. One pixel is about 0.9 mm of depth at 45 cm, and pairing interpolates a line across its rows.
    """
    order = np.lexsort((P[:, 0], P[:, 1], seg))
    P, seg = P[order].astype(np.float64), seg[order]
    key = seg.astype(np.float64) * 4096 + P[:, 1]              # sorted; rows of one line are 1 apart
    same = key[1:] == key[:-1]
    settled = np.ones(len(P), bool)
    settled[1:] &= ~same
    settled[:-1] &= ~same
    open_ = ~settled
    for _ in range(64):
        if not open_.any() or not settled.any():
            break
        k1, x1 = key[settled], P[settled, 0]
        cand = np.nonzero(open_)[0]
        i = np.searchsorted(k1, key[cand])
        lo, hi = np.clip(i - 1, 0, len(k1) - 1), np.clip(i, 0, len(k1) - 1)
        dlo, dhi = np.abs(k1[lo] - key[cand]), np.abs(k1[hi] - key[cand])
        guess = np.where(dlo <= dhi, x1[lo], x1[hi])
        err = np.where(np.minimum(dlo, dhi) <= 3, np.abs(P[cand, 0] - guess), np.inf)
        rows, inv = np.unique(key[cand], return_inverse=True)
        best = np.full(len(rows), np.inf)
        np.minimum.at(best, inv, err)
        win = (err == best[inv]) & (err <= 2 * drop)
        if not win.any():
            break
        first = np.zeros(len(cand), bool)                       # an exact tie: one winner per row
        first[np.unique(np.where(win, inv, -1), return_index=True)[1]] = True
        win &= first
        done_rows = np.isin(inv, inv[win])
        settled[cand[win]] = True
        open_[cand[done_rows]] = False
    P, seg, key = P[settled], seg[settled], key[settled]
    if len(P) == 0:
        return P, seg
    keep = np.ones(len(P), bool)
    x = P[:, 0].copy()
    half = window // 2
    offs = np.arange(-half, half + 1)
    for _ in range(2):                                          # fit, drop what is far off, fit again
        idx = np.nonzero(keep)[0]
        k, v = key[idx], P[idx, 0]
        j = np.clip(np.arange(len(idx))[:, None] + offs[None], 0, len(idx) - 1)
        t = k[j] - k[:, None]                                   # row offsets; other lines are thousands away
        w = (np.abs(t) <= half + 3).astype(np.float64)
        w[:, half] = 1.0
        dup = np.zeros_like(w, bool)                            # clipped indices repeat at the ends of the array
        dup[:, 1:] = j[:, 1:] == j[:, :-1]
        w[dup] = 0.0
        enough = w.sum(1) >= 5
        A = np.stack([np.ones_like(t), t, t * t], -1)
        AtA = np.einsum("nk,nki,nkj->nij", w, A, A) + np.eye(3) * 1e-9
        Atb = np.einsum("nk,nki,nk->ni", w, A, v[j])
        fit = np.where(enough, np.linalg.solve(AtA, Atb[:, :, None])[:, 0, 0], v)
        bad = np.abs(v - fit) > drop
        x[idx] = fit
        if not bad.any():
            break
        keep[idx[bad]] = False
    P[:, 0] = x
    P, seg = P[keep], seg[keep]
    counts = np.bincount(seg)
    long_enough = counts[seg] >= min_len
    return P[long_enough], seg[long_enough]



def reconstruct(rig, left_img, right_img, thr=60, max_dy=0.75, return_segments=False):
    pl, sl = peaks(left_img, thr)
    pr, sr = peaks(right_img, thr)
    if len(pl) == 0 or len(pr) == 0:
        return np.zeros((0, 3))
    rl, rr = rig.rectify_pts(pl, 0), rig.rectify_pts(pr, 1)
    # right segments as y-sorted polylines in rectified coordinates
    right_segs = {}
    for s in np.unique(sr):
        p = rr[sr == s]
        o = np.argsort(p[:, 1])
        right_segs[s] = p[o]
    out, seg_ids = [], []
    for s in np.unique(sl):
        p = rl[sl == s]
        best, best_votes, second = None, 0, 0
        for t, q in right_segs.items():
            if q[-1, 1] < p[:, 1].min() or q[0, 1] > p[:, 1].max():
                continue
            # interpolate right x at each left y (only inside the right segment's y span, with a nearby sample)
            inside = (p[:, 1] >= q[0, 1]) & (p[:, 1] <= q[-1, 1])
            if inside.sum() < 5:
                continue
            idx = np.searchsorted(q[:, 1], p[inside, 1]).clip(1, len(q) - 1)
            gap = np.minimum(np.abs(q[idx, 1] - p[inside, 1]), np.abs(q[idx - 1, 1] - p[inside, 1]))
            xr = np.interp(p[inside, 1], q[:, 1], q[:, 0])
            disp = p[inside, 0] - xr
            z = rig.depth(disp)
            ok = (gap < max_dy * 4) & (z > rig.zmin) & (z < rig.zmax)
            votes = int(ok.sum())
            if votes > best_votes:
                second, best_votes, best = best_votes, votes, (p[inside][ok], disp[ok])
            elif votes > second:
                second = votes
        if best is None or best_votes < 10 or best_votes < 1.5 * second:
            continue  # ambiguous or unmatched
        pts, disp = best
        out.append(rig.to3d(pts[:, 0], pts[:, 1], disp))
        seg_ids.append(np.full(len(pts), s))
    P = np.vstack(out) if out else np.zeros((0, 3))
    if return_segments:
        return P, (np.concatenate(seg_ids) if seg_ids else np.zeros(0, int))
    return P


def reconstruct_fans(rig, fans, left_img, right_img, thr=25, contrast=15, min_len=20, tol_mm=2.5, margin=3.0,
                     return_info=False, voids=(None, None)):
    """Pair laser lines using the calibrated fan models (no depth window needed).

    For each left segment, every right segment that overlaps it in rectified rows is a hypothesis; its triangulated
    points are scored by their distance to the nearest plane of the active fan. The best hypothesis is accepted when its
    median distance is < tol_mm and the runner-up is `margin` times worse. The active fan is chosen per frame.
    Thresholds are low (25/15) because on dark surfaces at ~45 cm the lines peak at only 25-40 grey levels; the fan
    fit rejects whatever noise that admits.
    """
    pl, sl = peaks(left_img, thr, min_len=min_len, contrast=contrast, void=voids[0])
    pr, sr = peaks(right_img, thr, min_len=min_len, contrast=contrast, void=voids[1])
    if len(pl) == 0 or len(pr) == 0:
        return (np.zeros((0, 3)), {}) if return_info else np.zeros((0, 3))
    rl, rr = rig.rectify_pts(pl, 0), rig.rectify_pts(pr, 1)
    right_segs = {}
    for s in np.unique(sr):
        p = rr[sr == s]; right_segs[s] = p[np.argsort(p[:, 1])]
    hyps = []   # (left seg, pts, disp) per candidate
    for s in np.unique(sl):
        p = rl[sl == s]
        cands = []
        for q in right_segs.values():
            inside = (p[:, 1] >= q[0, 1]) & (p[:, 1] <= q[-1, 1])
            if inside.sum() < 8:
                continue
            xr = np.interp(p[inside, 1], q[:, 1], q[:, 0])
            disp = p[inside, 0] - xr
            z = rig.depth(disp)
            ok = (z > rig.zmin) & (z < rig.zmax)
            if ok.sum() < 8:
                continue
            X = rig.to3d(p[inside][ok, 0], p[inside][ok, 1], disp[ok])
            cands.append(X)
        hyps.append((s, cands))
    best_total, best = -1, None
    for key, fan in fans.items():
        out, n_ok, used, seg_planes = [], 0, {}, []
        for s, cands in hyps:
            scored = []
            for X in cands:
                j, dist = fan.index_residual(X)
                fin = np.isfinite(dist)
                if fin.mean() < 0.8:
                    continue
                jm = int(np.bincount(j[fin] - fan.jmin).argmax() + fan.jmin)
                scored.append((float(np.median(dist[fin])), jm, X))
            scored.sort(key=lambda c: c[0])
            if not scored:
                continue
            r0 = scored[0][0]; r1 = scored[1][0] if len(scored) > 1 else np.inf
            if r0 < tol_mm and r1 > margin * max(r0, 0.3):
                _, jm, X = scored[0]
                j, dist = fan.index_residual(X)
                X = X[(dist < tol_mm * 2) & (j == jm)]
                used.setdefault(jm, []).append(X)
        # one plane cannot produce two separate lines at different depths: keep the larger group per plane index
        for jm, Xs in used.items():
            if len(Xs) > 1:
                zs = [np.median(X[:, 2]) for X in Xs]
                if max(zs) - min(zs) > 30:
                    Xs = [max(Xs, key=len)]
            for X in Xs:
                out.append(X); seg_planes.append(jm); n_ok += len(X)
        if n_ok > best_total:
            best_total, best = n_ok, (key, out, seg_planes)
    key, out, seg_planes = best
    P = np.vstack(out) if out else np.zeros((0, 3))
    info = {"fan": key, "segments": len(out), "lines": [(j, float(np.median(X[:, 2])), len(X)) for j, X in zip(seg_planes, out)]}
    return (P, info) if return_info else P


def _x_at_rows(q, rows):
    """x of segment q (sorted by y) at the given rows."""
    return np.interp(rows, q[:, 1], q[:, 0])


def reconstruct_planes(rig, fans, left_img, right_img, thr=25, contrast=15, min_len=20, tol_in=1.0, min_inliers=15,
                       seeds=4, same_plane_mm=30.0, min_unverified=150, return_info=False, voids=(None, None)):
    """Pair laser lines with explicit calibrated planes and a per-frame ordering constraint.

-> points (N,3), mm, left camera frame; with return_info also {"fan", "segments", "lines"}. Each (left, right)
    segment overlap is a candidate; its support for a plane is its number of points within `tol_in` mm of it. Planes are
    assigned to left segments best-first from each of the top `seeds` candidates; the most support wins. A candidate is
    admitted only if its line and every accepted line sharing rows with it lie left to right in the order of their plane
    indices. `same_plane_mm` and `min_unverified` cover what that check cannot (see `consistent`).
    """
    pl, sl = peaks(left_img, thr, min_len=min_len, contrast=contrast, void=voids[0])
    pr, sr = peaks(right_img, thr, min_len=min_len, contrast=contrast, void=voids[1])
    empty = (np.zeros((0, 3)), {}) if return_info else np.zeros((0, 3))
    if len(pl) == 0 or len(pr) == 0:
        return empty
    rl, rr = rig.rectify_pts(pl, 0), rig.rectify_pts(pr, 1)
    lsegs = {s: rl[sl == s][np.argsort(rl[sl == s][:, 1])] for s in np.unique(sl)}
    rsegs = [rr[sr == s][np.argsort(rr[sr == s][:, 1])] for s in np.unique(sr)]
    tri = {}   # left seg -> list of X (one per right partner)
    for s, p in lsegs.items():
        out = []
        for q in rsegs:
            ins = (p[:, 1] >= q[0, 1]) & (p[:, 1] <= q[-1, 1])
            if ins.sum() < min_inliers:
                continue
            disp = p[ins, 0] - _x_at_rows(q, p[ins, 1])
            z = rig.depth(disp)
            ok = (z > rig.zmin) & (z < rig.zmax)
            if ok.sum() < min_inliers:
                continue
            out.append(rig.to3d(p[ins][ok, 0], p[ins][ok, 1], disp[ok]))
        tri[s] = out
    best = None
    for key, fan in fans.items():
        P = fan.P
        cands = []   # (support, resid, seg, j, X_inliers)
        for s, Xs in tri.items():
            per_j = {}
            for X in Xs:
                D = np.abs(X @ P[:, :3].T + P[:, 3][None, :])
                for j in range(len(P)):
                    m = D[:, j] < tol_in
                    n = int(m.sum())
                    if n >= min_inliers and n >= 0.5 * len(X) and n > per_j.get(j, (0,))[0]:
                        per_j[j] = (n, float(np.median(D[m, j])), s, j, X[m])
            cands += per_j.values()
        cands.sort(key=lambda c: (-c[0], c[1]))

        def consistent(c, chosen):
            s, j = c[2], c[3]
            p = lsegs[s]
            verified = False
            for d in chosen:
                if d[2] == s:
                    return False
                if d[3] == j and abs(np.median(c[4][:, 2]) - np.median(d[4][:, 2])) > same_plane_mm:
                    return False                  # one plane, two lines at different depths: one is a mispair
                q = lsegs[d[2]]
                lo, hi = max(p[0, 1], q[0, 1]), min(p[-1, 1], q[-1, 1])
                if hi - lo < 5:
                    if d[3] == j:
                        verified = True           # continuation of an accepted line on the same plane and depth
                    continue                      # no shared rows: no ordering information
                rows = np.linspace(lo, hi, 5)
                dx = np.median(_x_at_rows(p, rows) - _x_at_rows(q, rows))
                if j == d[3] or np.sign(dx) != np.sign(j - d[3]):
                    return False
                verified = True
            # no accepted line shares rows with it, so nothing verified the order: it needs more support
            return verified or c[0] >= min_unverified

        for seed in cands[:seeds]:
            chosen = [seed]
            for c in cands:
                if c is not seed and consistent(c, chosen):
                    chosen.append(c)
            total = sum(c[0] for c in chosen)
            if best is None or total > best[0]:
                best = (total, key, chosen)
    if best is None:
        return empty
    _, key, chosen = best
    out = [c[4] for c in chosen]
    Pts = np.vstack(out)
    info = {"fan": key, "segments": len(out), "lines": [(c[3], float(np.median(c[4][:, 2])), c[0]) for c in chosen]}
    return (Pts, info) if return_info else Pts
