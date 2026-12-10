# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Remove points that other frames looked straight through.

    keep = seen_through(points, origins)        # False: carved away

A laser line paired with the wrong line gives points a few millimetres off the real surface, in frame after frame, so
they pass a multi-frame support check. Sight gives them away: every measurement says the space between the scanner and
its point was empty. A point that many such lines pass through, on their way to a surface far more measurements agree
on, is not there; nor is a point whose own line of sight passes through such a surface."""
import numpy as np

CELL = 0.5          # mm, the grid in which sight lines and points are counted
CLEAR = 0.75        # mm in front of a measured point where its sight line starts to count (measurement noise)
REACH = 80.0        # mm of each sight line that is followed back towards the scanner
RATIO, FLOOR = 3.0, 3   # carved when sight lines through a cell outnumber its own points by RATIO, plus FLOOR


def _keys(X, lo, span):
    ijk = np.floor((X - lo) / CELL).astype(np.int64)
    ok = ((ijk >= 0) & (ijk < span)).all(1)
    return (ijk[:, 0] * span[1] + ijk[:, 1]) * span[2] + ijk[:, 2], ok


def seen_through(points, origins, cell=CELL, clear=CLEAR, reach=REACH, ratio=RATIO, floor=FLOOR, max_rays=200_000):
    """-> keep mask (N,). points, origins: (N,3) measured points and the scanner position that measured each."""
    P, O = np.asarray(points, np.float64), np.asarray(origins, np.float64)
    if len(P) == 0 or len(O) != len(P):
        return np.ones(len(P), bool)
    lo = P.min(0) - cell
    span = np.floor((P.max(0) + cell - lo) / cell).astype(np.int64) + 1
    key, _ = _keys(P, lo, span)
    cells, inv, own = np.unique(key, return_inverse=True, return_counts=True)
    step = max(1, len(P) // max_rays)                       # every step-th measurement casts a sight line
    Pr, Or = P[::step], O[::step]
    D = Or - Pr
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
    # A line that skims along a surface to a point further on passes through that surface's own cells. Only a line
    # that ends well behind a cell's local plane says the cell is empty.
    from scandalous.scanning.live_shade import normals
    C = np.stack([np.bincount(inv.ravel(), P[:, a], len(cells)) for a in range(3)], 1) / own[:, None]
    N = normals(C, C)
    ray = np.arange(len(Pr))
    mine = inv.ravel()[::step]                              # the cell each sight line ends in
    blocked = np.zeros(len(Pr), bool)
    pairs = []
    for s in np.arange(clear, reach, cell):
        k, ok = _keys(Pr + s * D, lo, span)
        j = np.searchsorted(cells, k[ok])
        j[j == len(cells)] = 0
        hit = cells[j] == k[ok]
        j, r = j[hit], ray[ok][hit]
        behind = np.abs(np.einsum("ni,ni->n", C[j] - Pr[r], N[j])) >= clear
        pairs.append(j[behind] * len(Pr) + r[behind])
        # the other way round: a point measured through a far better backed surface lies behind a wall
        blocked[r[behind & (own[j] > ratio * own[mine[r]] + floor)]] = True
    pair = np.unique(np.concatenate(pairs)) if pairs else np.zeros(0, np.int64)
    through = np.bincount(pair // len(Pr), minlength=len(cells)) * step      # each line counts once per cell
    carved = through > ratio * own + floor
    carved |= np.bincount(mine, blocked, len(cells)) > 0.5 * np.bincount(mine, minlength=len(cells)).clip(1)
    return ~carved[inv.ravel()]
