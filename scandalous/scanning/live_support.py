# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Live multi-frame support for the 3D view: show a laser point only once other passes have confirmed it.

The cheap, display-only version of scandalous.scanning.recon.multi_frame_support. Space is split into `cell` mm cells;
a cell counts one visit per frame that hits it, `min_gap` frames or more after its last counted visit, and a point
is confirmed once its cell has `min_frames` visits. Lines paired with the wrong neighbour land on the same wrong
sheet at every pass, so each frame also walks rays back from its confirmed points towards the scanner: a cell looked
through `min_through` times, and as often as it was hit, is not confirmed. `fresh` thins what is drawn.
"""
import numpy as np

_BIAS = 1 << 20              # cell coordinates are packed as three 21-bit fields: +-1M cells (+-1.5 km at 1.5 mm)


class LiveSupport:
    RAYS = 150               # rays walked back per frame
    NEAR, FAR = 6.0, 120.0   # mm before the surface a ray is walked: not the surface's own cells, not the whole way
    CLEAR = 50.0             # mm in front of the scanner left alone

    def __init__(self, cell=1.5, min_frames=3, min_gap=20, dot=0.5, min_through=3):
        self.cell, self.min_frames, self.min_gap = float(cell), int(min_frames), int(min_gap)
        self.min_through = int(min_through)
        self.through = np.zeros(4096, np.int32)            # passes that looked through the cell at a surface behind it
        self.looked = np.full(4096, np.iinfo(np.int64).min // 2, np.int64)     # frame of the last look that counted
        self.dot = float(dot)                              # mm: the cell that gets one drawn point
        self._drawn = set()                                # packed dot-cell keys that have their point
        self._index = {}                                   # packed cell key -> row in counts/last
        self.counts = np.zeros(4096, np.int32)
        self.last = np.full(4096, np.iinfo(np.int64).min // 2, np.int64)
        self._offset = 0                                   # keeps frame numbers increasing when a new source restarts at 0
        self._prev = None

    @property
    def n_cells(self):
        return len(self._index)

    def _frame(self, frame_id):
        if self._prev is not None and frame_id + self._offset <= self._prev:
            self._offset = self._prev + self.min_gap - frame_id
        self._prev = frame_id + self._offset
        return self._prev

    def add(self, P, frame_id, origin=None):
        """Count one frame's points (Nx3 mm, one frame). origin: where the scanner was, when that is known: the frame
        then also counts the cells it looked through. -> the cell row of every point, for confirmed()."""
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) == 0:
            return np.zeros(0, np.int64)
        f = self._frame(int(frame_id))
        ijk = np.floor(P / self.cell).astype(np.int64) + _BIAS
        keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
        uk, inv = np.unique(keys, return_inverse=True)
        index = self._index
        rows = np.fromiter((index.setdefault(k, len(index)) for k in uk.tolist()), np.int64, len(uk))
        if len(index) > len(self.counts):
            grow = max(len(index), 2 * len(self.counts)) - len(self.counts)
            self.counts = np.concatenate([self.counts, np.zeros(grow, np.int32)])
            self.last = np.concatenate([self.last, np.full(grow, np.iinfo(np.int64).min // 2, np.int64)])
            self.through = np.concatenate([self.through, np.zeros(grow, np.int32)])
            self.looked = np.concatenate([self.looked, np.full(grow, np.iinfo(np.int64).min // 2, np.int64)])
        visit = rows[f - self.last[rows] >= self.min_gap]
        self.counts[visit] += 1
        self.last[visit] = f
        rows = rows[inv.reshape(-1)]
        if origin is not None:
            sure = self.confirmed(rows)                     # a point nobody has confirmed vouches for nothing
            if sure.any():
                self._look_through(P[sure], np.asarray(origin, float).reshape(3), f)
        return rows

    def _look_through(self, P, origin, f):
        q = P[np.linspace(0, len(P) - 1, min(self.RAYS, len(P))).astype(np.int64)]
        d = origin - q
        far = np.linalg.norm(d, axis=1, keepdims=True)
        d = d / np.maximum(far, 1e-9)
        steps = np.arange(self.NEAR, self.FAR, self.cell)
        X = (q[:, None] + steps[None, :, None] * d[:, None])[steps[None] < far - self.CLEAR]
        ijk = np.floor(X / self.cell).astype(np.int64) + _BIAS
        index = self._index
        seen = np.array([index[k] for k in np.unique((ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]).tolist()
                         if k in index], np.int64)
        seen = seen[f - self.looked[seen] >= self.min_gap]   # once a pass, as a hit is counted
        self.through[seen] += 1
        self.looked[seen] = f

    def fresh(self, P):
        """Bool mask over one frame's points: True for the first point in each `dot` cell that has no point yet."""
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) == 0:
            return np.zeros(0, bool)
        ijk = np.floor(P / self.dot).astype(np.int64) + _BIAS
        keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
        uk, first = np.unique(keys, return_index=True)
        new = np.fromiter((k not in self._drawn for k in uk.tolist()), bool, len(uk))
        self._drawn.update(uk[new].tolist())
        keep = np.zeros(len(P), bool)
        keep[first[new]] = True
        return keep

    def coarsen(self, chunks, prefer=None, factor=2 ** 0.5):
        """Thin what is drawn evenly: the dot cell grows by `factor` (a surface then keeps about half its points) and
        each new cell keeps one of the points drawn so far. chunks: the drawn points, as a list of (n_i, 3);
        prefer: a bool mask for each chunk (or None), points to keep ahead of the others in their cell (the
        confirmed ones). Frames added afterwards are thinned to the same cell. -> a keep mask for each chunk."""
        self.dot *= float(factor)
        sizes = [len(C) for C in chunks]
        if not sum(sizes):
            self._drawn = set()
            return [np.zeros(n, bool) for n in sizes]
        P = np.vstack([np.asarray(C, float).reshape(-1, 3) for C in chunks])
        ijk = np.floor(P / self.dot).astype(np.int64) + _BIAS
        keys = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
        order = np.arange(len(keys))
        if prefer is not None:
            first = np.concatenate([np.ones(n, bool) if m is None else np.asarray(m, bool) for m, n in zip(prefer, sizes)])
            order = np.argsort(~first, kind="stable")           # preferred points first, each group in drawing order
        uk, at = np.unique(keys[order], return_index=True)
        keep = np.zeros(len(keys), bool)
        keep[order[at]] = True
        self._drawn = set(uk.tolist())
        return np.split(keep, np.cumsum(sizes)[:-1])

    def confirmed(self, rows):
        """Bool mask over cell rows returned by add(): True where the cell has min_frames visits and has not been
        looked through as often as it was hit."""
        rows = np.asarray(rows, np.int64)
        hits, through = self.counts[rows], self.through[rows]
        return (hits >= self.min_frames) & ~((through >= self.min_through) & (through >= hits))
