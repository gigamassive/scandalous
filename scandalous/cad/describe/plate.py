# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A plate standing on a face: a slab of one thickness whose shape is its outline seen from the side.

A bracket's web, a gusset, a tool's blade or an anvil-shaped press stand on their body as a plate: two flat, parallel
faces a fixed distance apart, and between them an outline that is anything at all (a horn, a curved underside, an
opening right through). No circle or rounded rectangle says it. Here the plate's own plane is found from its two
faces (it may stand at any angle across the body and lean a little), its outline is traced from the scan seen square
to that plane, openings through it are kept, and the outline seen from above trims an end that tapers in plan. The
solid is the first outline pushed through the plate's thickness, cut to the second."""
import cv2
import numpy as np
from scipy import ndimage

from scandalous.cad.describe.frame import edge_profile

CELL_P = 0.25           # mm: the cell of the traced outlines
STATION = 4.0           # mm: the plate's faces are read place by place on a grid of this size
OPENING = 30.0          # mm2: a gap in the outline this large is an opening through the plate, a smaller one is unscanned
TRACE = 0.2             # mm: the traced outline is straightened to within this
WELD = 1.0              # mm: the plate runs this far into the face it stands on


def _frame(a, b, z):
    """The plate's own frame from the points of its column (face coordinates a, b and height z above the face):
    -> (o, e1, e2, n, thickness, stations) with o a point in its middle plane at the face, e1 along it, e2 up it,
    n square to its faces. Raises ValueError when the points are no plate."""
    ab = np.c_[a, b]
    c0 = np.median(ab, 0)
    step = max(len(ab) // 20000, 1)
    u = np.linalg.svd(ab[::step] - c0, full_matrices=False)[2][0]
    v = np.array([-u[1], u[0]])
    s, w = (ab - c0) @ u, (ab - c0) @ v
    rows = []
    si, zi = np.floor(s / STATION).astype(int), np.floor(z / STATION).astype(int)
    order = np.lexsort((zi, si))
    cuts = np.flatnonzero(np.diff(si[order]) | np.diff(zi[order])) + 1
    for g in np.split(order, cuts):
        if len(g) >= 80:                                    # the two faces: the points on each side of the middle
            mid = np.mean(np.percentile(w[g], [2, 98]))
            near, far = w[g][w[g] < mid], w[g][w[g] >= mid]
            if min(len(near), len(far)) >= 20:
                lo, hi = np.median(near), np.median(far)
                rows.append((s[g].mean(), z[g].mean(), (lo + hi) / 2, hi - lo))
    rows = np.array(rows)
    if len(rows) < 6:
        raise ValueError("too little of it was scanned to find a plate's two faces")
    t = float(np.median(rows[:, 3]))
    good = rows[np.abs(rows[:, 3] - t) < 0.1 * t + 0.2]      # where both faces were seen: not a tapering end
    if len(good) < 6 or len(good) < 0.3 * len(rows):
        raise ValueError("its two sides are not flat and parallel: not a plate")
    k = np.linalg.lstsq(np.c_[good[:, 0], good[:, 1], np.ones(len(good))], good[:, 2], rcond=None)[0]
    n = np.array([v[0] - k[0] * u[0], v[1] - k[0] * u[1], -k[1]])
    n /= np.linalg.norm(n)
    e1 = np.array([u[0], u[1], 0.0])
    e1 -= n * (e1 @ n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    if e2[2] < 0:
        n, e2 = -n, -e2
    o = np.array([c0[0] + k[2] * v[0], c0[1] + k[2] * v[1], 0.0])
    return o, e1, e2, n, float(np.median(good[:, 3])), len(good)


def _mask(x, y, lo, shape):
    """Cells that hold points of the scan, a stray point or two aside, with the gaps between scan lines closed."""
    ij = np.floor((np.c_[x, y] - lo) / CELL_P).astype(int)
    count = np.zeros(shape, np.int32)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    seen = count[count > 0]
    m = count >= max(2, 0.05 * np.median(seen)) if len(seen) else count > 0
    return ndimage.binary_closing(np.pad(m, 8), iterations=4)[8:-8, 8:-8]


def _largest(m):
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    return lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))


def _trace(m, lo, holes):
    """The outline of a mask as closed polygons in mm: -> (outer, [openings])."""
    cs, hier = cv2.findContours(m.T.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out, inner = None, []
    for c, h in zip(cs, hier[0]):
        p = cv2.approxPolyDP(c, TRACE / CELL_P, True).reshape(-1, 2).astype(float)
        if len(p) < 3:
            continue
        p = (p + 0.5) * CELL_P + lo
        if h[3] < 0:
            if out is None or len(c) > out[0]:
                out = (len(c), p)
        elif holes:
            inner.append(p)
    if out is None:
        raise ValueError("no outline could be traced")
    return out[1], inner


def measure(body, f, c, notes, ground=0.0):
    """A plate standing on face f where candidate c is. -> the item's measured fields."""
    Q = body.Q
    A, B, Z = Q @ f.a, Q @ f.b, Q @ f.n - f.half
    up = Z > max(0.5, 0.5 - ground)
    col = up & (A > c.a[0]) & (A < c.a[1]) & (B > c.b[0]) & (B < c.b[1]) & (Z > 1.0)
    if col.sum() < 500:
        raise ValueError("too little of it was scanned to find a plate")
    o, e1, e2, n, t, stations = _frame(A[col], B[col], Z[col])
    X = np.c_[A[up], B[up], Z[up]] - o
    s, h, w = X @ e1, X @ e2, X @ n
    near = np.abs(w) < t / 2 + 1.0                                             # the plate may run on past its column,
    s, h, w = s[near], h[near], w[near]                                        # over the body's edge
    lo = np.array([s.min(), min(h.min(), -WELD), w.min()]) - 2.0
    hi = np.array([s.max(), h.max(), w.max()]) + 2.0
    shape = np.ceil((hi - lo) / CELL_P).astype(int) + 1
    front = _mask(s, h, lo[[0, 1]], shape[[0, 1]])
    j0, j1, j2 = (int((v - lo[1]) / CELL_P) for v in (-WELD, 0.5, 2.0))
    front[:, j0:j1] = front[:, j1:j2].any(1)[:, None]                          # down into the face it stands on
    gaps, k = ndimage.label(~front)
    if k:
        area = ndimage.sum(~front, gaps, range(1, k + 1)) * CELL_P ** 2
        edge = set(np.unique(np.r_[gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]]))
        small = [i + 1 for i in range(k) if area[i] < OPENING and i + 1 not in edge]
        front |= np.isin(gaps, small)
    front = _largest(front)
    outline, openings = _trace(front, lo[[0, 1]], True)
    plan = _largest(ndimage.binary_fill_holes(_mask(s, w, lo[[0, 2]], shape[[0, 2]])))
    plan_outline, _ = _trace(plan, lo[[0, 2]], False)
    inside = front[np.clip(((s - lo[0]) / CELL_P).astype(int), 0, shape[0] - 1),
                   np.clip(((h - lo[1]) / CELL_P).astype(int), 0, shape[1] - 1)]
    flat = np.abs(np.abs(w[inside]) - t / 2)
    # the edges where its faces meet its rim, all round: how the face falls away towards the outline
    deep = ndimage.distance_transform_edt(front) * CELL_P
    din = deep[np.clip(((s - lo[0]) / CELL_P).astype(int), 0, shape[0] - 1),
               np.clip(((h - lo[1]) / CELL_P).astype(int), 0, shape[1] - 1)]
    din = din - CELL_P                                                         # the traced mask stands a cell proud
    band = (din > 0.35) & (din < min(7.0, 0.45 * t)) & (np.abs(w) > 0.15 * t) & (h > 8.0)     # not the rim itself
    edge = None
    if band.sum() > 300 and t > 6:
        e = edge_profile(din[band], t / 2 - np.abs(w[band]), dmax=min(7.0, 0.45 * t))
        if e["kind"] != "sharp" and 1.0 <= e["size"] < 0.4 * t:
            kind = e["kind"] if e["kind"] != "ambiguous" else ("round" if e["miss_round"] <= e["miss_chamfer"] else "chamfer")
            size = float(e["round"] if kind == "round" else e["chamfer"])
            edge = {"kind": kind, "size": size,
                    # the outline again, further in: where the edge's slope stands at each step from the face
                    "steps": [[float(d), _trace(_largest(deep > d), lo[[0, 1]], False)[0].round(3).tolist()]
                              for d in _steps(kind, size)[0][1:]]}
    span = np.flatnonzero(front.any(1))
    top = float(lo[1] + (np.flatnonzero(front.any(0)).max() + 1) * CELL_P)
    if len(openings):
        notes.append("%d opening%s through it" % (len(openings), "" if len(openings) == 1 else "s"))
    return {"c": [float(o[0]), float(o[1])], "height": top,
            "plate": {"o": [float(v) for v in o], "e1": [float(v) for v in e1], "n": [float(v) for v in n],
                      "thickness": t, "length": float((span.max() - span.min() + 1) * CELL_P),
                      "turn": float(np.degrees(np.arctan2(e1[1], e1[0]))), "lean": float(np.degrees(np.arcsin(abs(n[2])))),
                      "outline": outline.round(3).tolist(), "openings": [p.round(3).tolist() for p in openings],
                      "plan": plan_outline.round(3).tolist(), "stations": stations, "edge": edge},
            "miss": float(np.median(flat)) if len(flat) else 0.0}


def _steps(kind, size):
    """An edge's slope from the plate's rim to its face as straight steps: -> (how far in from the outline, how far
    below the face) at each, from the rim (0, size) to the face (size, 0). A chamfer is one step, a round three."""
    if kind == "chamfer":
        return [0.0, size], [size, 0.0]
    th = np.radians([0.0, 30.0, 60.0, 90.0])
    return [float(v) for v in size * (1 - np.cos(th))], [float(v) for v in size * (1 - np.sin(th))]


def solid(f, it):
    """The plate as a cadquery solid standing on face f: its outline pushed through its thickness, cut to its plan."""
    import cadquery as cq
    p = it["plate"]
    vec = lambda q: f.a * q[0] + f.b * q[1] + f.n * q[2]
    o, e1, n = f.n * f.half + vec(p["o"]), vec(p["e1"]), vec(p["n"])
    e2 = np.cross(n, e1)
    t, edge = p["thickness"], p.get("edge")
    poly = lambda wp, pts: wp.polyline([tuple(q) for q in pts]).close()
    at = lambda off, flip=1: cq.Workplane(cq.Plane(origin=tuple(o + n * off), xDir=tuple(e1 * flip), normal=tuple(n * flip)))
    mirror = lambda pts, flip: [(q[0] * flip, q[1]) for q in pts]             # the same outline seen from the other side
    core = t / 2 - (edge["size"] if edge else 0.0)
    s = poly(at(0.0), p["outline"]).extrude(core, both=True)
    if edge:                                                                   # the slope, a step at a time, on both faces
        try:
            ins, below = _steps(edge["kind"], edge["size"])
            rings = [p["outline"]] + [ring for _, ring in edge["steps"]]
            for k in range(len(ins) - 1):
                rise = below[k] - below[k + 1]
                lean = float(np.degrees(np.arctan2(ins[k + 1] - ins[k], rise)))
                for flip in (1, -1):
                    s = s.union(poly(at(flip * (t / 2 - below[k]), flip), mirror(rings[k], flip)).extrude(rise, taper=lean))
        except Exception:                                                      # the kernel could not: square edges
            s = poly(at(0.0), p["outline"]).extrude(t / 2, both=True)
    reach = t + 10.0
    for hole in p["openings"]:
        s = s.cut(poly(at(0.0), hole).extrude(reach, both=True))
    above = cq.Workplane(cq.Plane(origin=tuple(o), xDir=tuple(e1), normal=tuple(e2)))     # its y is -n
    tall = it["height"] + 10.0
    return s.intersect(poly(above, [(q[0], -q[1]) for q in p["plan"]]).extrude(tall, both=True))
