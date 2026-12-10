# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The body the part is made from: its frame, size, edges and the depth map of each face, plus the surfaces a body
that is no box is drawn through (sections, a freeform top, arches)."""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from scandalous.cad.describe.frame import edge_profile, fit_rrect, robust_plane, sdf_rrect

FLOOR = 1.5             # mm above the board below which points are board, not part
CELL = 0.5              # mm, the grid of each face's depth map
DENT = 0.4              # mm below a face before a cell counts as a dent
PROUD = 0.3             # mm above a face before a cell counts as an island
MIN_AREA = 6.0          # mm2: smaller spots are not candidates
REACH = 12.0            # mm below a face its map looks for the surface
FACES = ("top", "+x", "-x", "+y", "-y")
OPPOSITE = {"+x": "-x", "-x": "+x", "+y": "-y", "-y": "+y"}
DICE = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
        5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}


@dataclass
class Face:
    name: str
    n: np.ndarray               # outward normal, body coordinates
    a: np.ndarray               # the face's own x
    b: np.ndarray               # the face's own y (n x a)
    half: float                 # distance of the face from the body's centre
    sa: float                   # its size along a
    sb: float                   # and along b
    D: np.ndarray = None        # (nb, na) depth of the surface below the face per cell, nan where nothing was seen
    valid: np.ndarray = None    # cells away from the face's edges


@dataclass
class Body:
    R: np.ndarray               # columns: the body's x, y, z in the board frame
    c: np.ndarray               # its centre in the board frame
    size: np.ndarray            # w (along x), h (along y), H (along z)
    rc: float                   # radius of the vertical edges
    tilt: float                 # degrees its top is tilted to the board
    edge: dict = None           # edge_profile of the top face
    faces: dict = field(default_factory=dict)
    Q: np.ndarray = None        # the part's points in body coordinates
    painted: dict = field(default_factory=dict)     # note number -> (face, cells of its map) the user painted for it

    def local(self, P):
        return (np.asarray(P, float) - self.c) @ self.R

    def world(self, Q):
        return np.asarray(Q, float) @ self.R.T + self.c


def _faces(w, h, H):
    X, Y, Z = np.eye(3)
    return {"top": Face("top", Z, X, Y, H / 2, w, h), "+x": Face("+x", X, Y, Z, w / 2, h, H),
            "-x": Face("-x", -X, -Y, Z, w / 2, h, H), "+y": Face("+y", Y, -X, Z, h / 2, w, H),
            "-y": Face("-y", -Y, X, Z, h / 2, w, H)}


def fit_body(P, floor=FLOOR):
    """The box the part is made from: its frame, size and edges. The part's own top is the datum (a part propped on a
    marker is tilted to the board, and its faces are still square to each other)."""
    P = np.asarray(P, float)
    obj = P[P[:, 2] > floor]
    z = obj[:, 2]
    (cx, cy), (w, h), ang = cv2.minAreaRect(obj[:, :2].astype(np.float32))
    # The body's top is the largest flat level seen from above: the back of a phone, the top of a die, and for a
    # plate with things standing on it, the plate. (The most common height would be the things, when they are tall.)
    ij = np.floor((obj[:, :2] - obj[:, :2].min(0)) / CELL).astype(int)
    hm = np.zeros(ij.max(0) + 1)
    np.maximum.at(hm, (ij[:, 0], ij[:, 1]), z)
    hist, edges = np.histogram(hm[hm > 0], np.arange(floor, z.max() + 0.4, 0.2))
    hist = np.convolve(hist, np.ones(3), "same")
    Hm = edges[np.argmax(hist)] + 0.1
    t = np.radians(ang)
    d = obj[:, :2] - [cx, cy]
    inner = (np.abs(d @ [np.cos(t), np.sin(t)]) < 0.45 * w) & (np.abs(d @ [-np.sin(t), np.cos(t)]) < 0.45 * h)
    top = obj[inner & (np.abs(z - Hm) < 0.6)]                                   # that level, away from the part's edges
    pl = robust_plane(top[:, 0], top[:, 1], top[:, 2])
    Z = np.array([-pl[0], -pl[1], 1.0])
    Z /= np.linalg.norm(Z)
    X = np.array([1.0, 0, 0]) - Z * Z[0]
    X /= np.linalg.norm(X)
    R0 = np.stack([X, np.cross(Z, X), Z], axis=1)
    o = np.array([cx, cy, 0.0])
    Q = (obj - o) @ R0
    H = float(pl[0] * cx + pl[1] * cy + pl[2]) * Z[2]                          # top above the board, along the body's z
    band = Q[(Q[:, 2] > max(0.25 * H, floor)) & (Q[:, 2] < max(0.6 * H, floor + 1.0)), :2]
    foot = Q[Q[:, 2] < H + 0.5, :2]                                            # the body's own points, seen from above
    rr, _ = fit_rrect(band, around=foot[:: max(len(foot) // 50000, 1)])
    for _ in range(2):                                                         # the outside walls only: walls of holes,
        near = band[np.abs(sdf_rrect(rr, band)) < 1.0]                         # slots and notches are not the body's
        if len(near) > 200:
            rr, _ = fit_rrect(near, around=foot[:: max(len(foot) // 50000, 1)])
    ct, st = np.cos(rr[2]), np.sin(rr[2])
    R = R0 @ np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1.0]])
    c = o + R0 @ np.array([rr[0], rr[1], H / 2])
    body = Body(R, c, np.array([rr[3], rr[4], H]), float(rr[5]), float(np.degrees(np.arccos(min(Z[2], 1.0)))))
    for _ in range(2):                                                         # then each side face where its own points are
        body.Q = body.local(obj)
        body.faces = _faces(*body.size)
        for f in body.faces.values():
            _face_map(body, f, floor)
        off = {}
        for k, f in body.faces.items():                                        # the middle of the face, not its edges
            fa, fb, dep = body.Q @ f.a, body.Q @ f.b, f.half - body.Q @ f.n
            d = dep[(np.abs(fa) < 0.38 * f.sa) & (np.abs(fb) < 0.3 * f.sb) & (np.abs(dep) < 0.3)]
            off[k] = float(np.median(d)) if len(d) > 200 else 0.0
        if max(abs(v) for k, v in off.items() if k != "top") < 0.02:
            break
        body.size = body.size - [off["+x"] + off["-x"], off["+y"] + off["-y"], 0.0]
        body.c = body.c + body.R @ np.array([(off["-x"] - off["+x"]) / 2, (off["-y"] - off["+y"]) / 2, 0.0])
    f = body.faces["top"]
    fa, fb, dep = body.Q @ f.a, body.Q @ f.b, f.half - body.Q @ f.n
    de = np.minimum(f.sa / 2 - np.abs(fa), f.sb / 2 - np.abs(fb))
    m = (de > 0.2) & (de < 7) & (dep > -1) & (dep < 4)
    body.edge = edge_profile(de[m], dep[m])
    margin = max(body.edge["size"] + 0.75, 1.5)                                # the top edge's rounding is not a dent
    corner = max(body.rc + 0.75, 1.5)                                          # nor is a rounded vertical edge
    for f in body.faces.values():
        nb, na = f.D.shape
        bb, aa = np.mgrid[:nb, :na]
        da, db = (np.minimum(aa, na - 1 - aa) + 0.5) * CELL, (np.minimum(bb, nb - 1 - bb) + 0.5) * CELL
        if f.name == "top":
            f.valid = (da > margin) & (db > margin)
        else:                                                                   # the board hides the foot of a side
            f.valid = (da > corner) & ((nb - bb - 0.5) * CELL > margin) & ((bb + 0.5) * CELL > floor + 1.0)
    return body


def _cells(f, fa, fb):
    return np.floor((fa + f.sa / 2) / CELL).astype(int), np.floor((fb + f.sb / 2) / CELL).astype(int)


THIN = 0.15             # of the face's usual number of points in a cell: fewer is not a surface
STEP = 1.5              # mm of height across one cell's neighbours: a wall between two levels of an island
SUPPORT = 0.25          # of a cell's fullest 0.3 mm layer: an outer layer with fewer points than this is stray


def _face_points(body, f, c, pad=2.0):
    """Points in the column of candidate c (padded): face coordinates and depth."""
    Q = body.Q
    fa, fb, dep = Q @ f.a, Q @ f.b, f.half - Q @ f.n
    m = (fa > c.a[0] - pad) & (fa < c.a[1] + pad) & (fb > c.b[0] - pad) & (fb < c.b[1] + pad)
    return fa[m], fb[m], dep[m]


def _face_map(body, f, floor):
    """Depth of the surface below face f at each cell: the mean of the outermost layer of points there that enough
    points stand in. A few stray points above the surface (speckle, the ghost of a misplaced sweep) are fewer than the
    surface's own in that cell and are passed over; where a cell holds only a few points, they are what there is."""
    Q = body.Q
    fa, fb, dep = Q @ f.a, Q @ f.b, f.half - Q @ f.n
    na, nb = int(np.ceil(f.sa / CELL)), int(np.ceil(f.sb / CELL))
    out = 4.0 if f.name != "top" else max(4.0, float(-dep.min()) + 1.0)        # whatever stands on the top, however tall
    m = (np.abs(fa) < f.sa / 2) & (np.abs(fb) < f.sb / 2) & (dep > -out) & (dep < REACH)
    ia, ib = _cells(f, fa[m], fb[m])
    cell = np.clip(ib, 0, nb - 1) * na + np.clip(ia, 0, na - 1)
    d = dep[m]
    layer = np.floor((d + out) / 0.3).astype(np.int64)
    nl = int(layer.max()) + 1 if len(layer) else 1
    key, count = np.unique(cell * nl + layer, return_counts=True)             # sorted: by cell, then outermost layer first
    kc, kl = key // nl, key % nl
    most = np.zeros(na * nb); np.maximum.at(most, kc, count)
    ok = count >= np.maximum(SUPPORT * most[kc], np.minimum(most[kc], 3))
    first = np.full(na * nb, nl, np.int64); np.minimum.at(first, kc[ok], kl[ok])
    lo = first[cell] * 0.3 - out                                              # the outer side of that layer
    skin = (d >= lo - 1e-9) & (d < lo + 0.6)
    s = np.bincount(cell[skin], d[skin], na * nb); n = np.bincount(cell[skin], None, na * nb)
    seen = n[n > 0]
    thin = THIN * float(np.median(seen)) if len(seen) else 0.0                # a few points where a face has many: strays
    D = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(nb, na)        # over a hole, not a surface: such a
    full = (n > thin).reshape(nb, na)                                         # cell counts only at its neighbours' level
    k = ndimage.uniform_filter(full.astype(float), 7, mode="constant")
    around = ndimage.uniform_filter(np.where(full, D, 0.0), 7, mode="constant") / np.maximum(k, 1e-9)
    f.D = np.where(full | ((k > 0.1) & (np.abs(D - around) < 0.5)), D, np.nan)


# ---------------------------------------------------------------- the surfaces a body that is no box is drawn through

SECTION_STEP = 2.5      # mm of height between the outlines a "sections" body is drawn through
HARMONICS = 12          # an outline is its distance from the body's axis by angle, as this many waves round


def _waves(th):
    return np.column_stack([np.ones_like(th)] + [f(k * th) for k in range(1, HARMONICS + 1) for f in (np.cos, np.sin)])


def section_radius(sec, th, k=-1):
    """How far section k's outline is from the body's axis at the angles th (radians from the body's x)."""
    return _waves(np.asarray(th, float)) @ np.asarray(sec["coef"][k])


def _even(C):
    """Outlines one after another, evened out along the body: each wave's size follows a smooth curve through its
    neighbours' (a cubic over seven of them), which keeps a swell or a twist and drops what only one outline has."""
    from scipy.signal import savgol_filter
    C = np.asarray(C, float)
    return savgol_filter(C, 7, 3, axis=0, mode="interp") if len(C) >= 9 else C


def fit_sections(body, floor=FLOOR, step=SECTION_STEP, smooth=False):
    """A body that is no box, as outlines at one height after another: at each height the distance of the wall from
    the body's axis by angle, from the points within 0.4 mm of that height. The board hides the foot and the top edge
    is not a wall, so the lowest and highest outlines carry on the way the two next to them were going.
    -> {"z": heights from the body's centre, "coef": per height the outline's waves, "miss", "r": (least, most),
    "measured": how many heights had enough wall, "notes"}."""
    Q, H = body.Q, float(body.size[2])
    lo, hi = -H / 2 + floor + 0.6, H / 2 - 0.8
    if hi - lo < 2 * step:
        raise ValueError("the part is too low to be measured as sections: %.1f mm" % H)
    ridge = 0.02 * np.diag([0.0] + [float(k * k) for k in range(1, HARMONICS + 1) for _ in (0, 1)])
    zs, coef, miss, thin = [], [], [], 0
    for z in np.linspace(lo, hi, int(np.ceil((hi - lo) / step)) + 1):
        s = Q[np.abs(Q[:, 2] - z) < 0.4]
        r, th = np.hypot(s[:, 0], s[:, 1]), np.arctan2(s[:, 1], s[:, 0])
        seen = np.bincount(np.floor((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36, minlength=36) >= 3
        if seen.mean() < 0.85:                                                  # too little of the way round: the skin
            thin += 1                                                           # runs past this height on its neighbours
            continue
        A, w = _waves(th), np.ones(len(r))
        for _ in range(5):
            c = np.linalg.solve((A * (w * w)[:, None]).T @ A + ridge, (A * (w * w)[:, None]).T @ r)
            e = r - A @ c
            w = 1.0 / np.sqrt(1.0 + (e / 0.1) ** 2)
        ring = _waves(np.linspace(-np.pi, np.pi, 180, endpoint=False)) @ c
        if ring.min() < 0.5:
            thin += 1
            continue
        zs.append(float(z)); coef.append(c); miss.append(float(np.median(np.abs(e))))
    if len(zs) < 3:
        raise ValueError("too little of the part's sides was scanned to measure its outline at each height")
    C = _even(coef) if smooth else np.array(coef)
    foot = C[0] + (C[0] - C[1]) / (zs[1] - zs[0]) * (zs[0] + H / 2)
    head = C[-1] + (C[-1] - C[-2]) / (zs[-1] - zs[-2]) * (H / 2 - zs[-1])
    C = np.vstack([foot, C, head])
    R = _waves(np.linspace(-np.pi, np.pi, 180, endpoint=False)) @ C.T
    notes = ["%d heights had too little wall scanned: the skin runs past them on their neighbours" % thin] if thin else []
    return {"z": [-H / 2] + zs + [H / 2], "coef": [[float(v) for v in c] for c in C], "miss": float(np.median(miss)),
            "r": [float(R.min()), float(R.max())], "measured": len(zs), "notes": notes}


TOP_STEP = 2.5          # mm between the points a freeform top is drawn through


def _freeform_top(body, step=TOP_STEP):
    """The body's top as one smooth surface: heights above the top face on a grid, from the face's depth map
    (smoothed over about 1 mm, gaps filled from their neighbours), running a little past the footprint."""
    f = body.faces["top"]
    free = _free_outline(body, step)
    if free:
        return free
    Hh = -f.D
    seen = np.isfinite(Hh)
    idx = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    Hh = cv2.GaussianBlur(Hh[idx[0], idx[1]].astype(np.float32), (0, 0), 1.2 / CELL).astype(float)
    nb, na = Hh.shape
    xs = np.linspace(-f.sa / 2 - 2.0, f.sa / 2 + 2.0, int(np.ceil((f.sa + 4) / step)) + 1)
    ys = np.linspace(-f.sb / 2 - 2.0, f.sb / 2 + 2.0, int(np.ceil((f.sb + 4) / step)) + 1)
    ia = np.clip(((xs + f.sa / 2) / CELL - 0.5).round().astype(int), 0, na - 1)   # past the footprint: the edge's height
    ib = np.clip(((ys + f.sb / 2) / CELL - 0.5).round().astype(int), 0, nb - 1)
    Z = Hh[np.ix_(ib, ia)]
    return {"x": [float(v) for v in xs], "y": [float(v) for v in ys], "z": [[float(v) for v in row] for row in Z],
            "low": float(Z.min()), "high": float(Z.max())}


def _free_outline(body, step):
    """A freeform top whose body is no rounded rectangle seen from above (a bent handle, a pebble): the outline is
    then the part's own, and the surface is measured over all of it, not only over the box's top face. -> the same
    dict as _freeform_top with "outline" (points round it, body x and y), or None when the box's outline is the part's."""
    Q, (w, h, H) = body.Q, body.size
    lo = Q[:, :2].min(0) - 2 * CELL
    ij = np.floor((Q[:, :2] - lo) / CELL).astype(int)
    n = ij.max(0) + 3
    flat = ij[:, 0] * n[1] + ij[:, 1]
    hi = np.full(n[0] * n[1], -np.inf)
    np.maximum.at(hi, flat, Q[:, 2])
    near = Q[:, 2] > hi[flat] - 0.4                                             # each cell's top layer
    cnt = np.bincount(flat[near], minlength=len(hi))
    Hh = (np.bincount(flat[near], Q[near, 2], minlength=len(hi)) / np.maximum(cnt, 1)).reshape(n) - H / 2
    foot = ndimage.binary_fill_holes(ndimage.binary_closing(cnt.reshape(n) > 0, iterations=3))
    foot = ndimage.binary_opening(foot, iterations=3)                           # a thread of stray points is not outline
    lab, k = ndimage.label(foot)
    if k > 1:
        foot = lab == 1 + np.argmax(ndimage.sum(foot, lab, range(1, k + 1)))
    gx, gy = np.meshgrid(lo[0] + (np.arange(n[0]) + 0.5) * CELL, lo[1] + (np.arange(n[1]) + 0.5) * CELL, indexing="ij")
    box = sdf_rrect([0, 0, 0, w, h, body.rc], np.c_[gx.ravel(), gy.ravel()]).reshape(n) < 0
    if (foot & box).sum() > 0.93 * (foot | box).sum():
        return None
    seen = foot & (cnt.reshape(n) > 0)
    above = Hh[seen] + H                                                        # how much of the outline is still there
    falls = 1.0 - float(np.mean(above > 0.6 * np.percentile(above, 98)))        # at 0.6 of the height: walls keep it all
    idx = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    Hh = cv2.GaussianBlur(Hh[idx[0], idx[1]].astype(np.float32), (0, 0), 1.0 / CELL).astype(float)
    step = min(step, 1.5)                                                       # its sides fall steeply to the board
    ia = np.arange(0, n[0], max(int(round(step / CELL)), 1))
    ib = np.arange(0, n[1], max(int(round(step / CELL)), 1))
    Z = Hh[np.ix_(ia, ib)].T                                                   # rows along y, as the box's surface is kept
    cs, _ = cv2.findContours(cv2.resize(foot.T.astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR),
                             cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len).reshape(-1, 2) / 4.0 * CELL + lo
    k = max(len(c) // max(int(cv2.arcLength(c.astype(np.float32), True) / 2.0), 12), 1)
    sm = np.stack([ndimage.uniform_filter1d(c[:, i], 2 * k + 1, mode="wrap") for i in (0, 1)], axis=1)[::k]
    return {"x": [float(gx[i, 0]) for i in ia], "y": [float(gy[0, j]) for j in ib], "z": [[float(v) for v in row] for row in Z],
            "low": float(Z.min()), "high": float(Z.max()), "outline": [[float(a), float(b)] for a, b in sm], "falls": falls}


def _no_flat_top(body, share=0.05):
    """True when almost none of what is seen from above lies at the part's highest level: its top is a crown, not a
    face."""
    D = body.faces["top"].D
    D = D[np.isfinite(D)]
    return len(D) > 0 and float((D < np.percentile(D, 0.2) + 0.5).mean()) < share


ARCH_STEP = 2.5         # mm along the part between the arches a body that falls to the board is drawn through
ARCH_WAVES = 12


def _arch_waves(ph):
    """An arch's distance by angle: cosine waves, which all meet the board upright, and two sine waves that let each
    foot lean. A lobe that is less than half a ball still widens where it reaches the board; with cosines alone the
    skin turns upright a few millimetres up and stands inside the scan there."""
    ph = np.asarray(ph, float)
    return np.column_stack([np.cos(k * ph) for k in range(ARCH_WAVES + 1)] + [np.sin(ph), np.sin(2 * ph)])


def fit_arches(body, step=ARCH_STEP, smooth=False):
    """A body whose surface comes down to the board all round (a handle lying down, a pebble), as arches across its
    length: at one place after another along the body's x, the surface's distance from a point on the board under
    it, by angle from one side over the top to the other. An arch meets the board upright, as a rounded side does,
    so the surface is smooth to the bottom though the board hides its last 1.5 mm. The two ends close on a small
    copy of the arch next to them. -> {"x", "yc", "coef", "miss", "measured", "notes"} or None when too little is seen."""
    Q, H = body.Q, float(body.size[2])
    zb = -H / 2
    x0, x1 = np.percentile(Q[:, 0], [0.02, 99.98])
    if x1 - x0 < 4 * step:
        return None
    ridge = 0.02 * np.diag([float(k * k) for k in range(ARCH_WAVES + 1)] + [1.0, 4.0])
    xs, ycs, coef, miss, thin = [], [], [], [], 0
    for x in np.linspace(x0 + step / 2, x1 - step / 2, int(np.ceil((x1 - x0) / step))):
        s = Q[np.abs(Q[:, 0] - x) < 0.5]
        if len(s) < 60:
            thin += 1
            continue
        ylo, yhi = np.percentile(s[:, 1], [0.5, 99.5])
        yc = (ylo + yhi) / 2
        ph, r = np.arctan2(s[:, 2] - zb, s[:, 1] - yc), np.hypot(s[:, 1] - yc, s[:, 2] - zb)
        if (np.bincount(np.clip((ph / np.pi * 18).astype(int), 0, 17), minlength=18) >= 3).mean() < 0.7:
            thin += 1
            continue
        A, w = _arch_waves(ph), np.ones(len(r))
        for _ in range(5):
            c = np.linalg.solve((A * (w * w)[:, None]).T @ A + ridge, (A * (w * w)[:, None]).T @ r)
            e = r - A @ c
            w = 1.0 / np.sqrt(1.0 + (e / 0.1) ** 2)
        if (_arch_waves(np.linspace(0, np.pi, 60)) @ c).min() < 0.3:
            thin += 1
            continue
        xs.append(float(x)); ycs.append(float(yc)); coef.append(c); miss.append(float(np.median(np.abs(e))))
    if len(xs) < 4:
        return None
    C = np.array(coef)
    if smooth:
        C, ycs = _even(C), [float(v) for v in _even(np.array(ycs)[:, None])[:, 0]]
    d0, d1 = xs[0] - float(x0), float(x1) - xs[-1]                             # a rounded end: the arch shrinks as the
    ends = (0.02, 0.15, 0.5)                                                         # root of the distance from the tip
    xs = [float(x0) + k * d0 for k in ends] + xs + [float(x1) - k * d1 for k in ends[::-1]]
    ycs = [ycs[0]] * len(ends) + ycs + [ycs[-1]] * len(ends)
    C = np.vstack([np.sqrt(k) * C[0] for k in ends] + [C] + [np.sqrt(k) * C[-1] for k in ends[::-1]])
    notes = ["%d places along it had too little scanned: the skin runs past them on their neighbours" % thin] if thin else []
    return {"x": xs, "yc": ycs, "coef": [[float(v) for v in c] for c in C], "miss": float(np.median(miss)),
            "measured": len(xs) - 2 * len(ends), "notes": notes}
