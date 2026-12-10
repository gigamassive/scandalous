# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solid: the fitted description as a cadquery shape in the board frame, how well the scan fits it (grade), and
where it misses (the miss maps). build loops the registry over the body's shape and its features; the per-kind
solids the registry calls are the helpers at the bottom."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import cv2

from scandalous.cad.describe.body import CELL, FLOOR, MIN_AREA, REACH, Face, _cells, _waves
from scandalous.cad.describe.features import profile_runs

MISS_TOL, MISS_FULL = 0.15, 1.0     # mm: a miss under MISS_TOL is grey, the colour is full at MISS_FULL
MISS_OUT, MISS_IN, MISS_OK, MISS_UNSEEN = (230, 60, 50), (50, 110, 235), (165, 170, 178), (70, 70, 76)     # RGB


def build(fit):
    """The fitted description as a cadquery solid in the board frame."""
    import cadquery as cq
    body = fit["_body"]
    w, h, H = body.size
    e = fit["body"]["edges"]
    top, sections = fit["body"].get("top"), fit["body"].get("sections")
    shape = fit["body"].get("shape", "box")
    from scandalous.cad.describe.features import kind
    k = kind(shape)
    s = k.build_body(fit, body)
    if top:
        e = dict(e, kind="sharp")

    def treat(wp, size):
        return wp.fillet(size) if e["kind"] == "round" else wp.chamfer(size)
    size = min(e.get("size", 0.0), 0.45 * min(w, h, H))
    broken = e["kind"] in ("round", "chamfer") and size > 0.15
    # every edge alike (a die) only when the vertical edges measure the same treatment: a chamfer c read as a round
    # is about 1.5 c. Otherwise the vertical edges keep their own radius (a phone's corners).
    alike = broken and e.get("where") == "all" and (abs(body.rc - size) < 0.35 * size if e["kind"] == "round"
                                                     else abs(body.rc - 1.47 * size) < 0.5 * size)
    if top or sections:
        pass
    elif alike:
        s = treat(s.edges(), size)
    else:
        if body.rc > 0.2:
            s = s.edges("|Z").fillet(min(body.rc, 0.49 * min(w, h)))
        if broken:
            s = treat(s.faces(">Z").edges(), size)
            if e.get("where") == "all":
                try:
                    s = treat(s.faces("<Z").edges(), min(size, 0.45 * H))
                except Exception:                                               # the kernel could not: the foot stays sharp
                    pass

    fit["skipped"] = []
    from scandalous.cad.describe.features import kind
    for feat in fit["features"]:
        for it in feat["items"] + feat.get("unseen", []):
            try:
                f = body.faces.get(it["face"]) or Face("bottom", -np.eye(3)[2], np.eye(3)[0], -np.eye(3)[1], H / 2, w, h)
                k = kind(feat["kind"])
                if k.sort == "out":                                             # stands above the face: unioned on
                    s = s.union(k.build(f, it, feat, size=(w, h, H)))
                else:                                                           # into the face: cut out
                    s = s.cut(k.build(f, it, feat, size=(w, h, H)))
            except Exception as exc:                                            # one feature the kernel cannot build
                fit["skipped"].append("%s on face %s could not be built (%s)" % (feat["name"], it["face"], type(exc).__name__))
    from scipy.spatial.transform import Rotation
    rv = Rotation.from_matrix(body.R).as_rotvec()
    ang = float(np.linalg.norm(rv))
    shape = s.val()
    if ang > 1e-9:
        shape = shape.rotate(cq.Vector(0, 0, 0), cq.Vector(*(rv / ang)), np.degrees(ang))
    return shape.translate(cq.Vector(*body.c))


def surface_samples(shape, spacing=0.1, seed=0, normals=False):
    """Points spread evenly over a cadquery shape's surface. normals=True: -> (points, the outward normal at each)."""
    V, T = shape.tessellate(0.01, 0.05)
    V, T = np.array([[v.x, v.y, v.z] for v in V]), np.array(T)
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
    rng = np.random.default_rng(seed)
    n = int(area.sum() / spacing ** 2)
    k = rng.choice(len(T), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    Q = (1 - s)[:, None] * A[k] + (s * (1 - r2))[:, None] * B[k] + (s * r2)[:, None] * C[k]
    if not normals:
        return Q
    N = np.cross(B - A, C - A)[k]
    return Q, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def grade(shape, P, floor=FLOOR, tol=0.15, left_over=0.4):
    """The solid against the scan -> dict: share of scan points within tol and within 2 tol of the solid, the median
    miss, the share of the solid's surface the scan saw, and the left-over points (for a second look). "signed" is
    each scan point's miss with its side: positive where the scan stands outside the solid, negative inside it."""
    Q, N = surface_samples(shape, normals=True)
    N, Q = N[Q[:, 2] > 0.05], Q[Q[:, 2] > 0.05]                                # the underside is never scanned
    P = np.asarray(P, float)
    lo, hi = Q.min(0) - 3, Q.max(0) + 3
    S = P[(P[:, 2] > floor) & np.all((P[:, :2] > lo[:2]) & (P[:, :2] < hi[:2]), axis=1)]
    d, i = cKDTree(Q).query(S, workers=-1)
    signed = np.where(np.einsum("ij,ij->i", S - Q[i], N[i]) >= 0, d, -d)
    seen = cKDTree(S).query(Q, workers=-1)[0] < 0.5
    return {"points": len(S), "median": float(np.median(d)), "within": float(np.mean(d < tol)),
            "within2": float(np.mean(d < 2 * tol)), "far": float(np.mean(d > 1.0)), "seen": float(seen.mean()),
            "left": S[d > left_over], "S": S, "d": d, "signed": signed}


def _miss_rgb(e):
    """Signed miss (mm, nan = not seen) -> RGB: grey within MISS_TOL, towards red where the scan stands outside the
    model (the model is too small there), towards blue where the scan is inside it (the model is too big)."""
    e = np.asarray(e, float)
    t = np.clip((np.abs(np.nan_to_num(e)) - MISS_TOL) / (MISS_FULL - MISS_TOL), 0.0, 1.0)[..., None]
    far = np.where((np.nan_to_num(e) > 0)[..., None], np.array(MISS_OUT, float), np.array(MISS_IN, float))
    rgb = (1 - t) * np.array(MISS_OK, float) + t * far
    rgb[np.isnan(e)] = MISS_UNSEEN
    return rgb.astype(np.uint8)


def miss_colours(V, F, S, reach=0.6):
    """A colour per vertex of the model's mesh (V, F wound outward) from the scan points S in the same frame: how far
    the scan is from the model there and on which side. -> (signed miss per vertex, nan where the scan saw nothing
    within `reach` mm beside it; RGB per vertex as _miss_rgb)."""
    V, F, S = np.asarray(V, float), np.asarray(F), np.asarray(S, float)
    if not len(V) or not len(S):
        return np.full(len(V), np.nan), _miss_rgb(np.full(len(V), np.nan))
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    d, i = cKDTree(S).query(V, workers=-1)
    e = np.einsum("ij,ij->i", S[i] - V, N)
    e[np.sqrt(np.maximum(d * d - e * e, 0.0)) > reach] = np.nan
    return e, _miss_rgb(e)


def miss_images(body, g, most=6, max_px=1400):
    """Where the solid misses the scan, face by face, for a second look: -> ([(face name, BGR image)], lines).
    Each picture is the face's map coloured by the signed miss of what the scan saw there (see _miss_rgb; black =
    nothing seen). The `most` largest places where it is over 0.3 mm are lettered on the pictures and listed in
    words, with where on the face they are and which way the model is off."""
    q, e = body.local(g["S"]), g["signed"]
    maps, found = {}, []
    for f in body.faces.values():
        nb, na = f.D.shape
        ia, ib = _cells(f, q @ f.a, q @ f.b)
        dep = f.half - q @ f.n
        ok = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb) & (dep < REACH)
        cell, dp, ee = ib[ok] * na + ia[ok], dep[ok], e[ok]
        first = np.full(nb * na, np.inf)
        np.minimum.at(first, cell, dp)                                         # what this face sees: the outer layer
        near = dp < first[cell] + 1.0
        n = np.bincount(cell[near], minlength=nb * na)
        E = np.where(n > 0, np.bincount(cell[near], ee[near], minlength=nb * na) / np.maximum(n, 1), np.nan).reshape(nb, na)
        maps[f.name] = E
        lab, k = ndimage.label(np.abs(np.nan_to_num(E)) > 2 * MISS_TOL)
        for j in range(1, k + 1):
            m = lab == j
            if m.sum() * CELL * CELL >= MIN_AREA:
                rows, cols = np.nonzero(m)
                found.append((float(m.sum() * np.abs(E[m]).mean()), f, m, float(np.median(E[m])),
                              (cols.min() * CELL - f.sa / 2, (cols.max() + 1) * CELL - f.sa / 2),
                              (rows.min() * CELL - f.sb / 2, (rows.max() + 1) * CELL - f.sb / 2)))
    found = sorted(found, key=lambda t: -t[0])[:most]
    lines, images = [], []
    for letter, (_, f, m, mid, a, b) in zip("ABCDEFGHIJ", found):
        lines.append("%s: face %s, a from %.0f to %.0f, b from %.0f to %.0f mm: the scan is %.1f mm %s the model there (the "
                     "model is too %s)" % (letter, f.name, a[0], a[1], b[0], b[1], abs(mid),
                                           "outside" if mid > 0 else "inside", "small, flat or blunt" if mid > 0 else "big"))
    for f in body.faces.values():
        E = maps[f.name]
        k = int(np.clip(max_px // max(E.shape), 3, 12))
        img = _miss_rgb(E)[..., ::-1].copy()
        img[np.isnan(E)] = (25, 25, 25)
        img = cv2.resize(img[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        for letter, (_, g_, m, mid, a, b) in zip("ABCDEFGHIJ", found):
            if g_ is f:
                x = int(((a[0] + a[1]) / 2 + f.sa / 2) / CELL * k) - 10
                y = int((f.sb / 2 - (b[0] + b[1]) / 2) / CELL * k) + 8
                cv2.putText(img, letter, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(img, letter, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        img = cv2.copyMakeBorder(img, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(img, "miss on face %s  %.1f x %.1f mm" % (f.name, f.sa, f.sb), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)
        images.append((f.name, img))
    return images, lines


# ---------------------------------------------------------------- the per-kind solids the registry calls


def box_solid(f, size):
    """A plain box body."""
    import cadquery as cq
    w, h, H = size
    return cq.Workplane("XY").box(w, h, H)


def sections_solid(f, it, feat, size):
    """A body of sections: a skin through the measured outlines."""
    import cadquery as cq
    w, h, H = size
    sections = feat.get("sections") or it.get("sections")
    if not sections:
        return cq.Workplane("XY").box(w, h, H)
    th = np.linspace(-np.pi, np.pi, 60, endpoint=False)
    rings = _waves(th) @ np.array(sections["coef"]).T
    wires = [cq.Wire.assembleEdges([cq.Edge.makeSpline(
        [cq.Vector(r * np.cos(u), r * np.sin(u), z) for r, u in zip(ring, th)], periodic=True)])
        for z, ring in zip(sections["z"], rings.T)]
    skin = cq.Solid.makeLoft(wires)
    if not skin.isValid():
        raise RuntimeError("the skin through the body's sections could not be built")
    return cq.Workplane("XY").add(skin)


def _plane(f, off=0.0):
    import cadquery as cq
    return cq.Workplane(cq.Plane(origin=tuple(f.n * (f.half + off)), xDir=tuple(f.a), normal=tuple(f.n)))


def _sketch(wp, o):
    wp = wp.center(*o["c"])
    if o["shape"] == "circle":
        return wp.circle(o["d"] / 2), 0.0
    return wp.transformed(rotate=(0, 0, o["turn"])).rect(o["w"], o["h"]), o["r"]


def prism(f, o, start, length):
    """The outline pushed from `start` above the face (negative: below) inwards by `length`."""
    import cadquery as cq
    wp, r = _sketch(_plane(f, start), o)
    p = wp.extrude(-length)
    if r > 0.15:
        p = p.edges(cq.selectors.ParallelDirSelector(cq.Vector(*f.n))).fillet(min(r, 0.49 * min(o["w"], o["h"])))
    return p


def _above(f, shape, size):
    """Only what stands out of face f (a ball's lower half is not part of a dome)."""
    L = 4 * float(max(*size)) + 50
    below = _plane(f).rect(L, L).extrude(-L)
    return shape.cut(below)


def boss(f, it, feat=None, size=None):
    """A boss, its form (it["form"]) as a solid standing out of face f."""
    import cadquery as cq
    import numpy as np
    if size is None:
        size = (0, 0, 0)
    form = it.get("form", "prism")
    at = lambda a, b, hh=0.0: f.n * (f.half + hh) + f.a * a + f.b * b
    if form == "prism":
        p = prism(f, it["outline"], it["height"], it["height"] + 1.0)
        te = it.get("top_edge")
        if te:
            try:
                rim = p.faces(cq.selectors.DirectionMinMaxSelector(cq.Vector(*f.n), True)).edges()
                p = rim.fillet(te["size"]) if te["kind"] == "round" else rim.chamfer(te["size"])
            except Exception:                                                   # the kernel could not: the edge stays sharp
                pass
        return p
    if form == "ramp":
        p = prism(f, it["outline"], it["height"] + 2.0, it["height"] + 3.0)
        pa, pb, p0 = it["plane"]
        nn = f.n - pa * f.a - pb * f.b
        nn /= np.linalg.norm(nn)
        xd = f.a + pa * f.n
        xd /= np.linalg.norm(xd)
        L = 4 * float(max(*size)) + 50
        over = cq.Workplane(cq.Plane(origin=tuple(at(*it["outline"]["c"], p0)), xDir=tuple(xd), normal=tuple(nn)))
        return p.cut(over.rect(L, L).extrude(L))
    if form == "dome":
        ball = cq.Solid.makeSphere(it["ball_r"], angleDegrees1=-90, angleDegrees2=90)
        return _above(f, cq.Workplane("XY").add(ball.translate(cq.Vector(*at(*it["c"], -it["sunk"])))), size)
    if form == "cone":
        r0, r1 = it["d"] / 2, it["d_top"] / 2
        k = (r0 - r1) / it["height"]
        cone = cq.Solid.makeCone(r0 + k, r1, it["height"] + 1.0, pnt=cq.Vector(*at(*it["c"], -1.0)), dir=cq.Vector(*f.n))
        return cq.Workplane("XY").add(cone)
    if form == "ellipsoid":
        t = np.radians(it["turn"])
        u, v = np.cos(t) * f.a + np.sin(t) * f.b, -np.sin(t) * f.a + np.cos(t) * f.b
        o = at(*it["c"])
        M = cq.Matrix([[it["a"] * u[i], it["b"] * v[i], it["height"] * f.n[i], o[i]] for i in range(3)])
        ball = cq.Solid.makeSphere(1.0, angleDegrees1=-90, angleDegrees2=90).transformGeometry(M)
        return _above(f, cq.Workplane("XY").add(ball), size)
    half = cq.Workplane(cq.Plane(origin=tuple(at(*it["c"])), xDir=tuple(f.a), normal=tuple(np.cross(f.a, f.n))))
    for curve in (it.get("curve", "auto"), "straight"):                         # a curve the kernel cannot turn: straight
        try:
            wp = half.moveTo(0.0, -1.0)
            for run in profile_runs(it["profile"], curve):
                wp = wp.spline(run[1:], includeCurrent=True) if len(run) > 2 else wp.lineTo(*run[-1])
            p = wp.close().revolve(360, (0, 0, 0), (0, 1, 0))
            if p.val().isValid():
                return p
        except Exception:
            if curve == "straight":
                raise
    raise RuntimeError("the turned profile could not be built")


def dimple(f, it, feat):
    """A dimple's wall as a cutting tool: a ball or a cone, from the feature's measured shape (feat)."""
    import cadquery as cq
    p0 = f.n * (f.half + 0.5) + f.a * it["c"][0] + f.b * it["c"][1]
    if feat["profile"] == "ball":
        ctr = f.n * (f.half + feat["ball_r"] - feat["depth"]) + f.a * it["c"][0] + f.b * it["c"][1]
        tool = cq.Solid.makeSphere(feat["ball_r"]).translate(cq.Vector(*ctr))
    else:
        slope = feat["depth"] / (feat["d"] / 2)
        tool = cq.Solid.makeCone(feat["d"] / 2 + 0.5 / slope, 0, feat["depth"] + 0.5, pnt=cq.Vector(*p0),
                                 dir=cq.Vector(*(-f.n)))
    return cq.Workplane("XY").add(tool)
