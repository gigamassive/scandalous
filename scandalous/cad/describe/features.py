# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One registered class per kind of feature the part can have (and one per shape of body): the words the
recogniser uses for it, and how it is measured from the scan, built as a solid and reported. The registry is
what fit_description, build and summary loop over, and what describe_ai builds its lists of kinds, forms and
body shapes from. Adding a kind or a body shape is one class registered by name; nothing else changes."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from scandalous.cad.describe.body import CELL, REACH, _face_points
from scandalous.cad.describe.frame import edge_profile, fit_circle, fit_rrect, robust_plane, sdf_rrect

FORMS = ("prism", "cone", "dome", "turned", "ramp", "ellipsoid", "plate")

REGISTRY = {}


def register(cls):
    """One kind of feature (or one shape of body) by name; fit, build and summary find it there."""
    REGISTRY[cls.name] = cls()
    return cls


class Kind:
    """A kind of feature, or a shape of body: the words the recogniser uses for it, and how it is measured, built and
    reported. A subclass sets the attributes below and is registered by name (register).
    A feature gives measure(body, f, c, d, notes, cands) -> the item's measured fields; build(f, it, feat) -> the
    cadquery solid to union or cut; lines(feat, it) -> its report lines.
    A body shape gives fit_body(body, desc, cands, out) -> (top, sections, ignore, sharp), where `ignore` is the
    candidates the body takes for itself (added to the ones the description ignores); build_body(fit, body) -> the
    cadquery solid; body_lines(fit) -> the body's report lines."""
    name = None             # as it appears in the description
    sort = None             # "in" (into the face) or "out" (above it): the candidates it takes
    forms = ()              # the shapes of it, if it has them (a boss has a prism, a cone, ...)
    profile = False         # these four: the other schema words it uses
    outline = False
    curve = False
    top_edge = False
    body = False            # True for a shape of body rather than a feature
    post = None             # post(feat, d) -> feature-level numbers measured from its items, if it has any
    head = None             # head(feat) -> its feature-level report lines, if it has any
    fit_body = None
    build_body = None
    body_lines = None

    # the name of the body shape the measurement is drawn and reported as: its own, unless it found the part is
    # another shape
    def drawn_as(self, top, sections):
        return self.name


def kinds():
    """Every registered kind, feature and body shape alike, by name."""
    return list(REGISTRY.values())


def kind(name):
    if name not in REGISTRY:
        raise ValueError("unknown kind of feature: %r" % name)
    return REGISTRY[name]


def forms_of(name):
    if name not in REGISTRY:
        raise ValueError("unknown kind of feature: %r" % name)
    return REGISTRY[name].forms


# ---------------------------------------------------------------- the measuring helpers every kind shares


def _contour(f, c):
    """The candidate's cells as one closed contour (N,2) in the face's coordinates, mm from the face's centre."""
    r = cv2.resize(c.mask.astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cs = cv2.findContours(r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    p = max(cs, key=len).reshape(-1, 2) / 4.0 * CELL
    return p - [f.sa / 2, f.sb / 2]


def _outline(body, f, c, shape, lo, hi, notes):
    """The outline of the region between lo and hi below the face: the points of the scan that are there, fitted
    as a circle or a rounded rectangle. -> its parameters (and how well the fit went)."""
    fa, fb, dep = _face_points(body, f, c)
    w = (dep > lo) & (dep < hi)
    pts = np.c_[fa[w], fb[w]]
    if len(pts) >= 40:
        tree = cKDTree(_contour(f, c))
        pts = pts[tree.query(pts)[0] < 1.5]
    if len(pts) < 40:
        pts = _contour(f, c)
        notes.append("walls not scanned: outline taken from the face map (good to about %.1f mm)" % (CELL / 2))
    if shape == "circle":
        p, miss = fit_circle(pts)
        return {"shape": "circle", "c": [float(p[0]), float(p[1])], "d": float(2 * p[2]), "miss": miss, "n": len(pts)}
    p, miss = fit_rrect(pts)
    d = pts - p[:2]
    u, v = d @ [np.cos(p[2]), np.sin(p[2])], d @ [-np.sin(p[2]), np.cos(p[2])]
    sides = [(u > p[3] / 2 - 0.6).sum(), (u < -p[3] / 2 + 0.6).sum(), (v > p[4] / 2 - 0.6).sum(), (v < -p[4] / 2 + 0.6).sum()]
    if min(sides) < 5 and max(sides) >= 20:
        notes.append("one side of this outline has no scanned wall: its size across that side is a guess")
    return {"shape": "rounded_rectangle", "c": [float(p[0]), float(p[1])], "turn": float(np.degrees(p[2])),
            "w": float(p[3]), "h": float(p[4]), "r": float(p[5]), "miss": miss, "n": len(pts)}


def _pick(desc_feature, cands, sorts):
    """The candidates a feature takes: the ones it names, or all of its sort."""
    ids = desc_feature.get("candidates", "all")
    pool = [c for c in cands if c.sort in sorts]
    if ids == "all":
        return pool
    return [c for c in cands if c.id in ids]


def _ground(f, c, cands=()):
    """How far below the face the region begins: the face's own level just around it (its map, not the region)."""
    near = ndimage.binary_dilation(c.mask, iterations=int(4 / CELL)) & ~ndimage.binary_dilation(c.mask, iterations=int(1.5 / CELL))
    near &= f.valid & np.isfinite(f.D)
    for o in cands:
        if o.face == c.face and o.sort == "out":
            near &= ~o.mask
    d = f.D[near]
    d = d[np.abs(d) < 1.5]
    return float(np.median(d)) if len(d) >= 20 else 0.0


def _centre(fa, fb, hgt, c0, reach):
    """The centre of a ring of points (a, b, height above the face): the place where the heights about it scatter
    least, Nelder-Mead over the two axes."""
    m = np.flatnonzero((np.hypot(fa - c0[0], fb - c0[1]) < reach) & (hgt > 0.3))
    m = m[:: max(len(m) // 6000, 1)]
    if len(m) < 200:
        return c0

    def scatter(p):
        r = np.hypot(fa[m] - p[0], fb[m] - p[1])
        k = np.minimum((r / 0.4).astype(int), int(reach / 0.4) + 1)
        n = np.bincount(k)
        mean = np.bincount(k, hgt[m]) / np.maximum(n, 1)
        return float(np.mean(np.abs(hgt[m] - mean[k])))

    from scipy.optimize import minimize
    r = minimize(scatter, c0, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-4, "maxiter": 200})
    return [float(r.x[0]), float(r.x[1])] if np.hypot(*(r.x - c0)) < 2.0 else c0


def _boss(body, f, c, form, outline, notes, ground=0.0, top_edge=None):
    """A boss, the shape of it (form) from the points of the scan on and around it. -> the item's measured
    fields (its outline or centre, its height, and the form's own numbers)."""
    fa, fb, dep = _face_points(body, f, c)
    hgt = ground - dep
    top = float(np.nanpercentile(ground - f.D[c.mask], 97))
    if form == "prism":
        inner = ndimage.binary_erosion(c.mask, iterations=2)
        h = float(np.nanpercentile(ground - f.D[inner if inner.sum() > 4 else c.mask], 80))
        o = _outline(body, f, c, outline, ground - 0.75 * h, ground - 0.25 * h, notes)
        out = {"outline": o, "height": h}
        if o["shape"] == "circle":
            inside = o["d"] / 2 - np.hypot(fa - o["c"][0], fb - o["c"][1])
            small = o["d"]
        else:
            inside = -sdf_rrect([o["c"][0], o["c"][1], np.radians(o["turn"]), o["w"], o["h"], o["r"]], np.c_[fa, fb])
            small = o["h"]
        m = (inside > 0.2) & (inside < min(7.0, 0.45 * small)) & (hgt > 0.3 * h)
        if top_edge == "sharp":
            return out
        if m.sum() > 300 and small > 6 and h > 2:
            e = edge_profile(inside[m], h - hgt[m], dmax=min(7.0, 0.45 * small))
            if top_edge in ("round", "chamfer"):
                size = float(e["round"] if top_edge == "round" else e["chamfer"])
                if 0.3 <= size < min(0.8 * h, 0.45 * small):
                    out["top_edge"] = {"kind": top_edge, "size": size, "said": True}
            elif e["kind"] != "sharp" and 1.0 <= e["size"] < min(0.8 * h, 0.4 * small):
                kind = e["kind"] if e["kind"] != "ambiguous" else ("round" if e["miss_round"] <= e["miss_chamfer"] else "chamfer")
                out["top_edge"] = {"kind": kind, "size": float(e["round"] if kind == "round" else e["chamfer"])}
        elif top_edge in ("round", "chamfer"):
            notes.append("too small for its top edge to be measured: left sharp")
        return out
    if form == "ramp":
        o = _outline(body, f, c, "rounded_rectangle", ground - 0.6 * top, ground - 0.2 * top, notes)
        p = np.array([o["c"][0], o["c"][1], np.radians(o["turn"]), o["w"], o["h"], o["r"]])
        m = (sdf_rrect(p, np.c_[fa, fb]) < -0.8) & (hgt > 0.3)
        pl = robust_plane(fa[m] - o["c"][0], fb[m] - o["c"][1], hgt[m])
        res = hgt[m] - (pl[0] * (fa[m] - o["c"][0]) + pl[1] * (fb[m] - o["c"][1]) + pl[2])
        # the low end of a ramp is too thin to show as an island: the outline runs on to where the slope meets the face
        t = np.radians(o["turn"])
        for key, ax in (("w", np.array([np.cos(t), np.sin(t)])), ("h", np.array([-np.sin(t), np.cos(t)]))):
            g = float(pl[0] * ax[0] + pl[1] * ax[1])                            # rise per mm along this side
            if abs(g) > 0.1 and abs(g) > 0.7 * np.hypot(pl[0], pl[1]):
                foot = -pl[2] / g                                               # where the slope reaches the face
                far = np.sign(g) * o[key] / 2                                   # the high end stays
                if abs(far - foot) > o[key]:
                    o["c"] = [float(o["c"][0] + ax[0] * (far + foot) / 2), float(o["c"][1] + ax[1] * (far + foot) / 2)]
                    pl[2] += g * (far + foot) / 2
                    o[key] = float(abs(far - foot))
        return {"outline": o, "height": top, "plane": [float(v) for v in pl], "miss": float(np.median(np.abs(res))),
                "slope_deg": float(np.degrees(np.arctan(np.hypot(pl[0], pl[1]))))}
    if form == "ellipsoid":
        (ca, cb), (d1, d2), ang = cv2.fitEllipse(_contour(f, c).astype(np.float32))
        m = np.flatnonzero((hgt > 0.5) & (np.hypot(fa - ca, fb - cb) < max(d1, d2)))
        m = m[:: max(len(m) // 20000, 1)]

        def cap(p):
            ct, st = np.cos(p[2]), np.sin(p[2])
            u, v = (fa[m] - p[0]) * ct + (fb[m] - p[1]) * st, -(fa[m] - p[0]) * st + (fb[m] - p[1]) * ct
            return p[5] * np.sqrt(np.maximum(1 - (u / p[3]) ** 2 - (v / p[4]) ** 2, 0)) - hgt[m]
        r = least_squares(cap, [ca, cb, np.radians(ang), d1 / 2, d2 / 2, top], loss="soft_l1", f_scale=0.2)
        p = r.x
        return {"c": [float(p[0]), float(p[1])], "turn": float(np.degrees(p[2])), "a": float(abs(p[3])),
                "b": float(abs(p[4])), "height": float(p[5]), "miss": float(np.median(np.abs(r.fun)))}
    o = _outline(body, f, c, "circle", ground - 0.4 * top, ground - 0.1 * top, notes)
    ca, cb = _centre(fa, fb, hgt, o["c"], o["d"] / 2 + 1.0)
    r = np.hypot(fa - ca, fb - cb)
    edges = np.arange(0, o["d"] / 2 + 2.0, 0.25)
    mid = edges + 0.125
    med = np.array([np.median(hgt[(r >= e) & (r < e + 0.25)]) if ((r >= e) & (r < e + 0.25)).sum() > 8 else np.nan for e in edges])
    ok = np.isfinite(med)
    mid, med = mid[ok], np.maximum(med[ok], 0)
    out = {"c": [float(ca), float(cb)], "height": float(med.max())}
    if form == "dome":
        on = med > 0.15
        s = least_squares(lambda p: np.sqrt(np.maximum(p[0] ** 2 - mid[on] ** 2, 0)) - p[1] - med[on],
                          [o["d"] / 2 + 1, 0.5], loss="soft_l1", f_scale=0.1, bounds=([0.5, -1e3], [1e4, 1e4])).x
        return dict(out, ball_r=float(s[0]), sunk=float(s[1]), height=float(s[0] - s[1]),
                    d=float(2 * np.sqrt(max(s[0] ** 2 - s[1] ** 2, 0))),
                    miss=float(np.median(np.abs(np.sqrt(np.maximum(s[0] ** 2 - mid[on] ** 2, 0)) - s[1] - med[on]))))
    if form == "cone":
        on = med > 0.15
        fr = lambda p: np.minimum(p[2], np.maximum((p[0] - mid[on]) * p[1], 0))
        s = least_squares(lambda p: fr(p) - med[on], [o["d"] / 2, 2.0, float(med.max())], loss="soft_l1", f_scale=0.1,
                          bounds=([0.3, 0.05, 0.1], [1e3, 50.0, 1e3])).x
        return dict(out, d=float(2 * s[0]), height=float(s[2]), d_top=float(2 * max(s[0] - s[2] / s[1], 0)),
                    half_angle=float(np.degrees(np.arctan(1 / s[1]))),
                    miss=float(np.median(np.abs(np.minimum(s[2], np.maximum((s[0] - mid[on]) * s[1], 0)) - med[on]))))
    line = cv2.approxPolyDP(np.c_[mid, med].astype(np.float32).reshape(-1, 1, 2), 0.06, False).reshape(-1, 2)
    return dict(out, d=float(o["d"]), profile=[[float(a), float(b)] for a, b in line])


CORNER = 33.0


def profile_runs(profile, curve="auto"):
    """A turned boss's profile (radius, height) pairs as the runs of it: the straight and the curved parts, each
    its own run. A turn of more than CORNER degrees (curve "auto") or 75 ("smooth") starts a new run; "straight"
    makes every corner one. -> [[(r, h), ...], ...] from the base to the top."""
    pts = [(0.0, -1.0), (0.0, float(profile[0][1]))] + [(float(a), float(b)) for a, b in profile]
    pts.append((float(profile[-1][0]), -1.0))
    pts = [q for i, q in enumerate(pts) if i == 0 or np.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]) > 1e-6]

    def turns(pts):
        d = np.diff(np.array(pts), axis=0)
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        return np.abs((np.diff(ang) + 180) % 360 - 180)

    keep = np.r_[True, turns(pts) > 1.0, True]
    pts = [q for q, k in zip(pts, keep) if k]
    turn, n = turns(pts), len(pts)
    if curve == "straight":
        corner = np.ones(n, bool)
    else:
        corner = np.r_[True, turn > (CORNER if curve == "auto" else 75.0), True]
        corner[[1, n - 1]] = True
        corner[n - 2] = True
    runs, start = [], 0
    for i in range(1, n):
        if corner[i]:
            runs.append(pts[start:i + 1])
            start = i
    return runs


def _dimple_shape(items, profile):
    """A dimple's wall, measured: the points of its ring, fit as a ball and as a cone, the better of the two (or
    the one described when the two fit about equally). -> the fields its feature carries."""
    pr = np.vstack([it["_prof"] for it in items])
    rb = np.arange(0, 1.6 * np.median([it["ring_r"] for it in items]) + 2, 0.25)
    cnt = np.array([((pr[:, 0] >= r) & (pr[:, 0] < r + 0.25)).sum() for r in rb])
    med = np.array([np.median(pr[(pr[:, 0] >= r) & (pr[:, 0] < r + 0.25), 1]) if n > 15 else np.nan
                    for r, n in zip(rb, cnt)])
    mid = rb + 0.125
    ok = np.isfinite(med) & (mid >= mid[np.nanargmax(med)] + 0.5)
    ball = lambda p: np.maximum(np.sqrt(np.maximum(p[0] ** 2 - mid[ok] ** 2, 0)) - p[1], 0)
    cone = lambda p: np.maximum((p[0] - mid[ok]) * p[1], 0)
    r0 = float(mid[ok][med[ok] < 0.1].min()) if (med[ok] < 0.1).any() else float(mid[ok].max())
    pb = least_squares(lambda p: ball(p) - med[ok], [1.5 * r0, r0], loss="soft_l1", f_scale=0.1,
                       bounds=([0.3, 0.0], [200.0, 200.0])).x
    pc = least_squares(lambda p: cone(p) - med[ok], [r0, 1.0], loss="soft_l1", f_scale=0.1,
                       bounds=([0.3, 0.1], [50.0, 10.0])).x
    mb, mc = float(np.abs(ball(pb) - med[ok]).mean()), float(np.abs(cone(pc) - med[ok]).mean())
    lo, hi = sorted((mb, mc))
    measured = profile if lo > 0.8 * hi else ("ball" if mb < mc else "cone")
    out = {"described": profile, "miss_ball": mb, "miss_cone": mc, "seen_to": float(np.nanmax(med))}
    if measured == "ball":
        mouth = float(np.sqrt(max(pb[0] ** 2 - pb[1] ** 2, 0)))
        return dict(out, profile="ball", ball_r=float(pb[0]), d=2 * mouth, depth=float(pb[0] - pb[1]))
    return dict(out, profile="cone", d=float(2 * pc[0]), depth=float(pc[0] * pc[1]),
                angle=float(2 * np.degrees(np.arctan(1 / pc[1]))))


def _notch(body, f, c, notes):
    """A notch: a dent that runs off the edge of the face. Its walls are placed where the scan shows them; a wall
    that faces away from the scanner is placed from the face's map."""
    fa, fb, dep = _face_points(body, f, c, pad=1.5)
    depth = float(np.nanmedian(f.D[c.mask]))
    wall = (dep > 0.3 * depth) & (dep < 0.8 * depth)
    a, b = list(c.a), list(c.b)
    lim = {"a": f.sa / 2, "b": f.sb / 2}
    for name, v, other, r in (("a", fa, fb, a), ("b", fb, fa, b)):
        orng = b if name == "a" else a
        for i, s in ((0, -1), (1, 1)):
            if abs(r[i]) > lim[name] - 2.5:
                r[i] = s * (lim[name] + 1.0)
                continue
            m = wall & (np.abs(v - r[i]) < 1.0) & (other > orng[0] + 0.5) & (other < orng[1] - 0.5)
            if m.sum() >= 20:
                r[i] = float(np.median(v[m]))
            else:
                notes.append("one wall faces away from the scanner and was not scanned: placed from the face map")
    return {"face": c.face, "a": [float(a[0]), float(a[1])], "b": [float(b[0]), float(b[1])], "depth": depth,
            "notes": notes, "candidate": c.id}


# ---------------------------------------------------------------- the kinds themselves


@register
class Boss(Kind):
    name = "boss"
    sort = "out"
    forms = FORMS
    curve = True
    top_edge = True
    outline = True

    def measure(self, body, f, c, d, notes, cands=()):
        form = d.get("form", "prism")
        if form not in self.forms:
            raise ValueError("unknown form of boss: %r" % form)
        g = _ground(f, c, cands)
        if form == "plate":
            from scandalous.cad.describe import plate
            it = plate.measure(body, f, c, notes, g)
        else:
            it = _boss(body, f, c, form, d.get("outline", "rounded_rectangle"), notes, g, d.get("top_edge"))
        if form == "turned":
            it["curve"] = d.get("curve", "auto")
        return dict(it, face=c.face, form=form, notes=notes, candidate=c.id, ground=-g)

    def build(self, f, it, feat, size=None):
        if it.get("form") == "plate":
            from scandalous.cad.describe import plate
            return plate.solid(f, it)
        from scandalous.cad.describe.solid import boss
        return boss(f, it, size=size)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import boss_lines
        return boss_lines(feat, it)


@register
class Pocket(Kind):
    name = "pocket"
    sort = "in"
    outline = True

    def measure(self, body, f, c, d, notes, cands=()):
        g = _ground(f, c, cands)
        dep = float(np.nanmedian(f.D[c.mask])) - g
        o = _outline(body, f, c, d.get("outline", "rounded_rectangle"), g + 0.25 * dep, g + 0.75 * dep, notes)
        if c.inside:
            dep += g
        return {"face": c.face, "outline": o, "depth": dep, "notes": notes, "candidate": c.id}

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import prism
        return prism(f, it["outline"], 1.0, it["depth"] + 1.0)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import pocket_lines
        return pocket_lines(feat, it)


@register
class Dimple(Kind):
    name = "dimple"
    sort = "in"
    profile = True

    def measure(self, body, f, c, d, notes, cands=()):
        fa, fb, dep = _face_points(body, f, c)
        dep = dep - _ground(f, c, cands)
        ring = (dep > 0.5) & (dep < 1.5) & (np.hypot(fa - sum(c.a) / 2, fb - sum(c.b) / 2) < max(c.a[1] - c.a[0], c.b[1] - c.b[0]))
        if ring.sum() >= 20:
            p, _ = fit_circle(np.c_[fa[ring], fb[ring]])
        else:
            p = np.array([sum(c.a) / 2, sum(c.b) / 2, (c.a[1] - c.a[0] + c.b[1] - c.b[0]) / 4])
            notes.append("too small for its wall to be measured: placed and sized from the face map")
        near = (dep > -1.0) & (dep < REACH)
        return {"face": c.face, "c": [float(p[0]), float(p[1])], "ring_r": float(p[2]), "notes": notes,
                "candidate": c.id, "_prof": np.c_[np.hypot(fa - p[0], fb - p[1]), dep][near]}

    def post(self, feat, d):
        """The feature-level numbers of its items' walls: which wall, and how deep."""
        return _dimple_shape(feat["items"], d.get("profile", "cone"))

    def head(self, feat):
        from scandalous.cad.describe.report import dimple_head
        return dimple_head(feat)

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import dimple
        return dimple(f, it, feat)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import dimple_lines
        return dimple_lines(feat, it)


@register
class Hole(Kind):
    name = "hole"
    sort = "in"

    def measure(self, body, f, c, d, notes, cands=()):
        g = _ground(f, c, cands)
        lo = max(1.5, g + 0.3) if c.inside else 1.5
        o = _outline(body, f, c, "circle", min(lo, 2 * f.half - 2.0), 2 * f.half - 1.5, notes)
        if not c.through:
            notes.append("the far side was not seen open: taken as through because it was described so")
        return {"face": c.face, "outline": o, "notes": notes, "candidate": c.id}

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import prism
        return prism(f, it["outline"], 2.0, 2 * f.half + 4.0)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import hole_lines
        return hole_lines(feat, it)


@register
class Slot(Kind):
    name = "slot"
    sort = "in"
    outline = True

    def measure(self, body, f, c, d, notes, cands=()):
        g = _ground(f, c, cands)
        lo = max(1.5, g + 0.3) if c.inside else 1.5
        o = _outline(body, f, c, d.get("outline", "rounded_rectangle"), min(lo, 2 * f.half - 2.0), 2 * f.half - 1.5, notes)
        if not c.through:
            notes.append("the far side was not seen open: taken as through because it was described so")
        return {"face": c.face, "outline": o, "notes": notes, "candidate": c.id}

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import prism
        return prism(f, it["outline"], 2.0, 2 * f.half + 4.0)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import slot_lines
        return slot_lines(feat, it)


@register
class Notch(Kind):
    name = "notch"
    sort = "in"

    def measure(self, body, f, c, d, notes, cands=()):
        return _notch(body, f, c, notes)

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import prism
        a, b = it["a"], it["b"]
        o = {"shape": "rounded_rectangle", "c": [sum(a) / 2, sum(b) / 2], "turn": 0.0,
             "w": a[1] - a[0], "h": b[1] - b[0], "r": 0.0}
        return prism(f, o, 1.0, it["depth"] + 1.0)

    def lines(self, feat, it):
        from scandalous.cad.describe.report import notch_lines
        return notch_lines(feat, it)


# ---------------------------------------------------------------- the shapes of body

@register
class Box(Kind):
    name = "box"
    sort = "in"
    body = True

    def measure(self, body, f, c, d, notes, cands=()):
        return {}

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import box_solid
        return box_solid(f, size or (0, 0, 0))

    def lines(self, feat, it):
        return []

    def fit_body(self, body, desc, cands, out):
        """A box body: a freeform top if the description says so, otherwise a flat top."""
        from scandalous.cad.describe.body import _freeform_top, fit_arches
        top = None
        freeform = desc.get("top", "flat") == "freeform"
        smooth = desc.get("surface", "as_scanned") == "smooth"
        whole = body.Q
        if freeform:
            body.Q = whole[~out]
            try:
                top = _freeform_top(body)
                if top.get("falls", 0.0) > 0.2:
                    arches = fit_arches(body, smooth=smooth)
                    if arches and arches["miss"] < 0.2:
                        top["arches"] = arches
            finally:
                body.Q = whole
            ignore = {c.id for c in cands if c.face == "top"}
        else:
            ignore = set()
        return top, None, ignore, False

    def build_body(self, fit, body):
        """A box body as a cadquery solid."""
        import cadquery as cq
        w, h, H = body.size
        top = fit["body"].get("top")
        if top and top.get("arches"):
            ar = top["arches"]
            from scandalous.cad.describe.body import _arch_waves
            ph = np.linspace(0.0, np.pi, 37)
            wires = []
            for x, yc, c in zip(ar["x"], ar["yc"], ar["coef"]):
                r = _arch_waves(ph) @ np.array(c)
                pts = [cq.Vector(x, yc + a * np.cos(u), -H / 2 + a * np.sin(u)) for a, u in zip(r, ph)]
                wires.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(pts), cq.Edge.makeLine(pts[-1], pts[0])]))
            skin = cq.Solid.makeLoft(wires)
            if not skin.isValid():
                raise RuntimeError("the skin through the body's arches could not be built")
            return cq.Workplane("XY").add(skin)
        if top:
            up = max(top["high"], 0.0) + 2.0
            if top.get("outline"):
                ring = cq.Wire.assembleEdges([cq.Edge.makeSpline([cq.Vector(a, b, -H / 2) for a, b in top["outline"]], periodic=True)])
                s = cq.Workplane("XY").add(cq.Solid.extrudeLinear(cq.Face.makeFromWires(ring), cq.Vector(0, 0, H + up)))
            else:
                s = cq.Workplane("XY").box(w, h, H + up).translate((0, 0, up / 2))
                if body.rc > 0.2:
                    s = s.edges("|Z").fillet(min(body.rc, 0.49 * min(w, h)))
            block, Z = s.val(), np.array(top["z"])
            for tol, sub in ((0.1, 1), (0.1, 2), (0.2, 2), (0.3, 3)):
                grid = [[cq.Vector(x, y, H / 2 + z) for y, z in zip(top["y"][::sub], col)]
                        for x, col in zip(top["x"][::sub], Z[::sub, ::sub].T)]
                face = cq.Face.makeSplineApprox(grid, tol=tol)
                cut = block.cut(cq.Solid.extrudeLinear(face, cq.Vector(0, 0, top["high"] - top["low"] + up + 10.0)))
                if cut.isValid() and cut.BoundingBox().zmax < H / 2 + top["high"] + 0.6:
                    return cq.Workplane("XY").add(cut)
            raise RuntimeError("the freeform top could not be cut into the body")
        return cq.Workplane("XY").box(w, h, H)

    def body_lines(self, fit):
        """The body's report lines."""
        b = fit["body"]
        out = ["%s: box %.2f x %.2f x %.2f mm, vertical edges r %.2f, %s edges %.2f mm (%s), tilted %.2f deg on the board"
               % (fit["object"], *b["size"], b["rc"], b["edges"]["kind"], b["edges"].get("size", 0),
                  b["edges"].get("where", "top"), b["tilt"])]
        out += ["  " + n for n in b.get("noise", [])]
        if b.get("smooth"):
            out.append("  the skin is evened out along the body, as the user asked")
        if b.get("top"):
            out.append("  top: one freeform surface, from %.2f below to %.2f above the body's top level" % (-b["top"]["low"], b["top"]["high"]))
            if b["top"].get("arches"):
                ar = b["top"]["arches"]
                out.append("  it falls to the board all round: drawn as a skin through %d arches across its length [miss %.3f]"
                           % (ar["measured"], ar["miss"]))
                out += ["  note: " + n for n in ar["notes"]]
            elif b["top"].get("outline"):
                out.append("  outline: the part's own, seen from above, through %d points" % len(b["top"]["outline"]))
        return out


@register
class Sections(Kind):
    name = "sections"
    sort = "in"
    body = True

    def measure(self, body, f, c, d, notes, cands=()):
        return {}

    def build(self, f, it, feat, size=None):
        from scandalous.cad.describe.solid import sections_solid
        return sections_solid(f, it, feat, size or (0, 0, 0))

    def lines(self, feat, it):
        return []

    def drawn_as(self, top, sections):
        """A part with no flat top was measured as one freeform skin: that is the box body's drawing, not this one's."""
        return self.name if sections else "box"

    def fit_body(self, body, desc, cands, out):
        """A sections body: measure the sections, and if there's no flat top, fall back to a freeform skin."""
        from scandalous.cad.describe.body import _freeform_top, _no_flat_top, fit_arches, fit_sections, section_radius
        top, sections = None, None
        smooth = desc.get("surface", "as_scanned") == "smooth"
        whole = body.Q
        if _no_flat_top(body):
            body.Q = whole[~out]
            try:
                top = _freeform_top(body)
                arches = fit_arches(body, smooth=smooth) if top.get("falls", 0.0) > 0.2 else None
            finally:
                body.Q = whole
            if arches and arches["miss"] < 0.2:
                arches["notes"].insert(0, "described as a body of sections, but it has no flat top and comes down to the "
                                          "board all round: drawn as one freeform skin instead")
                top["arches"] = arches
                return top, None, {c.id for c in cands}, True
            top = None
        body.Q = whole[~out]
        try:
            sections = fit_sections(body, smooth=smooth)
        finally:
            body.Q = whole
        ignore = set()
        for c in cands:
            a, b = sum(c.a) / 2, sum(c.b) / 2
            if c.face != "top" or c.edge or np.hypot(a, b) > section_radius(sections, [np.arctan2(b, a)])[0] - 1.5:
                ignore.add(c.id)
        return top, sections, ignore, True

    def build_body(self, fit, body):
        """A sections body as a cadquery solid."""
        import cadquery as cq
        from scandalous.cad.describe.body import _waves
        w, h, H = body.size
        sections = fit["body"].get("sections")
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

    def body_lines(self, fit):
        """The body's report lines."""
        b = fit["body"]
        sec = b["sections"]
        out = ["%s: a body of %d sections %.2f mm high, %.2f to %.2f mm from its axis, outlines measured at %d heights "
               "[miss %.3f], tilted %.2f deg on the board" % (fit["object"], len(sec["z"]), b["size"][2], *sec["r"],
                                                              sec["measured"], sec["miss"], b["tilt"])]
        out += ["  note: " + n for n in sec["notes"]]
        out += ["  " + n for n in b.get("noise", [])]
        if b.get("smooth"):
            out.append("  the skin is evened out along the body, as the user asked")
        return out
