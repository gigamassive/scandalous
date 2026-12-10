# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitted CAD surfaces -> a feature-built solid in a STEP file (OpenCascade through cadquery's OCP).

    solid, check = build_solid(model)       # model = scandalous.cad.surfaces.fit_model(...)
    write_step(solid, "part.step")

The body is the better of an envelope (a block cut by every plane the whole part lies behind) and a stepped body (upward
faces' outlines extruded to the base, with pegs and domes); holes and pips are cut from it as exact solids. `check` says
how much of the scan the solid explains, so a part with features this cannot build is flagged."""
import numpy as np

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON
from OCP.TopExp import TopExp_Explorer


# Every shape the build makes is recorded with what it is (a box, a plane's outside, a prism, a cylinder, ... or a
# boolean of two recorded shapes), so the chosen solid comes with a recipe that scandalous.cad.script turns into a cadquery
# script. Keyed by the Python object's id; the shape is kept alive with its node so ids are not reused.
_TREE = {}


def _rec(shape, op, **kw):
    if shape is not None:
        _TREE[id(shape)] = (shape, dict(op=op, **kw))
    return shape


def _node(shape):
    got = _TREE.get(id(shape))
    return None if got is None else got[1]


def _pnt(p):
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _dir(v):
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


def _perp(n):
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    return u / np.linalg.norm(u)


def _count(shape, kind):
    e = TopExp_Explorer(shape, kind); n = 0
    while e.More():
        n += 1; e.Next()
    return n


def _volume(shape):
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return p.Mass()


def _halfspace_box(plane, centre, L, region=None):
    """A cube of side L lying on the outside of `plane` (the side its normal points to), centred over `centre`."""
    n = plane.n
    p0 = plane.project(centre[None])[0]
    u = _perp(n); v = np.cross(n, u)
    origin = p0 - (L / 2) * u - (L / 2) * v
    return _rec(BRepPrimAPI_MakeBox(gp_Ax2(_pnt(origin), _dir(n), _dir(u)), L, L, L).Shape(), "halfspace",
                n=np.array(n, float), d=float(plane.d), region=region)


def supporting_planes(model, V, tol=0.4, share=0.99):
    """Planes the whole part lies behind: 99% of the vertices on the inner side within tol (a snapped mesh can keep
    a few spikes where surfaces meet badly)."""
    out = []
    for i, r in enumerate(model.regions):
        if r.surface.kind != "plane":
            continue
        if np.quantile(r.surface.dist(V), share) <= tol:
            out.append(i)
    return out


def _is_hole(surf, X, N):
    if surf.kind == "sphere":
        radial = X - surf.c
    else:
        base = surf.apex if surf.kind == "cone" else surf.c
        v = X - base
        radial = v - (v @ surf.a)[:, None] * surf.a
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    return float(np.mean(np.einsum("ij,ij->i", N, radial))) < 0


def _feature_tool(surf, X, hole, margin=1.0, region=None):
    if surf.kind == "sphere":
        return _rec(BRepPrimAPI_MakeSphere(_pnt(surf.c), float(surf.r)).Shape(), "sphere", c=surf.c, r=float(surf.r),
                    role="hole", region=region)
    a = surf.a
    base = surf.apex if surf.kind == "cone" else surf.c
    h = (X - base) @ a
    h1 = float(np.percentile(h, 99.5)) + (margin if hole else 0.0)
    if surf.kind == "cone":
        h0 = 0.0 if hole else max(0.0, float(np.percentile(h, 0.5)))
        ax = gp_Ax2(_pnt(base + h0 * a), _dir(a))
        return _rec(BRepPrimAPI_MakeCone(ax, float(h0 * np.tan(surf.alpha)), float(h1 * np.tan(surf.alpha)),
                                         float(h1 - h0)).Shape(), "cone", apex=base, axis=a, alpha=float(surf.alpha),
                    h0=h0, h1=h1, role="hole" if hole else "boss", region=region)
    h0 = float(np.percentile(h, 0.5)) - (0.0 if hole else margin)
    ax = gp_Ax2(_pnt(base + h0 * a), _dir(a))
    return _rec(BRepPrimAPI_MakeCylinder(ax, float(surf.r), float(h1 - h0)).Shape(), "cylinder", base=base + h0 * a,
                axis=a, r=float(surf.r), h=float(h1 - h0), role="hole" if hole else "boss", region=region)


def _envelope(model, V, centre, L):
    body = _rec(BRepPrimAPI_MakeBox(_pnt(centre - L / 2), L, L, L).Shape(), "box", corner=centre - L / 2, size=L)
    sup = supporting_planes(model, V)
    for i in sup:
        got = _bool("cut", body, _halfspace_box(model.regions[i].surface, centre, 2 * L, region=i))
        if got is not None:
            body = got
    for i, r in enumerate(model.regions):       # a freeform top the whole part lies under trims it the same way
        if r.surface.kind != "bspline" or np.quantile(r.surface.dist(V), 0.99) > 0.4:
            continue
        got = _bool("cut", body, _above(r.surface, L, region=i))
        if got is not None and BRepCheck_Analyzer(got).IsValid():
            body = got
            sup.append(i)
    return body, sup


def _above(surf, L, sign=1, region=None):
    """The B-spline face swept L mm outward (sign=1) or inward (sign=-1) along its frame normal."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    return _rec(BRepPrimAPI_MakePrism(bspline_face(surf), gp_Vec(*(float(x) for x in sign * L * surf.n))).Shape(),
                "bspline_sweep", surface=surf, vec=sign * L * surf.n, region=region)


def _footprints(V, F, faces, e1, e2, cell=0.2, min_area=2.0):
    """Outer outlines (2D polygons in the e1/e2 frame) of a set of faces seen from above, holes filled."""
    import cv2
    P2 = np.c_[V @ e1, V @ e2]
    lo = P2[np.unique(F[faces])].min(0) - 2
    hi = P2[np.unique(F[faces])].max(0) + 2
    size = np.ceil((hi - lo) / cell).astype(int) + 1
    img = np.zeros((size[1], size[0]), np.uint8)
    tri = np.round((P2[F[faces]] - lo) / cell * 4).astype(np.int32)              # 2 bits of sub-pixel precision
    cv2.fillPoly(img, list(tri), 255, lineType=cv2.LINE_8, shift=2)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if cv2.contourArea(c) * cell * cell < min_area:
            continue
        c = cv2.approxPolyDP(c, 0.3 / cell, True)[:, 0, :].astype(float)
        if len(c) >= 3:
            out.append(c * cell + lo + cell / 2)
    return out


def _snap_outline(poly, walls, tol=0.5, deg=3.0):
    """Move each outline edge onto the vertical plane it runs along (if any); corners become the intersections of
    consecutive snapped edges, so the outline is exact where the walls were fitted."""
    n = len(poly)
    lines = []
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        t = q - p
        L = np.linalg.norm(t)
        best = None
        if L > 1e-6:
            t = t / L
            mid = (p + q) / 2
            for n2, d in walls:
                if abs(n2 @ t) < np.sin(np.radians(deg)):
                    off = abs(n2 @ mid - d)
                    if off < tol and (best is None or off < best[0]):
                        best = (off, n2, d)
        lines.append(None if best is None else best[1:])
    out = []
    for i in range(n):
        a, b = lines[i - 1], lines[i]
        v = poly[i]
        if a is not None and b is not None:
            M = np.array([a[0], b[0]])
            if abs(np.linalg.det(M)) > 0.05:
                v = np.linalg.solve(M, [a[1], b[1]])
        elif b is not None:
            v = v - (b[0] @ v - b[1]) * b[0]
        elif a is not None:
            v = v - (a[0] @ v - a[1]) * a[0]
        out.append(v)
    # drop corners between two edges on the same wall (a noisy outline zigzags along one wall)
    keep = [i for i in range(n) if not (lines[i - 1] is not None and lines[i] is not None
                                        and np.allclose(lines[i - 1][0], lines[i][0]) and lines[i - 1][1] == lines[i][1])]
    out = np.array(out)
    if len(keep) >= 3 and len(keep) < n:
        kept = out[keep]
        # the kept corners of a collapsed run are on the wall but not at its ends: re-intersect neighbours
        return _snap_outline(kept, [w for w in walls], tol, deg) if len(keep) < n else kept
    return out


def _area(P):
    return 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))))


def _simple(P):
    """True if the closed polygon does not cross itself."""
    n = len(P)
    if n < 3:
        return False
    A, B = P, np.roll(P, -1, axis=0)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            d1, d2 = B[i] - A[i], B[j] - A[j]
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            w = A[j] - A[i]
            t = (w[0] * d2[1] - w[1] * d2[0]) / den
            u = (w[0] * d1[1] - w[1] * d1[0]) / den
            if 0 < t < 1 and 0 < u < 1:
                return False
    return True


def _prism(poly2, e1, e2, up, h0, h1, **tag):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Vec
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in poly2:
        poly.Add(_pnt(x * e1 + y * e2 + h0 * up))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True)
    if not face.IsDone():
        return None
    v = up * (h1 - h0)
    pts = [x * e1 + y * e2 + h0 * up for x, y in poly2]
    return _rec(BRepPrimAPI_MakePrism(face.Face(), gp_Vec(float(v[0]), float(v[1]), float(v[2]))).Shape(), "prism",
                pts=np.array(pts), vec=v, **tag)


def _bool(kind, a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse
    op = {"cut": BRepAlgoAPI_Cut, "fuse": BRepAlgoAPI_Fuse, "common": BRepAlgoAPI_Common}[kind](a, b)
    op.Build()
    return _rec(op.Shape(), kind, a=_node(a), b=_node(b)) if op.IsDone() else None


def _stepped(model, V, envelope, up, bosses, log):
    """Union of every upward face's outline extruded down to the base, plus bosses, trimmed by the envelope."""
    from scandalous.cad.surfaces import _perp_frame
    e1, e2 = _perp_frame(up)
    h = V @ up
    h0 = float(np.quantile(h, 0.0005))
    walls = []
    for r in model.regions:
        s = r.surface
        if s.kind == "plane" and abs(s.n @ up) < 0.02:
            n2 = np.array([s.n @ e1, s.n @ e2]); k = np.linalg.norm(n2)
            walls.append((n2 / k, s.d / k))
    circles = [(b, np.array([b.surface.c @ e1, b.surface.c @ e2])) for b in bosses
               if b.surface.kind == "cylinder" and abs(b.surface.a @ up) > 0.999]
    body = None
    n_ext = failed = 0
    for i, r in enumerate(model.regions):
        s = r.surface
        if s.kind != "plane" or s.n @ up < 0.999:
            continue
        top = float(s.d / (s.n @ up))
        if top - h0 < 0.3:
            continue
        faces = np.nonzero(model.labels == i)[0]
        for poly in _footprints(V, model.F, faces, e1, e2):
            cen = poly.mean(0)
            area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))
            boss = next((b for b, c2 in circles if np.linalg.norm(cen - c2) < 0.5 * b.surface.r
                         and abs(area / (np.pi * b.surface.r ** 2) - 1) < 0.25), None)
            if boss is not None:         # a peg's top: the exact cylinder from the base up to it
                c3 = boss.surface.c + ((h0 - boss.surface.c @ up) * up)
                shape = _rec(BRepPrimAPI_MakeCylinder(gp_Ax2(_pnt(c3), _dir(up)), float(boss.surface.r), top - h0).Shape(),
                             "cylinder", base=c3, axis=up, r=float(boss.surface.r), h=top - h0, role="peg", region=i)
            else:
                shape = None
                for outline in (_snap_outline(poly, walls), poly):      # snapped first; raw if snapping broke it
                    if _simple(outline) and abs(_area(outline) / max(_area(poly), 1e-9) - 1) < 0.1:
                        shape = _prism(outline, e1, e2, up, h0, top, role="step", region=i)
                        if shape is not None and BRepCheck_Analyzer(shape).IsValid():
                            break
                        shape = None
            if shape is None:
                failed += 1
                continue
            fused = shape if body is None else _bool("fuse", body, shape)
            if fused is None or not BRepCheck_Analyzer(fused).IsValid():
                failed += 1
                continue
            body = fused
            n_ext += 1
    if body is None:
        return None
    for b in bosses:                     # domes and other bosses not already built from a top face
        if b.surface.kind == "sphere":
            dome = _rec(BRepPrimAPI_MakeSphere(_pnt(b.surface.c), float(b.surface.r)).Shape(), "sphere", c=b.surface.c,
                        r=float(b.surface.r), role="dome", region=_index(model, b))
            body = _bool("fuse", body, dome) or body
    log(f"stepped body: {n_ext} extrusions, {failed} failed")
    return _bool("common", body, envelope)


def bspline_face(surf):
    """The fitted height field as an exact OpenCascade B-spline face over its whole domain (see scandalous.cad.freeform)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from scandalous.cad.freeform import K
    P = surf.poles()
    poles = TColgp_Array2OfPnt(1, P.shape[0], 1, P.shape[1])
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            poles.SetValue(i + 1, j + 1, _pnt(P[i, j]))

    def knots(t):
        k, m = np.unique(t, return_counts=True)
        a, b = TColStd_Array1OfReal(1, len(k)), TColStd_Array1OfInteger(1, len(k))
        for i, (x, c) in enumerate(zip(k, m)):
            a.SetValue(i + 1, float(x)); b.SetValue(i + 1, int(c))
        return a, b
    ku, mu = knots(surf.tu)
    kv, mv = knots(surf.tv)
    g = Geom_BSplineSurface(poles, ku, kv, mu, mv, K, K)
    (ua, ub), (va, vb) = surf.domain
    return BRepBuilderAPI_MakeFace(g, float(ua), float(ub), float(va), float(vb), 1e-7).Face()


def _freeform(model, V, body, envelope, L, log):
    """Inside each freeform region's outline (seen along its normal) the fitted surface decides: material below it
    (down to the envelope), air above it. A dome is added, a wavy top cut."""
    done = 0
    for i, r in enumerate(model.regions):
        s = r.surface
        if s.kind != "bspline":
            continue
        n = s.n
        under, above = _above(s, L, -1, region=i), _above(s, L, region=i)
        h = V @ n
        walls = [(np.array([p.surface.n @ s.e1, p.surface.n @ s.e2]) / np.linalg.norm([p.surface.n @ s.e1, p.surface.n @ s.e2]),
                  p.surface.d / np.linalg.norm([p.surface.n @ s.e1, p.surface.n @ s.e2]))
                 for p in model.regions if p.surface.kind == "plane" and abs(p.surface.n @ n) < 0.02]
        for poly in _footprints(V, model.F, np.nonzero(model.labels == i)[0], s.e1, s.e2):
            col = None
            for outline in (_snap_outline(poly, walls), poly):
                if _simple(outline) and abs(_area(outline) / max(_area(poly), 1e-9) - 1) < 0.1:
                    col = _prism(outline, s.e1, s.e2, n, float(h.min()) - 1, float(h.max()) + 1, role="column", region=i)
                    if col is not None and BRepCheck_Analyzer(col).IsValid():
                        break
                    col = None
            if col is None:
                continue
            cut = _bool("common", col, above)
            add = _bool("common", _bool("common", col, under), envelope) if cut is not None else None
            if add is None:
                continue
            got = _bool("cut", body, cut)
            got = _bool("fuse", got, add) if got is not None else None
            if got is None or not BRepCheck_Analyzer(got).IsValid():
                continue
            body = got
            done += 1
    if done:
        log(f"{done} freeform patches built")
    return body


def build_solid(model, log=print, up=None, keep=None):
    """-> (solid, check dict). Builds the envelope body and a stepped body (built upward along `up`, or along each of
    the part's main directions, keeping the best); keeps whichever explains more of the scan. Holes are cut from
    both before they are compared. keep: a dict that receives "recipe" (how the solid was built, for
    scandalous.cad.script.write_script) and "up" (the stepped body's up direction, or None)."""
    from scandalous.cad.surfaces import face_normals
    _TREE.clear()
    V = model.snapped()
    fn, _ = face_normals(V, model.F)
    C = V[model.F].mean(1)
    centre = (V.min(0) + V.max(0)) / 2
    L = float(np.linalg.norm(np.ptp(V, axis=0))) * 2 + 10
    envelope, sup = _envelope(model, V, centre, L)
    log(f"envelope from {len(sup)} outside planes")
    holes, bosses = [], []
    for i, r in enumerate(model.regions):
        if r.surface.kind not in ("cone", "cylinder", "sphere"):
            continue
        m = model.labels == i
        if m.sum() < 10:
            continue
        hole = _is_hole(r.surface, C[m], fn[m])
        if r.surface.kind == "cone":       # a pip's axis runs through material; a pointed boss's runs through air
            h = (C[m] - r.surface.apex) @ r.surface.a
            mid = r.surface.apex + float(np.median(h)) * r.surface.a
            hole = BRepClass3d_SolidClassifier(envelope, _pnt(mid), 1e-6).State() == TopAbs_IN
        (holes if hole else bosses).append((r, m))
    freeform = any(r.surface.kind == "bspline" for r in model.regions)
    candidates = [("envelope", envelope)]
    if up is not None:
        ups = [np.asarray(up, float) / np.linalg.norm(up)]
    else:                                  # try every main direction; the right one explains the scan best
        from scandalous.cad.surfaces import _main_axes
        ups = [s * e for e in _main_axes(model.regions) for s in (1, -1)]
    best_step = None
    for u in ups:
        stepped = _stepped(model, V, envelope, u, [r for r, _ in bosses], lambda *a: None)
        if stepped is None:
            continue
        score = check_solid(stepped, model, V, n=300 if freeform else 800)["explained"]
        if best_step is None or score > best_step[0]:
            best_step = (score, stepped, u)
    if best_step is not None:
        candidates.append(("stepped", best_step[1]))
        log(f"stepped body built upward along {np.round(best_step[2], 3).tolist()}")
    if freeform:
        candidates = [(name, _freeform(model, V, body, envelope, L, log)) for name, body in candidates]
    best = None
    for name, body in candidates:
        cut = skipped = 0
        vol = _volume(body)
        score = check_solid(body, model, V, n=600)["explained"]
        for r, m in holes:
            got = _bool("cut", body, _feature_tool(r.surface, C[m], True, region=_index(model, r)))
            if got is None or not BRepCheck_Analyzer(got).IsValid():
                continue
            v2 = _volume(got)
            s2 = check_solid(got, model, V, n=600)["explained"]
            # a real hole makes the solid agree with the scan better, and never removes a sixth of the part
            if vol - v2 > 0.15 * vol or s2 < score - 0.002:
                skipped += 1
                continue
            body, vol, score = got, v2, s2
            cut += 1
        if skipped:
            log(f"{name}: {skipped} implausible holes skipped")
        u = ShapeUpgrade_UnifySameDomain(body, True, True, False)
        u.Build()
        recipe = _node(body)
        body = u.Shape()
        check = check_solid(body, model, V, n=1500 if freeform else 4000)   # B-spline faces classify slowly
        check.update(body=name, holes_cut=int(cut), outside_planes=len(sup), faces=_count(body, TopAbs_FACE),
                     valid=bool(BRepCheck_Analyzer(body).IsValid()))
        log(f"{name}: {check['faces']} faces, {cut} holes; scan surface within 0.3 mm: {check['explained']:.0%}")
        if best is None or check["explained"] > best[1]["explained"] + 0.005:
            best = (body, check)
            if keep is not None:
                keep["recipe"] = recipe
    if keep is not None:
        keep["up"] = None if best_step is None else best_step[2]
    _TREE.clear()
    return best


def _index(model, region):
    return next(i for i, r in enumerate(model.regions) if r is region)


def check_solid(body, model, V, n=4000, tol=0.3, seed=0):
    """Share of scan-surface samples that lie on the solid's boundary (within tol): points just inside and just
    outside along the surface normal must classify as in and out."""
    from scandalous.cad.surfaces import face_normals
    fn, area = face_normals(V, model.F)
    r = np.random.default_rng(seed)
    k = r.choice(len(model.F), min(n, len(model.F)), p=area / area.sum())
    C = V[model.F[k]].mean(1); N = fn[k]
    ok = 0
    clf = BRepClass3d_SolidClassifier(body)          # one classifier: its face data is built once, not per point

    def state(p):
        clf.Perform(_pnt(p), 1e-6)
        return clf.State()
    for c, nn in zip(C, N):
        cin, cout = state(c - tol * nn), state(c + tol * nn)
        ok += (cin in (TopAbs_IN, TopAbs_ON)) and (cout not in (TopAbs_IN,))
    return {"explained": ok / len(k), "volume_mm3": round(_volume(body), 1)}


def write_step(shape, path):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"could not write {path}")


def write_cad_artifacts(base, solid, report, V, F, script=None, step_suffix=".step", json_suffix="_cad.json", json_data=None, write_stl=True):
    """The CAD output files for one part, written the same way everywhere (the app's CAD export worker, the app's
    CAD model worker): `base+step_suffix` (the solid, skipped when `solid` is None),
    `base+json_suffix` (the `json_data`, or `report` when `json_data` is None), `base_cad.stl` (the mesh V/F,
    skipped when `write_stl` is False) and, when `script` is given, `base_cad.py` (a cadquery script that rebuilds
    the solid from named parameters; `script` is the (model, recipe, up) that scandalous.cad.script.write_script takes).
    -> the list of paths written."""
    import json
    from scandalous.geometry.mesh import write_stl as _write_stl
    paths = []
    if solid is not None:
        step_path = base + step_suffix
        write_step(solid, step_path)
        paths.append(step_path)
    json_path = base + json_suffix
    with open(json_path, "w") as f:
        json.dump(json_data if json_data is not None else report, f, indent=1)
    paths.append(json_path)
    if write_stl:
        _write_stl(base + "_cad.stl", V, F)
        paths.append(base + "_cad.stl")
    if script is not None:
        from scandalous.cad.script import write_script
        write_script(base + "_cad.py", *script)
        paths.append(base + "_cad.py")
    return paths
