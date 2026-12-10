# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solid's recipe (scandalous.cad.step.build_solid(..., keep=...)) -> an editable cadquery script, NAME_cad.py.

The script rebuilds the same solid from named parameters in the part's own frame (z up the stepped body's build
direction, x and y along its main faces, the origin at its lowest corner). Values are rounded to design intent: to the
coarsest of 1, 0.5, 0.1, 0.05 or 0.01 mm that stays within the fitted surface's uncertainty (twice its rms, at most 0.15
mm). Freeform patches are kept as data (their control points). Change a value and run the script:

    python NAME_cad.py out.step        # or open it in CQ-editor (it shows `result`)"""
import numpy as np

STEPS = (1.0, 0.5, 0.1, 0.05, 0.01)


def intent(v, unc):
    """The roundest value within unc of v."""
    for s in STEPS:
        r = round(v / s) * s
        if abs(r - v) <= unc + 1e-9:
            return round(r, 4)
    return round(v, 4)


def _num(x):
    x = float(x)
    if abs(x) < 5e-7:
        x = 0.0
    return repr(round(x, 6))


def _vec(v):
    return "(" + ", ".join(_num(x) for x in v) + ")"


def _dir(v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    v = np.where(np.abs(v) < 1e-6, 0.0, v)
    v = np.where(np.abs(np.abs(v) - 1) < 1e-6, np.sign(v), v)
    return _vec(v)


def part_frame(model, recipe, up=None):
    """(origin, R): rows of R are the part's x, y, z in scan coordinates; q = R @ (p - origin)."""
    from scandalous.cad.surfaces import _main_axes
    E = _main_axes(model.regions)
    z = np.asarray(up, float) / np.linalg.norm(up) if up is not None else E[0]
    x = next((e for e in E if abs(e @ z) < 0.1), np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0]))
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    V = model.snapped()
    lo = (V @ R.T).min(0)
    for nd in _walk(recipe):          # the origin sits on the outside faces facing -x, -y, -z where there are some
        if nd["op"] == "halfspace":
            nq = R @ nd["n"]
            k = int(np.argmax(np.abs(nq)))
            if nq[k] < -1 + 1e-4:
                lo[k] = -nd["d"]
    return R.T @ lo, R


def _walk(node, seen=None):
    seen = set() if seen is None else seen
    if node is None or id(node) in seen:
        return
    seen.add(id(node))
    for k in ("a", "b"):
        if k in node:
            yield from _walk(node[k], seen)
    yield node


HEADER = '''"""{title}: rebuilt from its scan by Scandalous. Edit the parameters and run:
    python {name} out.step
Lengths in mm, angles in degrees, in the part's own frame (see PLACE_IN_SCAN_FRAME).{notes}
"""
import math
import sys

import cadquery as cq
from cadquery import Solid, Vector

'''

HELPERS = '''

# ---------------------------------------------------------------- building blocks
def outside(normal, offset):
    """Everything on the outer side of the plane normal . p = offset (to cut away)."""
    n = Vector(*normal).normalized()
    c = Vector(*CENTRE)
    return Solid.makeCylinder(BIG, BIG, c - n * (n.dot(c) - offset), n)


def prism(points, sweep):
    w = cq.Wire.makePolygon([Vector(*p) for p in points], close=True)
    return Solid.extrudeLinear(w, [], Vector(*sweep))


def cylinder(radius, start, axis, length):
    return Solid.makeCylinder(radius, length, Vector(*start), Vector(*axis))


def cone(apex, axis, half_angle, length):
    return Solid.makeCone(0, length * math.tan(math.radians(half_angle)), length, Vector(*apex), Vector(*axis))


def sphere(centre, diameter):
    return Solid.makeSphere(diameter / 2, Vector(*centre), angleDegrees1=-90)


def freeform_sweep(patch, sweep):
    """A fitted B-spline patch swept along `sweep` (the material under it, or the air over it)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    P = patch["poles"]
    poles = TColgp_Array2OfPnt(1, len(P), 1, len(P[0]))
    for i, row in enumerate(P):
        for j, p in enumerate(row):
            poles.SetValue(i + 1, j + 1, gp_Pnt(*p))

    def arr(vals, kind):
        a = kind(1, len(vals))
        for i, x in enumerate(vals):
            a.SetValue(i + 1, x)
        return a
    g = Geom_BSplineSurface(poles, arr(patch["u_knots"], TColStd_Array1OfReal), arr(patch["v_knots"], TColStd_Array1OfReal),
                            arr(patch["u_mults"], TColStd_Array1OfInteger), arr(patch["v_mults"], TColStd_Array1OfInteger),
                            patch["degree"], patch["degree"])
    (ua, ub), (va, vb) = patch["domain"]
    face = BRepBuilderAPI_MakeFace(g, ua, ub, va, vb, 1e-7).Face()
    return cq.Shape.cast(BRepPrimAPI_MakePrism(face, gp_Vec(*sweep)).Shape())


# ---------------------------------------------------------------- the part
'''

FOOTER = '''
if PLACE_IN_SCAN_FRAME:
    from OCP.gp import gp_Trsf
    _t = gp_Trsf()
    _t.SetValues(*[x for row in PART_TO_SCAN for x in row])
    part = part.moved(cq.Location(_t))
result = part
if "show_object" in globals():
    show_object(result)  # noqa: F821 - CQ-editor
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "part.step"
    cq.exporters.export(result, out)
    print(f"wrote {out}: {result.Volume():.1f} mm3")
'''


class _Writer:
    def __init__(self, model, recipe, origin, R):
        self.model, self.o, self.R = model, origin, R
        self.params, self.code, self.var, self.count, self.patches = [], [], {}, {}, {}
        self.base_z = None
        self.ext = {}                   # axis -> {"min": (value, unc), "max": ...} from axis-aligned outside faces
        for nd in _walk(recipe):
            if nd["op"] == "halfspace":
                k, side = self._aligned(nd["n"])
                if k is not None:
                    self.ext.setdefault(k, {})[side] = (self._d(nd), self._unc(nd))
        for k, sides in sorted(self.ext.items()):
            ax = "XYZ"[k]
            if "min" in sides:
                self.param(f"{ax}_MIN", intent(*sides["min"]), "outside face facing -" + ax.lower())
            if "max" in sides and "min" in sides:
                (a, ua), (b, ub) = sides["min"], sides["max"]
                self.param(f"LENGTH_{ax}", intent(b - a, float(np.hypot(ua, ub))), f"between the {ax.lower()} faces")
            elif "max" in sides:
                self.param(f"{ax}_MAX", intent(*sides["max"]), "outside face facing +" + ax.lower())

    # --- helpers
    def q(self, p):
        return self.R @ (np.asarray(p, float) - self.o)

    def qd(self, v):
        return self.R @ np.asarray(v, float)

    def _aligned(self, n):
        nq = self.qd(n)
        k = int(np.argmax(np.abs(nq)))
        if abs(abs(nq[k]) - 1) < 1e-4:
            return k, "max" if nq[k] > 0 else "min"
        return None, None

    def _d(self, nd):                     # the plane's coordinate along its axis in the part frame
        k, side = self._aligned(nd["n"])
        d = nd["d"] - nd["n"] @ self.o
        return d if side == "max" else -d

    def _unc(self, nd, scale=2.0, floor=0.02, cap=0.15):
        i = nd.get("region")
        rms = self.model.regions[i].rms if i is not None and i < len(self.model.regions) else 0.05
        return float(min(max(scale * rms, floor), cap))

    def param(self, name, value, comment=""):
        self.params.append((name, value, comment))
        return name

    def new(self, kind):
        self.count[kind] = self.count.get(kind, 0) + 1
        return f"{kind}_{self.count[kind]}"

    def pt(self, p, unc=0.05):
        return tuple(intent(float(x), unc) for x in self.q(p))

    def emit(self, node, name=None):
        if id(node) in self.var:
            return self.var[id(node)]
        op = node["op"]
        block = self._block(node)
        if block is not None:             # a box cut by its six outside faces (and maybe chamfers): one block
            rest = [self.emit(h) for h in block]
            v = name or self.new("shape").lower()
            line = ("Solid.makeBox(LENGTH_X, LENGTH_Y, LENGTH_Z, Vector(X_MIN, Y_MIN, Z_MIN))"
                    + "".join(f".cut({r})" for r in rest))
            self.code.append(f"{v} = {line}")
            self.var[id(node)] = v
            return v
        if op in ("cut", "fuse", "common"):
            a, b = self.emit(node["a"]), self.emit(node["b"])
            v = name or self.new("shape").lower()
            self.code.append(f"{v} = {a}.{ {'cut': 'cut', 'fuse': 'fuse', 'common': 'intersect'}[op] }({b})")
        else:
            v = name or self.new(op).lower()
            self.code.append(f"{v} = {self.leaf(node)}")
        self.var[id(node)] = v
        return v

    def _block(self, node):
        """For cut(...cut(box, plane)..., plane) with all six axis faces present: the non-axis planes, else None."""
        planes = []
        while node["op"] == "cut" and node["b"] is not None and node["b"]["op"] == "halfspace":
            planes.append(node["b"])
            node = node["a"]
        if node["op"] != "box" or any(len(self.ext.get(k, {})) < 2 for k in range(3)):
            return None
        sides = {self._aligned(p["n"]) for p in planes}
        if len({s for s in sides if s[0] is not None}) < 6:
            return None
        return [p for p in planes if self._aligned(p["n"])[0] is None]

    def leaf(self, nd):
        op, role = nd["op"], nd.get("role")
        if op == "box":
            return "Solid.makeBox(BIG, BIG, BIG, Vector(*CENTRE) - Vector(BIG, BIG, BIG) / 2)"
        if op == "halfspace":
            k, side = self._aligned(nd["n"])
            if k is not None:
                ax = "XYZ"[k]
                e = ["0", "0", "0"]
                e[k] = "1" if side == "max" else "-1"
                if side == "min":
                    return f"outside(({', '.join(e)}), -{ax}_MIN)"
                at = f"{ax}_MIN + LENGTH_{ax}" if "min" in self.ext[k] else f"{ax}_MAX"
                return f"outside(({', '.join(e)}), {at})"
            p = self.new("PLANE")
            nq = self.qd(nd["n"])
            self.param(f"{p}_NORMAL", _dir(nq), "a slanted outside face (chamfer)")
            self.param(f"{p}_OFFSET", intent(nd["d"] - nd["n"] @ self.o, self._unc(nd)))
            return f"outside({p}_NORMAL, {p}_OFFSET)"
        if op == "prism":
            pts = np.array([self.q(p) for p in nd["pts"]])
            sweep = self.qd(nd["vec"])
            if role == "step" and abs(abs(sweep[2]) - np.linalg.norm(sweep)) < 1e-6 and np.ptp(pts[:, 2]) < 1e-6:
                base = self._base(pts[0, 2])
                s = self.new("STEP")
                top = intent(pts[0, 2] + sweep[2], self._unc(nd))
                self.param(f"{s}_TOP", top, f"height of top face {nd.get('region')}")
                self.param(f"{s}_OUTLINE", [(intent(x, 0.05), intent(y, 0.05)) for x, y in pts[:, :2]],
                           "outline of that face seen from above")
                return f"prism([(x, y, {base}) for x, y in {s}_OUTLINE], (0, 0, {s}_TOP - {base}))"
            c = self.new("COLUMN")
            self.param(f"{c}_OUTLINE", [tuple(float(x) for x in p) for p in pts],    # exact: must stay planar
                       "outline of a freeform patch" if role == "column" else "")
            self.param(f"{c}_SWEEP", _vec(sweep))
            return f"prism({c}_OUTLINE, {c}_SWEEP)"
        if op == "cylinder":
            ax = self.qd(nd["axis"])
            if role == "peg" and abs(ax[2] - 1) < 1e-6:
                base = self._base(self.q(nd["base"])[2])
                s = self.new("PEG")
                c = self.q(nd["base"])
                self.param(f"{s}_CENTRE", (intent(c[0], 0.05), intent(c[1], 0.05)))
                self.param(f"{s}_DIAMETER", intent(2 * nd["r"], self._unc(nd, cap=0.1)))
                self.param(f"{s}_TOP", intent(c[2] + nd["h"], 0.05))
                return f"cylinder({s}_DIAMETER / 2, (*{s}_CENTRE, {base}), (0, 0, 1), {s}_TOP - {base})"
            s = self.new("HOLE" if role == "hole" else "BOSS")
            self.param(f"{s}_DIAMETER", intent(2 * nd["r"], self._unc(nd, cap=0.1)), f"surface {nd.get('region')}")
            self.param(f"{s}_START", self.pt(nd["base"]), "the tool runs from here along the axis")
            self.param(f"{s}_AXIS", _dir(ax))
            self.param(f"{s}_LENGTH", intent(nd["h"], 0.05))
            return f"cylinder({s}_DIAMETER / 2, {s}_START, {s}_AXIS, {s}_LENGTH)"
        if op == "cone":
            s = self.new("PIP" if role == "hole" else "CONE")
            deg = float(np.degrees(nd["alpha"]))
            self.param(f"{s}_HALF_ANGLE", intent(deg, 0.05) if abs(deg - round(deg)) < 1e-6 else round(deg, 2),
                       f"surface {nd.get('region')}; included angle is twice this")
            self.param(f"{s}_APEX", self.pt(nd["apex"]))
            self.param(f"{s}_AXIS", _dir(self.qd(nd["axis"])), "from the apex towards the mouth")
            self.param(f"{s}_LENGTH", intent(nd["h1"], 0.05), "apex to the end of the tool (past the mouth)")
            if nd["h0"] > 1e-9:
                return (f"cone({s}_APEX, {s}_AXIS, {s}_HALF_ANGLE, {s}_LENGTH).cut(cone({s}_APEX, {s}_AXIS, "
                        f"{s}_HALF_ANGLE, {_num(nd['h0'])}))")
            return f"cone({s}_APEX, {s}_AXIS, {s}_HALF_ANGLE, {s}_LENGTH)"
        if op == "sphere":
            s = self.new("DOME" if role == "dome" else "BALL")
            self.param(f"{s}_CENTRE", self.pt(nd["c"]), f"surface {nd.get('region')}")
            self.param(f"{s}_DIAMETER", intent(2 * nd["r"], self._unc(nd, cap=0.1)))
            return f"sphere({s}_CENTRE, {s}_DIAMETER)"
        if op == "bspline_sweep":
            surf = nd["surface"]
            if id(surf) not in self.patches:
                from scandalous.cad.freeform import K
                P = surf.poles()
                Pq = (P.reshape(-1, 3) - self.o) @ self.R.T
                ku, mu = np.unique(surf.tu, return_counts=True)
                kv, mv = np.unique(surf.tv, return_counts=True)
                name = self.new("FREEFORM")
                self.patches[id(surf)] = name
                self.params.append((name, {
                    "degree": K, "domain": [list(map(float, d)) for d in surf.domain],
                    "u_knots": ku.tolist(), "u_mults": mu.tolist(), "v_knots": kv.tolist(), "v_mults": mv.tolist(),
                    "poles": np.round(Pq, 5).reshape(P.shape).tolist()},
                    f"B-spline patch fitted to surface {nd.get('region')} (control points, part frame)"))
            return f"freeform_sweep({self.patches[id(surf)]}, {_vec(self.qd(nd['vec']))})"
        raise ValueError(f"no script form for {op}")

    def _base(self, z):
        if self.base_z is None:
            self.base_z = self.param("BASE_Z", intent(z, 0.05), "bottom of the stepped body")
        return self.base_z


def script(model, recipe, up=None, title="part", name="part_cad.py", centre=None, big=None):
    """The cadquery script (text) that rebuilds `recipe` (from build_solid(..., keep=...))."""
    o, R = part_frame(model, recipe, up)
    w = _Writer(model, recipe, o, R)
    w.emit(recipe, "part")
    V = model.snapped()
    c = w.q((V.min(0) + V.max(0)) / 2) if centre is None else w.q(centre)
    L = float(np.linalg.norm(np.ptp(V, axis=0))) * 4 + 20 if big is None else big
    T = np.c_[R.T, o]                     # part -> scan: p = R^T q + o
    notes = ""
    if w.patches:
        notes = "\nFreeform patches are data (FREEFORM_*): they move with the frame but have no editable dimensions."
    lines = [HEADER.format(title=title, name=name, notes=notes)]
    lines.append("# ---------------------------------------------------------------- parameters")
    for pname, value, comment in w.params:
        if isinstance(value, dict):
            continue
        text = value if isinstance(value, str) else repr(value)
        lines.append(f"{pname} = {text}" + (f"  # {comment}" if comment else ""))
    lines += ["", "PLACE_IN_SCAN_FRAME = False  # True: put the part back where it was scanned",
              f"PART_TO_SCAN = {np.round(T, 9).tolist()}",
              f"CENTRE = {_vec(c)}  # where the construction volumes are centred",
              f"BIG = {_num(L)}  # their size"]
    for pname, value, comment in w.params:
        if isinstance(value, dict):
            lines += ["", f"# {comment}", f"{pname} = {value!r}"]
    lines.append(HELPERS)
    lines += w.code
    lines.append(FOOTER)
    return "\n".join(lines)


def write_script(path, model, recipe, up=None, title=None):
    import os
    text = script(model, recipe, up, title=title or os.path.basename(str(path)).removesuffix("_cad.py"),
                  name=os.path.basename(str(path)))
    with open(path, "w") as f:
        f.write(text)
    return text
