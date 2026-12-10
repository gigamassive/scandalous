# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools an agent calls on a Workspace. Each takes the workspace plus JSON arguments and returns a small JSON-able dict.

Errors never escape: a failing tool returns {"error": "..."}. Every tool is registered in REGISTRY with its name,
description and JSON schema, so a server (MCP or otherwise) can list and call them without a hand-kept list.
No tool touches the scanner: nothing here imports scandalous_plugins.drivers.einscan_hx.device, scandalous_plugins.drivers.einscan_hx.hid or scandalous_plugins.drivers.einscan_hx.v4l2.
"""
import functools

import numpy as np

from scandalous.interfaces.provider import image_block
from scandalous.agent import render
from scandalous.agent.workspace import Workspace, WorkspaceError, kind_of  # noqa: F401  (Workspace re-exported for callers)

REGISTRY = {}

VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
NAME = {"type": "string", "description": "Object name, as list_objects shows it"}
NEW_NAME = {"type": "string", "description": "Name for the result; default: replace the object in place"}


def tool(description, properties=None, required=()):
    schema = {"type": "object", "properties": properties or {}, "required": list(required), "additionalProperties": False}

    def wrap(fn):
        @functools.wraps(fn)
        def safe(ws, **args):
            try:
                missing = [k for k in schema["required"] if k not in args]
                unknown = [k for k in args if k not in schema["properties"]]
                if missing or unknown:
                    raise WorkspaceError("; ".join(([f"missing argument(s): {', '.join(missing)}"] if missing else []) +
                                                   ([f"unknown argument(s): {', '.join(unknown)}"] if unknown else [])))
                return fn(ws, **args)
            except (WorkspaceError, ValueError, KeyError, IndexError, TypeError, OSError) as e:
                return {"error": str(e) or type(e).__name__}
            except Exception as e:                      # still never raised to the caller
                return {"error": f"{type(e).__name__}: {e}"}
        REGISTRY[fn.__name__] = {"name": fn.__name__, "description": description, "input_schema": schema, "fn": safe}
        return safe
    return wrap


def call(ws, name, args=None):
    """Run a registered tool by name; unknown names are an error result too."""
    if name not in REGISTRY:
        return {"error": f"unknown tool {name!r}"}
    return REGISTRY[name]["fn"](ws, **(args or {}))


def describe_tools():
    """[{name, description, input_schema}] for every tool."""
    return [{k: t[k] for k in ("name", "description", "input_schema")} for t in REGISTRY.values()]


# --- helpers
def _vec(v, what="vector"):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise WorkspaceError(f"{what} must be three numbers")
    return a


def _unit(v, what="normal"):
    a = _vec(v, what)
    n = np.linalg.norm(a)
    if n < 1e-12:
        raise WorkspaceError(f"{what} must not be zero")
    return a / n


def _axis(axis):
    if isinstance(axis, str):
        if axis.lower() not in ("x", "y", "z"):
            raise WorkspaceError("axis must be x, y, z or a direction [x, y, z]")
        return np.eye(3)["xyz".index(axis.lower())]
    return _unit(axis, "axis")


def _points(obj):
    return np.asarray(obj["V"] if kind_of(obj) == "mesh" else obj["points"], float)


def _round(a, nd=3):
    return [round(float(x), nd) for x in np.ravel(a)]


def _closed(F):
    """True when every edge is shared by exactly two faces."""
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return False
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool((counts == 2).all())


def _rotation(deg):
    rx, ry, rz = np.radians(_vec(deg, "rotate_deg"))
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _apply(obj, A, t):
    """obj with every position mapped by x -> A x + t (A = rotation times uniform scale)."""
    out = dict(obj)
    if kind_of(obj) == "mesh":
        out["V"] = np.asarray(obj["V"], float) @ A.T + t
        return out
    out["points"] = (np.asarray(obj["points"], float) @ A.T + t).astype(np.float32)
    out["origins"] = (np.asarray(obj["origins"], float) @ A.T + t).astype(np.float32)
    for key in ("board", "level"):
        plane = np.asarray(obj.get(key, np.zeros(0)), float)
        if len(plane) == 6:
            n = A @ plane[3:]
            out[key] = np.r_[A @ plane[:3] + t, n / np.linalg.norm(n)]
    return out


def _section_values(obj, c, n, tol):
    """Points of the object on the plane (c, n): mesh edges crossing it, or scan points within tol of it."""
    if kind_of(obj) == "scan":
        P = np.asarray(obj["points"], float)
        return P[np.abs((P - c) @ n) <= tol]
    V, F = np.asarray(obj["V"], float), np.asarray(obj["F"], np.int64)
    h = (V - c) @ n
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ha, hb = h[F[:, a]], h[F[:, b]]
        cross = (ha * hb < 0)
        s = ha[cross] / (ha[cross] - hb[cross])
        out.append(V[F[cross, a]] + s[:, None] * (V[F[cross, b]] - V[F[cross, a]]))
        out.append(V[F[(ha == 0), a]])
    return np.vstack(out) if out else np.zeros((0, 3))


def _clip_mesh(V, F, c, n):
    """Keep the part of the mesh on the +n side of the plane, splitting the triangles that cross it."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    h = (V - c) @ n
    inside = h[F] >= 0
    cnt = inside.sum(1)
    newV, newF = [V], [F[cnt == 3]]
    base = len(V)

    def cut(p, q):                               # point on the plane along edge p -> q (vertex index arrays)
        s = h[p] / (h[p] - h[q])
        return V[p] + s[:, None] * (V[q] - V[p])

    for keep_n in (1, 2):
        sel = F[cnt == keep_n]
        if len(sel) == 0:
            continue
        ins = inside[cnt == keep_n]
        # rotate each triangle so the odd vertex (the kept one for 1, the dropped one for 2) comes first; winding kept
        odd = np.argmax(ins if keep_n == 1 else ~ins, axis=1)
        T = np.stack([sel[np.arange(len(sel)), (odd + k) % 3] for k in range(3)], 1)
        A, B, C = T[:, 0], T[:, 1], T[:, 2]
        pAB, pAC = cut(A, B), cut(A, C)
        iAB = base + np.arange(len(T)); iAC = iAB + len(T)
        newV += [pAB, pAC]; base += 2 * len(T)
        if keep_n == 1:
            newF.append(np.stack([A, iAB, iAC], 1))
        else:
            newF += [np.stack([iAB, B, C], 1), np.stack([iAB, C, iAC], 1)]
    V2, F2 = np.vstack(newV), np.vstack(newF)
    from scandalous.geometry.mesh import weld
    V2, F2 = weld(V2, F2, tol=1e-6)            # the cut points of neighbouring triangles coincide
    used = np.unique(F2)
    remap = -np.ones(len(V2), np.int64); remap[used] = np.arange(len(used))
    return V2[used], remap[F2]


def _summary(name, obj):
    P = _points(obj)
    out = {"name": name, "kind": kind_of(obj)}
    if kind_of(obj) == "mesh":
        out["faces"] = int(len(obj["F"]))
    else:
        out["points"] = int(len(P))
    if len(P):
        out["size_mm"] = _round(P.max(0) - P.min(0), 2)
    return out


# --- tools
@tool("List the scans and meshes in the workspace, with their size in mm.")
def list_objects(ws):
    return {"objects": [_summary(n, o) for n, o in ws.objects.items()]}


@tool("Load a saved scan (*_scan.npz from Scandalous) or a mesh (.stl) from the workspace folder.",
      {"path": {"type": "string", "description": "File path inside the workspace folder"}, "name": NAME}, ["path"])
def load(ws, path, name=None):
    name = ws.load(path, name)
    return {"loaded": name, **_summary(name, ws.objects[name])}


@tool("Describe one object: kind, bounding box (min, max), size along x, y, z in mm, point or face count, and whether a "
      "mesh is closed (watertight). Scans also report whether they carry the marker-board plane.",
      {"name": NAME}, ["name"])
def object_info(ws, name):
    obj = ws.get(name)
    P = _points(obj)
    info = _summary(name, obj)
    if len(P):
        info["bbox_min"], info["bbox_max"] = _round(P.min(0)), _round(P.max(0))
    if kind_of(obj) == "mesh":
        info["vertices"] = int(len(obj["V"]))
        info["closed"] = _closed(obj["F"])
    else:
        info["has_board_plane"] = len(np.asarray(obj.get("board", []))) == 6
        info["frames"] = int(len(np.unique(obj["frames"]))) if len(obj["frames"]) else 0
    return info


@tool("Render an object to PNG images from named views so you can see its shape. Views: " + ", ".join(render.VIEWS) +
      ". Images are orthographic and grey: meshes are lit, scans are points shaded by depth (near is dark). A scan that "
      "carries the board plane is shown levelled on the board.",
      {"name": NAME,
       "views": {"type": "array", "items": {"type": "string", "enum": list(render.VIEWS)},
                 "description": "Default: top, front, side, iso"},
       "size": {"type": "integer", "minimum": 64, "maximum": 2048, "description": "Image width and height in pixels"}},
      ["name"])
def render_views(ws, name, views=None, size=512):
    obj = ws.get(name)
    views = list(views or ["top", "front", "side", "iso"])
    bad = [v for v in views if v not in render.VIEWS]
    if bad:
        raise WorkspaceError(f"unknown view(s) {', '.join(bad)}; choose from {', '.join(render.VIEWS)}")
    size = int(size)
    if not 64 <= size <= 2048:
        raise WorkspaceError("size must be 64 to 2048 pixels")
    if kind_of(obj) == "mesh":
        if len(obj["F"]) == 0:
            raise WorkspaceError(f"{name} has no faces")
        draw = lambda v: render.render_mesh(obj["V"], obj["F"], v, size)  # noqa: E731
    else:
        P = np.asarray(obj["points"], float)
        if len(P) == 0:
            raise WorkspaceError(f"{name} has no points")
        if len(np.asarray(obj.get("board", []))) == 6:
            from scandalous.scanning.scan import level_on_board
            P = level_on_board(P, obj["board"])
        draw = lambda v: render.render_points(P, v, size)  # noqa: E731
    return {"name": name, "images": [{"view": v, "width": size, "height": size, "mime_type": "image/png",
                                      "png_base64": image_block(render.png(draw(v)))["source"]["data"]} for v in views]}


@tool("Measure an object in mm. mode 'distance': between points a and b, also reported between the object's surface points "
      "nearest to them. mode 'extent': overall length along an axis (x, y, z or a direction). mode 'section': width of the "
      "cross-section through the plane (point, normal), measured along an in-plane direction `along`.",
      {"name": NAME,
       "mode": {"type": "string", "enum": ["distance", "extent", "section"]},
       "a": VEC3, "b": VEC3,
       "axis": {"description": "x, y, z or a direction [x, y, z]", "oneOf": [{"type": "string"}, VEC3]},
       "point": VEC3, "normal": VEC3,
       "along": {"description": "x, y, z or a direction in the plane", "oneOf": [{"type": "string"}, VEC3]},
       "tolerance": {"type": "number", "description": "section on a scan: points within this many mm of the plane (default 0.5)"}},
      ["name", "mode"])
def measure(ws, name, mode, a=None, b=None, axis=None, point=None, normal=None, along=None, tolerance=0.5):
    obj = ws.get(name)
    P = _points(obj)
    if len(P) == 0:
        raise WorkspaceError(f"{name} is empty")
    if mode == "distance":
        if a is None or b is None:
            raise WorkspaceError("distance needs points a and b")
        a, b = _vec(a, "a"), _vec(b, "b")
        from scipy.spatial import cKDTree
        d, i = cKDTree(P).query([a, b])
        sa, sb = P[i[0]], P[i[1]]
        return {"mode": mode, "distance_mm": round(float(np.linalg.norm(b - a)), 4),
                "surface_a": _round(sa), "surface_b": _round(sb),
                "surface_distance_mm": round(float(np.linalg.norm(sb - sa)), 4),
                "a_off_surface_mm": round(float(d[0]), 4), "b_off_surface_mm": round(float(d[1]), 4)}
    if mode == "extent":
        u = _axis(axis if axis is not None else "x")
        h = P @ u
        return {"mode": mode, "axis": _round(u, 6), "length_mm": round(float(h.max() - h.min()), 4),
                "from_mm": round(float(h.min()), 4), "to_mm": round(float(h.max()), 4)}
    if mode == "section":
        if point is None or normal is None or along is None:
            raise WorkspaceError("section needs point, normal and along")
        c, n = _vec(point, "point"), _unit(normal)
        u = _axis(along)
        u = u - (u @ n) * n
        if np.linalg.norm(u) < 1e-9:
            raise WorkspaceError("along must not be parallel to the plane normal")
        u /= np.linalg.norm(u)
        S = _section_values(obj, c, n, float(tolerance))
        if len(S) == 0:
            raise WorkspaceError("the plane does not cut the object")
        h = S @ u
        return {"mode": mode, "width_mm": round(float(h.max() - h.min()), 4), "along": _round(u, 6),
                "from": _round(S[np.argmin(h)]), "to": _round(S[np.argmax(h)]), "samples": int(len(S))}
    raise WorkspaceError("mode must be distance, extent or section")


@tool("Move an object: rotate (degrees about x, then y, then z), then uniformly scale, then translate (mm). Rotation and "
      "scale act about the object's bounding-box centre, or about the origin with about='origin'.",
      {"name": NAME, "rotate_deg": VEC3, "scale": {"type": "number", "exclusiveMinimum": 0},
       "translate": VEC3, "about": {"type": "string", "enum": ["center", "origin"]}, "new_name": NEW_NAME},
      ["name"])
def transform(ws, name, rotate_deg=None, scale=1.0, translate=None, about="center", new_name=None):
    obj = ws.get(name)
    scale = float(scale)
    if not scale > 0:
        raise WorkspaceError("scale must be positive")
    A = scale * (_rotation(rotate_deg) if rotate_deg is not None else np.eye(3))
    P = _points(obj)
    pivot = (P.min(0) + P.max(0)) / 2 if (about == "center" and len(P)) else np.zeros(3)
    t = pivot - A @ pivot + (_vec(translate, "translate") if translate is not None else 0)
    out = new_name or name
    ws.put(out, _apply(obj, A, t), f"transform {name}")
    return _summary(out, ws.objects[out])


@tool("Cut an object with a plane (point, normal) and keep one side: 'above' keeps the side the normal points to. "
      "Cut meshes are left open along the cut.",
      {"name": NAME, "point": VEC3, "normal": VEC3, "keep": {"type": "string", "enum": ["above", "below"]},
       "new_name": NEW_NAME},
      ["name", "point", "normal"])
def cut_by_plane(ws, name, point, normal, keep="above", new_name=None):
    obj = ws.get(name)
    c, n = _vec(point, "point"), _unit(normal)
    if keep not in ("above", "below"):
        raise WorkspaceError("keep must be above or below")
    n = n if keep == "above" else -n
    if kind_of(obj) == "mesh":
        V, F = _clip_mesh(obj["V"], obj["F"], c, n)
        if len(F) == 0:
            raise WorkspaceError("nothing is left on that side of the plane")
        new = {"V": V, "F": F}
    else:
        m = (np.asarray(obj["points"], float) - c) @ n >= 0
        if not m.any():
            raise WorkspaceError("nothing is left on that side of the plane")
        new = dict(obj)
        for k in ("points", "origins", "frames"):
            new[k] = np.asarray(obj[k])[m]
    out = new_name or name
    ws.put(out, new, f"cut {name}")
    res = _summary(out, new)
    if kind_of(new) == "scan":
        res["removed_points"] = int(len(obj["points"]) - len(new["points"]))
    return res


@tool("Turn a scan into a closed, printable mesh (screened Poisson, as Scandalous's Mesh button). A scan on the marker board "
      "gets a flat base; the mesh is levelled so the board is z = 0 unless level=false.",
      {"name": NAME, "voxel": {"type": "number", "minimum": 0.1, "maximum": 5, "description": "Detail in mm (default 0.5)"},
       "normal_radius": {"type": "number", "minimum": 0.2, "maximum": 20, "description": "mm (default 2)"},
       "keep_board": {"type": "boolean"}, "level": {"type": "boolean"}, "new_name": NEW_NAME},
      ["name"])
def mesh_scan(ws, name, voxel=0.5, normal_radius=2.0, keep_board=False, level=True, new_name=None):
    from scandalous.scanning.scan import level_on_board, mesh_scan as _mesh_scan
    obj = ws.get(name)
    if kind_of(obj) != "scan":
        raise WorkspaceError(f"{name} is already a mesh")
    if len(obj["points"]) < 1000:
        raise WorkspaceError(f"{name} has too few points to mesh ({len(obj['points'])})")
    log = []
    V, F = _mesh_scan(obj, voxel=float(voxel), normal_radius=float(normal_radius), keep_board=bool(keep_board),
                      log=log.append)
    plane = np.asarray(obj.get("board", [])) if len(np.asarray(obj.get("board", []))) == 6 else np.asarray(obj.get("level", []))
    if level:
        V = level_on_board(V, plane)
    out = new_name or ws.unique_name(f"{name}_mesh")
    ws.put(out, {"V": np.asarray(V, float), "F": np.asarray(F, np.int64)}, f"mesh {name}")
    return {**_summary(out, ws.objects[out]), "closed": _closed(F), "log": log[-5:]}


@tool("Merge scans of one object taken in different orientations into one scan, aligned by shape. The first scan stays "
      "put. Symmetric shapes can fit more than one way: the result lists each added scan's fit and how many plausible "
      "alternatives exist; call again with picks (one index per added scan, 0 = best) to choose another.",
      {"names": {"type": "array", "items": {"type": "string"}, "minItems": 2},
       "picks": {"type": "array", "items": {"type": "integer", "minimum": 0}},
       "rotations": {"type": "integer", "minimum": 100, "maximum": 20000,
                     "description": "Coarse search size (default 5000); fewer is faster but may miss the fit"},
       "new_name": NEW_NAME},
      ["names"])
def merge_scans(ws, names, picks=None, rotations=None, new_name=None):
    from scandalous.geometry import merge as M
    scans = [ws.get(n) for n in names]
    if any(kind_of(s) != "scan" for s in scans):
        raise WorkspaceError("merge_scans takes scans, not meshes")
    n_rot = int(rotations or M.N_ROTATIONS)
    keep = M.N_REFINED if n_rot >= M.N_ROTATIONS else max(10, M.N_REFINED * n_rot // M.N_ROTATIONS)
    cache = ws.merge_cache.setdefault((tuple(names), n_rot), {})
    log = []
    result = M.merge_scans(scans, picks=picks, cache=cache, n_rot=n_rot, keep=keep, log=log.append)
    out = new_name or ws.unique_name("merged")
    ws.put(out, result["scan"], f"merge {', '.join(names)}")
    added = [{"scan": names[k + 1], "pick": int(p), "plausible_fits": int(M.plausible(f)),
              "ambiguous": bool(M.is_ambiguous(f)), "score": round(float(f[p % len(f)].score), 3)}
             for k, (f, p) in enumerate(zip(result["fits"], result["picks"]))]
    return {**_summary(out, ws.objects[out]), "fits": added, "notes": M.describe(result),
            "next_picks": M.next_picks(result["fits"], result["picks"])}


_CANDIDATE_VIEWS = ["front", "iso"]    # two views used by alignment_candidates


@tool(
    "Show the top n alignment candidates for one added scan so you can compare them visually before committing. "
    "For each candidate the moving scan (orange) is shown overlaid on the fixed scan (grey) from two views. "
    "Compare small features — holes, pips, text, asymmetric edges — to judge which alignment is geometrically correct. "
    "When two candidates look equally good, ask the user to decide before calling pick_alignment.",
    {"names": {"type": "array", "items": {"type": "string"}, "minItems": 2,
               "description": "Same list as merge_scans; names[0] is fixed"},
     "scan_index": {"type": "integer", "minimum": 2,
                    "description": "1-based index of the scan in names whose candidates to show (e.g. 2 for the second scan)"},
     "n": {"type": "integer", "minimum": 1, "maximum": 10,
           "description": "Number of candidates to render (default 4)"},
     "rotations": {"type": "integer", "minimum": 100, "maximum": 20000,
                   "description": "Coarse-search size (default 5000); fewer is faster but may miss the best fit"},
     "size": {"type": "integer", "minimum": 64, "maximum": 2048,
              "description": "Image width and height in pixels (default 512)"}},
    ["names", "scan_index"])
def alignment_candidates(ws, names, scan_index, n=4, rotations=None, size=512):
    from scandalous.geometry import merge as M
    scans = [ws.get(nm) for nm in names]
    if any(kind_of(s) != "scan" for s in scans):
        raise WorkspaceError("alignment_candidates takes scans, not meshes")
    idx = int(scan_index)
    if idx < 2 or idx > len(names):
        raise WorkspaceError(f"scan_index must be between 2 and {len(names)}")
    n = max(1, min(int(n), 10))
    size = int(size)
    if not 64 <= size <= 2048:
        raise WorkspaceError("size must be 64 to 2048 pixels")
    n_rot = int(rotations or M.N_ROTATIONS)
    keep = M.N_REFINED if n_rot >= M.N_ROTATIONS else max(10, M.N_REFINED * n_rot // M.N_ROTATIONS)

    # Build the fixed cloud from the first scan only (or the already-cached alignment chain).
    # For the common 2-scan case this is exact; for idx > 2 we use scans[0] as an approximation
    # and note that merge_scans + pick_alignment will do the full multi-scan alignment.
    fixed_scan = scans[0]
    moving_scan = scans[idx - 1]

    # Use the merge cache shared with merge_scans if it exists; otherwise populate it.
    cache_key = (tuple(names), n_rot)
    cache = ws.merge_cache.setdefault(cache_key, {})
    sub_key = ()            # for the first added scan (k=0, picks[:0] = ())
    k = idx - 2             # 0-based index of this added scan
    # Rebuild the fixed cloud from placed scans if the merge cache already has earlier results.
    # For k=0 (scan_index=2) the fixed cloud is always just scans[0].
    fixed_parts = M.object_part(fixed_scan)   # (P, O, frames)
    moving_part = M.object_part(moving_scan)

    sub_cache = cache.setdefault(k, {})
    if sub_key not in sub_cache:
        log_lines = []
        fixed_tuple = (fixed_parts[0], fixed_parts[1])
        moving_tuple = (moving_part[0], moving_part[1])
        sub_cache[sub_key] = M.register(moving_tuple, fixed_tuple, n_rot=n_rot, keep=keep, log=log_lines.append)

    fits = sub_cache[sub_key]
    if not fits:
        raise WorkspaceError(f"could not find any alignment for scan {idx}")

    n_plausible = M.plausible(fits)
    n_show = min(n, n_plausible, len(fits))

    fixed_pts = fixed_parts[0]
    moving_pts_raw = moving_part[0]
    views = _CANDIDATE_VIEWS

    candidates = []
    for i in range(n_show):
        a = fits[i]
        moved = moving_pts_raw @ a.R.T + a.t
        images = [
            {"view": v, "width": size, "height": size, "mime_type": "image/png",
             "png_base64": image_block(render.render_pair(fixed_pts, moved, v, size))["source"]["data"]}
            for v in views
        ]
        candidates.append({
            "candidate_index": i,
            "score": round(float(a.score), 3),
            "overlap": round(float(a.overlap), 3),
            "conflict": round(float(a.conflict), 3),
            "rms_mm": round(float(a.rms), 3) if np.isfinite(a.rms) else None,
            "images": images,
        })

    return {
        "scan": names[idx - 1],
        "fixed": names[0],
        "plausible_fits": n_plausible,
        "shown": n_show,
        "candidates": candidates,
    }


@tool(
    "Re-run merge_scans with a specific alignment candidate chosen for one of the added scans. "
    "Call this after reviewing alignment_candidates images. "
    "candidate_index is 0-based: 0 selects the highest-scored fit.",
    {"names": {"type": "array", "items": {"type": "string"}, "minItems": 2},
     "scan_index": {"type": "integer", "minimum": 2,
                    "description": "1-based index of the scan in names whose pick to change"},
     "candidate_index": {"type": "integer", "minimum": 0,
                         "description": "0-based candidate to use (0 = best score)"},
     "rotations": {"type": "integer", "minimum": 100, "maximum": 20000,
                   "description": "Must match the value used when candidates were computed (default 5000)"},
     "new_name": NEW_NAME},
    ["names", "scan_index", "candidate_index"])
def pick_alignment(ws, names, scan_index, candidate_index, rotations=None, new_name=None):
    from scandalous.geometry import merge as M
    scans = [ws.get(nm) for nm in names]
    if any(kind_of(s) != "scan" for s in scans):
        raise WorkspaceError("pick_alignment takes scans, not meshes")
    idx = int(scan_index)
    if idx < 2 or idx > len(names):
        raise WorkspaceError(f"scan_index must be between 2 and {len(names)}")
    n_rot = int(rotations or M.N_ROTATIONS)
    keep = M.N_REFINED if n_rot >= M.N_ROTATIONS else max(10, M.N_REFINED * n_rot // M.N_ROTATIONS)
    cache = ws.merge_cache.setdefault((tuple(names), n_rot), {})
    picks = [0] * (len(names) - 1)
    picks[idx - 2] = int(candidate_index)
    log = []
    result = M.merge_scans(scans, picks=picks, cache=cache, n_rot=n_rot, keep=keep, log=log.append)
    out = new_name or ws.unique_name("merged")
    ws.put(out, result["scan"], f"pick_alignment {', '.join(names)} scan={idx} candidate={candidate_index}")
    added = [{"scan": names[k + 1], "pick": int(p), "plausible_fits": int(M.plausible(f)),
              "ambiguous": bool(M.is_ambiguous(f)), "score": round(float(f[p % len(f)].score), 3)}
             for k, (f, p) in enumerate(zip(result["fits"], result["picks"]))]
    return {**_summary(out, ws.objects[out]), "fits": added, "notes": M.describe(result)}


@tool("Write a mesh as a binary STL inside the workspace folder. Refuses to replace an existing file unless overwrite=true.",
      {"name": NAME, "path": {"type": "string", "description": "File name or path inside the workspace folder"},
       "overwrite": {"type": "boolean"}},
      ["name", "path"])
def save_stl(ws, name, path, overwrite=False):
    p = ws.save_stl(name, path, overwrite=bool(overwrite))
    return {"saved": p, "faces": int(len(ws.objects[name]["F"]))}


@tool("Undo the last change (load, transform, cut, mesh or merge).")
def undo(ws):
    what, name = ws.undo()
    return {"undone": what, "object": name, "exists": name in ws.objects}


# --- helpers for region / clip tools
def _per_point_keys(obj):
    """Names of arrays in a scan whose length equals the point count (not plane params board/level)."""
    n = len(obj["points"])
    plane_keys = {"board", "level"}
    return [k for k, v in obj.items()
            if k not in plane_keys and isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n]


def _filter_scan(obj, mask):
    """New scan dict with only the rows where mask is True; all per-point arrays are kept aligned."""
    new = dict(obj)
    for k in _per_point_keys(obj):
        new[k] = np.asarray(obj[k])[mask]
    return new


def _fit_plane_svd(pts):
    """Best-fit plane through pts via SVD. Returns (point_on_plane, unit_normal)."""
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
    n = Vt[-1]
    return c, n / np.linalg.norm(n)


@tool(
    "Segment a scan into labelled regions (planes, surfaces, clumps). Call this before keep_regions or remove_regions. "
    "Look at the returned images to see which number belongs to which part, then ask the user to confirm before editing. "
    "Returns region summaries (label, kind, point_count, centroid, bbox_size; plane regions also include plane_point, "
    "plane_normal, plane_rms) and one numbered colour image per view.",
    {"name": NAME,
     "views": {"type": "array", "items": {"type": "string", "enum": list(render.VIEWS)},
               "description": "Views to render (default: top, front, side, iso)"},
     "size": {"type": "integer", "minimum": 64, "maximum": 2048,
              "description": "Image width and height in pixels (default 512)"}},
    ["name"])
def segment_regions(ws, name, views=None, size=512):
    from scandalous.geometry.segment import segment
    obj = ws.get(name)
    if kind_of(obj) == "mesh":
        raise WorkspaceError(f"{name} is a mesh; segment_regions works on scans only")
    views = list(views or ["top", "front", "side", "iso"])
    bad = [v for v in views if v not in render.VIEWS]
    if bad:
        raise WorkspaceError(f"unknown view(s) {', '.join(bad)}; choose from {', '.join(render.VIEWS)}")
    size = int(size)
    if not 64 <= size <= 2048:
        raise WorkspaceError("size must be 64 to 2048 pixels")
    labels, regions = segment(obj)
    # Store labels on the workspace object so keep_regions / remove_regions can use them
    new_obj = dict(obj, _region_labels=labels.astype(np.int32))
    ws.put(name, new_obj, f"segment {name}")
    region_pngs = render.render_regions(obj, labels, views=views, size=size)
    images = [{"view": v, "width": size, "height": size, "mime_type": "image/png",
               "png_base64": image_block(region_pngs[v])["source"]["data"]} for v in views]
    return {"name": name, "regions": regions, "images": images}


@tool(
    "Keep only the listed region labels in a scan and discard all other points. "
    "Run segment_regions first and inspect the images; ask the user to confirm before calling this. "
    "Every per-point array (points, origins, frames, region labels, …) is trimmed consistently. Undoable.",
    {"name": NAME,
     "labels": {"type": "array", "items": {"type": "integer", "minimum": 1},
                "description": "Region labels to keep (integers from segment_regions output)"}},
    ["name", "labels"])
def keep_regions(ws, name, labels):
    obj = ws.get(name)
    if kind_of(obj) == "mesh":
        raise WorkspaceError(f"{name} is a mesh; keep_regions works on scans only")
    if "_region_labels" not in obj:
        raise WorkspaceError(f"{name} has no region labels; run segment_regions first")
    rl = np.asarray(obj["_region_labels"], np.int32)
    mask = np.isin(rl, labels)
    if not mask.any():
        raise WorkspaceError(f"no points belong to labels {labels}")
    removed = int((~mask).sum())
    new = _filter_scan(obj, mask)
    ws.put(name, new, f"keep_regions {name} labels={labels}")
    return {**_summary(name, new), "removed_points": removed}


@tool(
    "Remove the listed region labels from a scan and keep everything else. "
    "Run segment_regions first and inspect the images; ask the user to confirm before calling this. "
    "Every per-point array (points, origins, frames, region labels, …) is trimmed consistently. Undoable.",
    {"name": NAME,
     "labels": {"type": "array", "items": {"type": "integer", "minimum": 1},
                "description": "Region labels to remove (integers from segment_regions output)"}},
    ["name", "labels"])
def remove_regions(ws, name, labels):
    obj = ws.get(name)
    if kind_of(obj) == "mesh":
        raise WorkspaceError(f"{name} is a mesh; remove_regions works on scans only")
    if "_region_labels" not in obj:
        raise WorkspaceError(f"{name} has no region labels; run segment_regions first")
    rl = np.asarray(obj["_region_labels"], np.int32)
    mask = ~np.isin(rl, labels)
    if not mask.any():
        raise WorkspaceError(f"removing labels {labels} would leave no points")
    removed = int((~mask).sum())
    new = _filter_scan(obj, mask)
    ws.put(name, new, f"remove_regions {name} labels={labels}")
    return {**_summary(name, new), "removed_points": removed}


@tool(
    "Cut a scan with a plane and keep one side. The plane can come from three or more picked [x,y,z] points "
    "(best-fit plane through them) or from a region label — use segment_regions first so plane regions have a "
    "fitted plane. keep='above' keeps the side the plane normal points to; keep='below' keeps the other side. "
    "Reports how many points were removed. Every per-point array is trimmed consistently. Undoable. "
    "Rejects meshes with a clear error.",
    {"name": NAME,
     "from": {"oneOf": [
         {"type": "array",
          "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
          "minItems": 3,
          "description": "Three or more [x, y, z] points on the plane (best-fit plane through them)"},
         {"type": "integer", "minimum": 1,
          "description": "Region label number; uses that region's fitted plane (must be a 'plane' kind region)"}
     ], "description": "Plane source: list of 3+ xyz points, or a region label"},
     "keep": {"type": "string", "enum": ["above", "below"],
              "description": "Which side to keep (default: above)"}},
    ["name", "from"])
def clip_plane(ws, name, keep="above", **kwargs):
    source = kwargs.get("from")
    if source is None:
        raise WorkspaceError("clip_plane needs a 'from' argument (list of points or region label)")
    obj = ws.get(name)
    if kind_of(obj) == "mesh":
        raise WorkspaceError(f"{name} is a mesh; clip_plane works on scans only")
    if keep not in ("above", "below"):
        raise WorkspaceError("keep must be above or below")

    if isinstance(source, (int, float)):
        # Plane from a region label
        label = int(source)
        if "_region_labels" not in obj:
            raise WorkspaceError(f"{name} has no region labels; run segment_regions first")
        # Retrieve plane from the most recent segment result
        from scandalous.geometry.segment import segment
        labels_arr, regions = segment(obj)
        region = next((r for r in regions if r["label"] == label), None)
        if region is None:
            raise WorkspaceError(f"region {label} not found")
        if region["kind"] != "plane":
            raise WorkspaceError(f"region {label} is kind '{region['kind']}', not 'plane'; cannot extract a plane from it")
        c = np.asarray(region["plane_point"], float)
        n = np.asarray(region["plane_normal"], float)
    else:
        # Plane from 3+ xyz points
        pts = np.asarray(source, float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
            raise WorkspaceError("'from' as points must be a list of at least 3 [x, y, z] triplets")
        if not np.isfinite(pts).all():
            raise WorkspaceError("all points must be finite numbers")
        c, n = _fit_plane_svd(pts)

    n = n if keep == "above" else -n
    P = np.asarray(obj["points"], float)
    mask = (P - c) @ n >= 0
    if not mask.any():
        raise WorkspaceError("nothing is left on that side of the plane")
    removed = int((~mask).sum())
    new = _filter_scan(obj, mask)
    ws.put(name, new, f"clip_plane {name}")
    return {**_summary(name, new), "removed_points": removed}
