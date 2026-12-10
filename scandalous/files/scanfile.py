# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One file for a finished scan: NAME.scandalous holds the scans as cleaned, the scan they were merged into, the model,
the notes and the CAD description. Files older versions wrote as NAME.hxscan open the same way.

    save(path, parts=[scan, ...], scan=merged, mesh=(V, F, colors), placement=T, board=b, notes=rows)
    doc = load(path)                # {"manifest", "parts", "scan", "mesh", "placement", "board", "notes", "cad", "files"}
    update(path, notes=rows)        # the small things change after the build: notes, the CAD description
    doc = from_loose(base)          # the same from the files older versions wrote beside each other (NAME_scan.npz, ...)
"""
import io
import json
import os
import shutil
import time
import warnings
import zipfile

import numpy as np

# The file is a zip, so any zip tool lists and unpacks it:
#   manifest.json               {"format": ..., "version": 1, "written": ..., "units": "mm", ...}
#   parts/01/points.npy, ...    each scan of the series as cleaned: the arrays of its scan dict, one .npy each
#   scan/points.npy, ...        the scan the model was made from (the parts aligned and joined)
#   mesh/vertices.npy           the model as saved: lying flat, z up (scandalous.scanning.scan.level_on_board)
#   mesh/faces.npy, mesh/colors.npy
#   mesh/placement.npy          4 x 4, the scan's frame -> the model's; mesh/board.npy the plane it was laid flat on
#   notes.json                  the notes pinned on the model (scandalous.files.notes rows)
#   cad/description.json, cad/model.step
# `update` adds a newer copy of a small member at the end of the file and the newest copy of a name is the one read; the
# arrays are never rewritten. It works on a copy that then replaces the file, so a file is whole or it is the old one.
EXT = ".scandalous"
OLD_EXT = ".hxscan"                                        # files older versions wrote; they keep opening
EXTS = (EXT, OLD_EXT)
FORMAT, VERSION = "scandalous", 1
OLD_FORMAT = "hxscan"                                      # files older versions wrote; they keep opening


def is_scan_file(path):
    """Whether `path` names a scan file, by its extension: this version's, or the one older versions wrote."""
    return path.endswith(EXTS)


def stem(path):
    """`path` without its scan-file extension (either one); unchanged when it has neither."""
    for ext in EXTS:
        if path.endswith(ext):
            return path[:-len(ext)]
    return path


def _put(z, name, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # a newer copy of a name is how `update` works
        z.writestr(name, data)


def _put_array(z, name, a):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.asarray(a), allow_pickle=False)
    _put(z, name, buf.getvalue())


def _put_dict(z, folder, d):
    for k, v in d.items():
        _put_array(z, f"{folder}/{k}.npy", v)


def _put_small(z, notes=None, cad=None, files=None):
    if notes is not None:
        _put(z, "notes.json", json.dumps(list(notes), indent=1))
    if cad is not None:
        if cad.get("description") is not None:
            _put(z, "cad/description.json", json.dumps(cad["description"], indent=1))
        if cad.get("step") is not None:
            _put(z, "cad/model.step", cad["step"])
    for name, data in (files or {}).items():
        _put(z, "files/" + name, data)


def save(path, parts=(), scan=None, mesh=None, placement=None, board=None, notes=None, cad=None, files=None, info=None):
    """Write a whole scan file. `parts` and `scan` are scan dicts of arrays; `mesh` is (V, F, colors | None) in the
    saved model's frame; `placement` (4 x 4) takes the scan's frame to it and `board` (6) is the plane it lies on;
    `notes` are scandalous.files.notes rows; `cad` is {"description": dict, "step": bytes}; `files` are other small members by
    name; `info` is added to the manifest. Written beside `path` and moved into place."""
    manifest = {"format": FORMAT, "version": VERSION, "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "units": "mm",
                "parts": len(parts), **(info or {})}
    tmp = path + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        _put(z, "manifest.json", json.dumps(manifest, indent=1))
        for i, p in enumerate(parts):
            _put_dict(z, f"parts/{i + 1:02d}", p)
        if scan is not None:
            _put_dict(z, "scan", scan)
        if mesh is not None:
            V, F, colors = mesh
            _put_array(z, "mesh/vertices.npy", np.asarray(V, np.float32))
            _put_array(z, "mesh/faces.npy", np.asarray(F, np.int32))
            if colors is not None:
                _put_array(z, "mesh/colors.npy", np.asarray(colors, np.uint8))
            if placement is not None:
                _put_array(z, "mesh/placement.npy", np.asarray(placement, float))
            if board is not None and np.size(board):
                _put_array(z, "mesh/board.npy", np.asarray(board, float))
        _put_small(z, notes, cad, files)
    os.replace(tmp, path)
    return path


def update(path, notes=None, cad=None, files=None):
    """Put newer notes, CAD description or small files into an existing scan file; everything else stays as it is."""
    tmp = path + ".part"
    shutil.copyfile(path, tmp)
    try:
        with zipfile.ZipFile(tmp, "a", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            _put_small(z, notes, cad, files)
    except BaseException:
        os.unlink(tmp)
        raise
    os.replace(tmp, path)


def _array(z, info):
    return np.lib.format.read_array(io.BytesIO(z.read(info)), allow_pickle=False)


def load(path):
    """Read a scan file. -> {"manifest", "parts": [scan dict], "scan": dict | None, "mesh": (V, F, colors | None) |
    None, "placement": 4 x 4 | None, "board": (6,) | None, "notes": rows | None, "cad": {"description", "step"},
    "files": {name: bytes}}. Raises ValueError when it is not a scan file this version reads."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError(f"{os.path.basename(path)} is not a scan file") from None
    with z:
        last = {i.filename: i for i in z.infolist()}        # the newest copy of each name
        if "manifest.json" not in last:
            raise ValueError(f"{os.path.basename(path)} is not a scan file")
        manifest = json.loads(z.read(last["manifest.json"]))
        if manifest.get("format") not in (FORMAT, OLD_FORMAT) or int(manifest.get("version", 0)) > VERSION:
            raise ValueError(f"{os.path.basename(path)} was written by a newer Scandalous (file version "
                             f"{manifest.get('version')}); this one reads up to {VERSION}")
        groups = {}
        for name, info in last.items():
            if name.endswith(".npy"):
                folder, key = name[:-4].rsplit("/", 1)
                groups.setdefault(folder, {})[key] = _array(z, info)
        mesh = groups.get("mesh", {})
        return {"manifest": manifest,
                "parts": [groups[k] for k in sorted(groups) if k.startswith("parts/")],
                "scan": groups.get("scan"),
                "mesh": (mesh["vertices"], mesh["faces"], mesh.get("colors")) if "vertices" in mesh else None,
                "placement": mesh.get("placement"), "board": mesh.get("board"),
                "notes": json.loads(z.read(last["notes.json"])) if "notes.json" in last else None,
                "cad": {"description": json.loads(z.read(last["cad/description.json"]))
                        if "cad/description.json" in last else None,
                        "step": z.read(last["cad/model.step"]) if "cad/model.step" in last else None},
                "files": {n[6:]: z.read(i) for n, i in last.items() if n.startswith("files/")}}


def placement(world, level):
    """The rigid move that takes `world` onto `level` (the same vertices before and after scandalous.scanning.scan.level_on_board), as
    a 4 x 4 matrix. Identity when there is nothing to fit."""
    T = np.eye(4)
    world, level = np.asarray(world, float), np.asarray(level, float)
    if len(world) >= 3:
        from scandalous.scanning.tracking import kabsch
        i = np.linspace(0, len(world) - 1, min(len(world), 2000)).astype(int)
        T[:3, :3], T[:3, 3] = kabsch(world[i], level[i])
    return T


def placed(scan, board, T):
    """The scan moved by `T` into the frame its model was saved in, with the board it lay on: what the CAD model is
    made from. None when there was no board to lie on."""
    if scan is None or T is None or board is None:
        return None
    board, T = np.asarray(board, float), np.asarray(T, float)
    if len(board) != 6:
        return None
    R, t = T[:3, :3], T[:3, 3]
    out = {"points": (np.asarray(scan["points"], float) @ R.T + t).astype(np.float32),
           "board": np.r_[board[:3] @ R.T + t, board[3:] @ R.T]}
    if "colors" in scan and "colored" in scan:
        out["colors"], out["colored"] = scan["colors"], scan["colored"]
    return out


def found_placement(scan, V, F):
    """For a scan saved before the placement was kept: where the model (`V`, `F`: lying flat, as saved) sits over the
    scan it was made from. -> (4 x 4 placement, board), or (None, None) when the scan kept no plane to lie on. The
    plane gives which way is up; the turn about it and the shift are found by fitting the scan's points to the
    model's surface."""
    from scipy.spatial import cKDTree
    board = next((np.asarray(scan[k], float) for k in ("level", "board") if k in scan and np.size(scan[k]) == 6), None)
    V, F = np.asarray(V, float), np.asarray(F)
    if board is None or len(F) < 1 or len(scan["points"]) < 3:
        return None, None
    from scandalous.scanning.scan import board_frame
    c, n = board_frame(board)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    B = np.stack([e1, np.cross(n, e1), n])                      # world -> the board's frame, z up
    P = np.asarray(scan["points"], float)
    X = (P[np.linspace(0, len(P) - 1, min(len(P), 4000)).astype(int)] - c) @ B.T
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.stack([np.bincount(F.ravel(), np.repeat(fn[:, k], 3), len(V)) for k in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    tree = cKDTree(V, balanced_tree=False, compact_nodes=False)
    xy = X[:, :2] - X[:, :2].mean(0)
    a = np.linalg.eigh(xy.T @ xy)[1][:, 1]                      # the footprint's long direction, either way round
    best = None
    for sign in (1.0, -1.0):
        R = np.eye(3); R[:2, :2] = sign * np.array([[a[0], a[1]], [-a[1], a[0]]])
        Y = X @ R.T
        t = np.r_[-(Y[:, :2].min(0) + Y[:, :2].max(0)) / 2, -Y[:, 2].min()]
        for _ in range(40):                                     # each point to the model's surface at its nearest vertex
            Y = X @ R.T + t
            d, j = tree.query(Y)
            near = d <= max(np.percentile(d, 85), 0.05)
            p, q, m = Y[near], V[j[near]], N[j[near]]
            A = np.c_[np.cross(p, m), m]
            w, v = np.linalg.lstsq(A, ((q - p) * m).sum(1), rcond=None)[0].reshape(2, 3)
            angle = np.linalg.norm(w)
            K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(angle, 1e-12)
            dR = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
            R, t = dR @ R, dR @ t + v
            if angle < 1e-6 and np.linalg.norm(v) < 1e-4:
                break
        err = float(np.median(tree.query(X @ R.T + t)[0]))
        if best is None or err < best[0]:
            best = (err, R, t)
    _, R, t = best
    T = np.eye(4); T[:3, :3] = R @ B; T[:3, 3] = t - T[:3, :3] @ c
    return T, board


def read_ply_mesh(path):
    """A mesh written by scandalous.geometry.mesh.write_ply_mesh -> (V, F, colors | None)."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{os.path.basename(path)}: no PLY header")
            head += line
        text = head.decode("ascii", "replace")
        if "binary_little_endian" not in text:
            raise ValueError(f"{os.path.basename(path)}: not a binary PLY")
        count = {w[1]: int(w[2]) for w in (ln.split() for ln in text.splitlines()) if w[:1] == ["element"]}
        coloured = "property uchar red" in text
        vt = np.dtype([("p", "<f4", 3), ("c", "u1", 3)] if coloured else [("p", "<f4", 3)])
        v = np.frombuffer(f.read(vt.itemsize * count["vertex"]), vt)
        ft = np.dtype([("n", "u1"), ("i", "<i4", 3)])
        fc = np.frombuffer(f.read(ft.itemsize * count.get("face", 0)), ft)
    return v["p"].copy(), fc["i"].copy(), v["c"].copy() if coloured else None


def from_loose(base):
    """The same as `load`, from the files older versions wrote beside each other: BASE_scan.npz, BASE_partNN_scan.npz,
    BASE_mesh.ply, BASE_notes.json, BASE_description.json, BASE_cad.step. `base` may be any of those files. The
    model's placement over the scan was not kept then, so there is none."""
    import glob
    import re
    base = re.sub(r"(_part\d+)?_(scan\.npz|mesh\.ply|notes\.json|description\.json|cad\.step)$|\.stl$", "", base)

    def npz(p):
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def text(p, binary=False):
        if not os.path.exists(p):
            return None
        with open(p, "rb" if binary else "r") as f:
            return f.read()

    whole = base + "_scan.npz"
    parts = [npz(p) for p in sorted(glob.glob(glob.escape(base) + "_part[0-9]*_scan.npz"))]
    scan = npz(whole) if os.path.exists(whole) else None
    if scan is None and not parts:
        raise ValueError(f"No scan found at {os.path.basename(base)}")
    notes, desc = text(base + "_notes.json"), text(base + "_description.json")
    return {"manifest": {"format": OLD_FORMAT, "version": VERSION, "parts": len(parts), "from": "loose files"},
            "parts": parts or [scan], "scan": scan,
            "mesh": read_ply_mesh(base + "_mesh.ply") if os.path.exists(base + "_mesh.ply") else None,
            "placement": None, "board": None,
            "notes": json.loads(notes) if notes else None,
            "cad": {"description": json.loads(desc) if desc else None, "step": text(base + "_cad.step", True)},
            "files": {}}


def write(path, doc):
    """Write a document as `load` or `from_loose` returned it."""
    return save(path, parts=doc["parts"], scan=doc["scan"], mesh=doc["mesh"], placement=doc["placement"],
                board=doc["board"], notes=doc["notes"], cad=doc["cad"], files=doc["files"],
                info={k: v for k, v in doc["manifest"].items() if k not in ("format", "version", "written", "parts")})
