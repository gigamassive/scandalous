# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Named scans and meshes an agent works on, with undo.

A scan is the dict Scandalous saves as NAME_scan.npz: points (N,3), origins (N,3, the scanner position per point),
frames (N,), board (the marker-board plane c,n as 6 values, or empty), and for merged scans `level`. A mesh is
{"V": (n,3), "F": (m,3)}. Geometry is in mm.
Objects are never changed in place: every edit stores a new object, so the history only keeps references.
Files are read from and written to `root` only.
"""
import os

import numpy as np

SCAN_KEYS = ("points", "origins", "frames", "board")


class WorkspaceError(ValueError):
    pass


def kind_of(obj):
    return "mesh" if "F" in obj else "scan"


class Workspace:
    def __init__(self, root):
        self.root = os.path.realpath(os.path.expanduser(root))
        self.objects = {}
        self.history = []           # (description, name, previous object or None)
        self.merge_cache = {}       # tuple of scan names -> scandalous.geometry.merge cache, so trying another fit is quick

    # --- paths
    def path(self, rel):
        """A path inside root, or WorkspaceError. Absolute paths are accepted only if they resolve inside root."""
        p = os.path.realpath(os.path.join(self.root, os.path.expanduser(str(rel))))
        if os.path.commonpath([p, self.root]) != self.root:
            raise WorkspaceError(f"{rel} is outside the workspace folder {self.root}")
        return p

    # --- objects
    def get(self, name):
        if name not in self.objects:
            known = ", ".join(sorted(self.objects)) or "none"
            raise WorkspaceError(f"no object named {name!r} (objects: {known})")
        return self.objects[name]

    def put(self, name, obj, what):
        if not name or not isinstance(name, str):
            raise WorkspaceError("an object needs a name")
        self.history.append((what, name, self.objects.get(name)))
        self.objects[name] = obj

    def remove(self, name, what):
        self.history.append((what, name, self.get(name)))
        del self.objects[name]

    def undo(self):
        if not self.history:
            raise WorkspaceError("nothing to undo")
        what, name, previous = self.history.pop()
        if previous is None:
            self.objects.pop(name, None)
        else:
            self.objects[name] = previous
        return what, name

    def unique_name(self, base):
        name, k = base, 2
        while name in self.objects:
            name, k = f"{base}_{k}", k + 1
        return name

    # --- files
    def load(self, rel, name=None):
        p = self.path(rel)
        if not os.path.isfile(p):
            raise WorkspaceError(f"{rel} not found in {self.root}")
        base = os.path.basename(p)
        if base.lower().endswith(".npz"):
            with np.load(p) as z:
                missing = [k for k in SCAN_KEYS if k not in z.files]
                if missing:
                    raise WorkspaceError(f"{base} is not a saved scan (missing {', '.join(missing)})")
                obj = {k: np.array(z[k]) for k in z.files}
            stem = base[:-len("_scan.npz")] if base.endswith("_scan.npz") else base[:-4]
        elif base.lower().endswith(".stl"):
            from scandalous.geometry.mesh import read_stl
            V, F = read_stl(p)
            obj = {"V": V, "F": F}
            stem = base[:-4]
        else:
            raise WorkspaceError(f"{base}: only *_scan.npz scans and .stl meshes can be loaded")
        name = name or self.unique_name(stem)
        self.put(name, obj, f"load {base}")
        return name

    def save_stl(self, name, rel, overwrite=False):
        from scandalous.geometry.mesh import write_stl
        obj = self.get(name)
        if kind_of(obj) != "mesh":
            raise WorkspaceError(f"{name} is a scan; mesh it first (mesh_scan)")
        if not str(rel).lower().endswith(".stl"):
            rel = f"{rel}.stl"
        p = self.path(rel)
        if os.path.exists(p) and not overwrite:
            raise WorkspaceError(f"{rel} already exists; pass overwrite=true to replace it")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_stl(p, np.asarray(obj["V"], float), np.asarray(obj["F"]))
        return p
