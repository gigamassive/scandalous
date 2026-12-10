# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pipeline's stages as extension points: fusion, merge, clean and mesh.

Implementations are in plugins/stages/<stage>/, one file each. Plain data crosses between stages (scan, cloud,
mesh, in mm; scandalous/pipeline.py describes each), so replacing one stage changes nothing in its neighbours. The app's
workers call the stages through scandalous.pipeline and never import a stage module.
"""
from scandalous import ext

__all__ = ["Fusion", "Merge", "Clean", "Mesh", "POINTS"]


class _Stage(ext.ExtensionPoint):
    name = version = None           # what the user sees, and the version shown beside it


class Fusion(_Stage):
    """One scan to its cloud: one point per cell, with normals."""

    def fuse_scan(self, scan, **kw):
        """A scan -> its cloud."""
        raise NotImplementedError

    def fuse(self, points, **kw):
        """Raw points (no scan to take them from) -> a cloud."""
        raise NotImplementedError

    def backed_scan(self, scan, cloud):
        """The scan without the measurements the cloud left out, so the mesher never sees them either."""
        raise NotImplementedError

    def write_cloud(self, path, cloud, board=None):
        """A cloud as a PLY file, lying flat on its board when it has one."""
        raise NotImplementedError


class Merge(_Stage):
    """Several scans to one, the first kept where it is."""

    def merge_scans(self, scans, **kw):
        """Scans -> dict(scan, fits, picks)."""
        raise NotImplementedError

    def align_from_pairs(self, fixed, moving, weights=None):
        """Picked point pairs -> (R, t) such that moving @ R.T + t ~= fixed."""
        raise NotImplementedError

    def refine_pairs_icp(self, moving, fixed, R, t):
        """A pair-based (R, t) refined on the full clouds -> (R, t)."""
        raise NotImplementedError

    def next_picks(self, fits, picks):
        """The next combination of plausible fits after `picks`, or None when there is no alternative."""
        raise NotImplementedError

    def describe(self, result):
        """One line per added scan: how well it fit."""
        raise NotImplementedError


class Clean(_Stage):
    """Strays out of a scan."""

    def clean(self, scan, **kw):
        """A scan -> (scan, report of what was removed and why)."""
        raise NotImplementedError


class Mesh(_Stage):
    """A scan to a mesh, and the mesh to a file."""

    def mesh_scan(self, scan, **kw):
        """A scan -> (V, F) in mm, outward-wound."""
        raise NotImplementedError

    def level_on_board(self, V, board):
        """World -> print orientation (board normal +z, centred, lowest point at z = 0); a rigid move."""
        raise NotImplementedError

    def auto_resolution(self, scan):
        """(name, (voxel, normal radius)) for a scan, by the size of what stands above the board."""
        raise NotImplementedError

    def write_stl(self, path, V, F):
        raise NotImplementedError

    def write_ply_mesh(self, path, V, F, colors=None):
        raise NotImplementedError


POINTS = {"fusion": Fusion, "merge": Merge, "clean": Clean, "mesh": Mesh}
TITLES = {"fusion": "Fusing a scan", "merge": "Merging scans", "clean": "Cleaning a scan", "mesh": "Meshing"}
for _point, _interface in POINTS.items():
    ext.declare(_point, _interface, "standard", folder=f"stages/{_point}", title=TITLES[_point], group="From a scan to a mesh")
