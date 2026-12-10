# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scan pipeline as swappable stages with plain data between them.

Each stage (fusion, merge, clean, mesh) is an extension point (scandalous/interfaces/stage.py) with its implementations
in plugins/stages/<stage>/. The app's workers call a stage through the functions below and never import a stage
module. A stage is replaced by a plugin file chosen in the settings, or in code by `set_stage`; its neighbours keep
working unchanged, because only the data below crosses the boundary.

The data between stages, in mm:

- **mono frame**: `(slot A, slot B)` from `scandalous.scanning.frames.split_frame`, the two camera images of one frame.
- **recon**: a callable `recon(mono, **kw) -> (points, info)`: points (N, 3) float32 in the left camera
  frame, info a dict of counts and timings. One per scan mode; the laser one (`laser`) takes `known`
  (marker centres in the left camera frame, from the tracked pose) and sets `takes_known_markers = True`.
- **scan**: a cleaned scan in one world frame, as `HandheldSession.cleaned()` returns it:
  `points` (N, 3) float32, `origins` (N, 3) float32 (the scanner position that saw each point),
  `frames` (N,) int32 (the frame id of each point), `board` (6,) float32 (centroid + normal of the marker
  board, or empty) and `markers` (K, 3) float32. Colours join it as `colors` (N, 3) and `colored` (N,) bool.
- **cloud**: a fused point cloud, as `scandalous.geometry.fuse.fuse_scan` returns it: `points` (M, 3), `normals` (M, 3),
  `counts` (M,) raw measurements behind each point, and `cell` (N,) int32 when asked for it: for each raw
  point the row of its fused point, or -1 when its cell was dropped.
- **field**: the fused voxel field of `scandalous.geometry.fusion.fuse`: `key` (M,) linear voxel index, `sdf` (M,),
  `normal` (M, 3), `weight` (M,), `count` (M,), `lo` (3,), `shape`, `voxel`.
- **mesh**: `(V, F)`: vertices (V, 3) float32, faces (F, 3) int32, outward-wound.
"""
from scandalous import ext
from scandalous.interfaces import stage as _stage_points

STAGES = tuple(_stage_points.POINTS)            # fusion, merge, clean, mesh: each an extension point

_stages = {}                                    # replacements made in code by set_stage
_chosen = {}                                    # the implementation in use for each stage: (ext.generation(), built)


def get_stage(name, attr=None):
    """The callable for the stage `name` (or its member `attr` when the stage is a bundle of callables): from the
    implementation chosen for the stage's extension point, unless `set_stage` put a replacement in."""
    if name not in STAGES:
        raise KeyError(f"unknown stage {name!r}")
    if name in _stages:
        value = _stages[name]
        if attr is None:
            return value
        if not isinstance(value, dict):
            raise KeyError(f"stage {name!r} has no member {attr!r}")
        return value[attr]
    made, impl = _chosen.get(name, (None, None))
    if made != ext.generation():                # built once per choice: stages are called per frame and per pick
        impl = ext.get(name)
        _chosen[name] = (ext.generation(), impl)
    if attr is None:
        if name != "clean":
            raise KeyError(f"stage {name!r} is a bundle: name the member")
        return impl.clean
    if attr.startswith("_") or not callable(getattr(impl, attr, None)):
        raise KeyError(f"stage {name!r} has no member {attr!r}")
    return getattr(impl, attr)


def set_stage(name, value):
    """Replace the stage `name` in code: a callable for `clean`, a dict of callables for a bundle (fusion, merge,
    mesh). Its neighbours see only the data between the stages. None goes back to the chosen implementation. A
    replacement meant to stay is a plugin file in plugins/stages/<stage>/ instead."""
    if name not in STAGES:
        raise KeyError(f"unknown stage {name!r}")
    if value is None:
        _stages.pop(name, None)
    else:
        _stages[name] = value


def reset_stages():
    """Every stage back to the implementation chosen for its point, read again from the settings on next use."""
    _stages.clear()
    _chosen.clear()


def reconstruct(mode, **kw):
    """A fresh reconstructor for the scan mode (a mode id of the `scan_mode` point, or a ScanMode itself): mono
    frame -> (points, info), or None for a preview (a mode with no reconstructor). The mode is looked up in the
    scan_mode registry (scandalous.interfaces.mode); a made-up mode registered on the point is used with no other code changed."""
    from scandalous.interfaces import mode as scan_mode
    if not isinstance(mode, scan_mode.ScanMode):
        mode = scan_mode.get_mode(mode)
    return mode.reconstructor if mode.reconstructor is not None else None


def session(recon=None, board_mode=True):
    """A scan session (marker tracking + world-frame points) with the given reconstructor (from `reconstruct`;
    with None the session can keep colour frames but cannot read a mono frame). The session is the frame-to-scan step of the pipeline; it is not a stage itself, because its output
    (the scan) is what the stages take."""
    from scandalous.scanning.scan import HandheldSession
    return HandheldSession(recon=recon, board_mode=board_mode)


def clean(scan, **kw):
    """Cleaning: a scan -> (scan, report) of what was removed and why."""
    return get_stage("clean")(scan, **kw)


def fuse_scan(scan, **kw):
    """Fusion: the points of one scan -> its cloud (one point per cell, with normals)."""
    return get_stage("fusion", "fuse_scan")(scan, **kw)


def fuse(points, **kw):
    """Fusion of raw points (no scan to take them from) -> a cloud."""
    return get_stage("fusion", "fuse")(points, **kw)


def backed_scan(scan, cloud):
    """The scan with the measurements the cloud left out, so the mesher never sees them either."""
    return get_stage("fusion", "backed_scan")(scan, cloud)


def write_cloud(path, cloud, board=None):
    """A fused cloud as a PLY, lying flat on its board when it has one."""
    return get_stage("fusion", "write_cloud")(path, cloud, board)


def merge_scans(scans, **kw):
    """Alignment and merge: several scans -> dict(scan, fits, picks), the first scan kept where it is."""
    return get_stage("merge", "merge_scans")(scans, **kw)


def align_from_pairs(fixed, moving, weights=None):
    """Rigid alignment from picked point-pairs: (R, t) such that moving @ R.T + t ~= fixed."""
    return get_stage("merge", "align_from_pairs")(fixed, moving, weights)


def refine_pairs_icp(moving, fixed, R, t):
    """ICP refinement of a pair-based (R, t) on the full clouds."""
    return get_stage("merge", "refine_pairs_icp")(moving, fixed, R, t)


def next_picks(fits, picks):
    """The next combination of plausible fits after `picks`, or None when there is no alternative."""
    return get_stage("merge", "next_picks")(fits, picks)


def describe(result):
    """One line per added scan: how well it fit."""
    return get_stage("merge", "describe")(result)


def mesh_scan(scan, **kw):
    """Meshing: a scan -> (V, F) in mm, outward-wound."""
    return get_stage("mesh", "mesh_scan")(scan, **kw)


def level_on_board(V, board):
    """World -> print orientation (board normal +z, centred, lowest point at z = 0); a rigid move."""
    return get_stage("mesh", "level_on_board")(V, board)


def auto_resolution(scan):
    """(name, (voxel, normal radius)) for a scan, by the size of what stands above the board."""
    return get_stage("mesh", "auto_resolution")(scan)


def write_stl(path, V, F):
    """A mesh to an STL file."""
    return get_stage("mesh", "write_stl")(path, V, F)


def write_ply_mesh(path, V, F, colors=None):
    """A mesh to a PLY file, with vertex colours when given."""
    return get_stage("mesh", "write_ply_mesh")(path, V, F, colors)
