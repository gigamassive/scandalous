# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for scandalous.geometry.mesh.fill_marker_holes on synthetic planes with marker-shaped holes."""
import numpy as np
import pytest

from scandalous.geometry import mesh as M


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _plane_with_hole(hole_centre, hole_radius, grid_half=20.0, step=0.5):
    """Flat plane in z=0 with a circular hole punched out.

    Returns (V, Fc) with outward normals (facing +z).
    """
    xs = np.arange(-grid_half, grid_half + step, step)
    ys = np.arange(-grid_half, grid_half + step, step)
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    cx, cy = hole_centre
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    keep = dist > hole_radius
    pts = np.c_[xx[keep], yy[keep], np.zeros(keep.sum())]
    # Triangulate with scipy Delaunay on the XY projection
    from scipy.spatial import Delaunay
    tri = Delaunay(pts[:, :2])
    Fc = tri.simplices.copy()
    # Drop triangles that span the hole (any vertex inside the hole region should have been removed,
    # but Delaunay can still create thin triangles bridging the gap; drop those whose centroid is inside).
    cx3 = pts[Fc].mean(1)
    inside = np.sqrt((cx3[:, 0] - cx) ** 2 + (cx3[:, 1] - cy) ** 2) < hole_radius
    Fc = Fc[~inside]
    # Remove unreferenced vertices
    used = np.unique(Fc)
    remap = np.full(len(pts), -1, np.int64)
    remap[used] = np.arange(len(used))
    Fc = remap[Fc]
    Fc = Fc[(Fc >= 0).all(1)]
    V = pts[used]
    return V, Fc


def _boundary_edges(F):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return (c == 1).sum()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_fills_small_marker_hole_when_marker_present():
    """A hole whose boundary lies within the small-marker radius + margin of a marker is filled."""
    hole_r = 1.5           # small marker radius
    marker = np.array([[0.0, 0.0, 0.0]])
    V, Fc = _plane_with_hole((0.0, 0.0), hole_r, grid_half=10.0, step=0.4)
    be_before = _boundary_edges(Fc)
    assert be_before > 0, "plane should have an open hole before filling"

    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=marker, radii=[hole_r])
    be_after = _boundary_edges(Fc2)
    assert be_after < be_before, "hole should be (at least partially) filled"
    assert len(Fc2) > len(Fc), "new triangles should have been added"


def test_fills_large_marker_hole():
    """A hole matching the large-marker (~6 mm) radius is filled with radii=[3.0]."""
    hole_r = 3.0
    marker = np.array([[5.0, 3.0, 0.0]])
    V, Fc = _plane_with_hole((5.0, 3.0), hole_r, grid_half=15.0, step=0.6)
    assert _boundary_edges(Fc) > 0

    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=marker, radii=[hole_r])
    assert len(Fc2) > len(Fc)


def test_does_not_fill_hole_far_from_any_marker():
    """A hole that is not near any marker must remain open."""
    hole_r = 1.5
    # hole at origin, marker far away
    marker = np.array([[50.0, 50.0, 0.0]])
    V, Fc = _plane_with_hole((0.0, 0.0), hole_r, grid_half=10.0, step=0.4)
    be_before = _boundary_edges(Fc)

    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=marker, radii=[hole_r])
    be_after = _boundary_edges(Fc2)
    assert be_after == be_before, "hole far from markers must remain open"
    assert len(Fc2) == len(Fc)


def test_fills_multiple_marker_holes():
    """Two holes, each near one of two markers, should both be filled."""
    from scipy.spatial import Delaunay
    hole_r = 1.5
    # Build a plane with two holes
    step = 0.4
    xs = np.arange(-15.0, 15.0 + step, step)
    ys = np.arange(-15.0, 15.0 + step, step)
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    h1 = np.sqrt((xx - (-5.0)) ** 2 + yy ** 2) > hole_r
    h2 = np.sqrt((xx - 5.0) ** 2 + yy ** 2) > hole_r
    keep = h1 & h2
    pts = np.c_[xx[keep], yy[keep], np.zeros(keep.sum())]
    tri = Delaunay(pts[:, :2])
    Fc = tri.simplices.copy()
    cx3 = pts[Fc].mean(1)
    inside1 = np.sqrt((cx3[:, 0] + 5.0) ** 2 + cx3[:, 1] ** 2) < hole_r
    inside2 = np.sqrt((cx3[:, 0] - 5.0) ** 2 + cx3[:, 1] ** 2) < hole_r
    Fc = Fc[~(inside1 | inside2)]
    used = np.unique(Fc)
    remap = np.full(len(pts), -1, np.int64)
    remap[used] = np.arange(len(used))
    Fc = remap[Fc]; Fc = Fc[(Fc >= 0).all(1)]
    V = pts[used]

    markers = np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    radii = [hole_r, hole_r]
    be_before = _boundary_edges(Fc)
    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=markers, radii=radii)
    be_after = _boundary_edges(Fc2)
    assert be_after < be_before
    assert len(Fc2) > len(Fc)


def test_no_markers_returns_unchanged():
    """Passing an empty marker array leaves the mesh unchanged."""
    V, Fc = _plane_with_hole((0.0, 0.0), 1.5, grid_half=8.0, step=0.5)
    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=np.zeros((0, 3)))
    assert len(Fc2) == len(Fc)
    assert np.array_equal(V2, V)


def test_patch_centroid_lies_on_plane():
    """The added vertex (patch centre) should lie close to z=0 (the plane of the hole boundary)."""
    hole_r = 1.5
    marker = np.array([[0.0, 0.0, 0.0]])
    V, Fc = _plane_with_hole((0.0, 0.0), hole_r, grid_half=10.0, step=0.4)
    n_before = len(V)
    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=marker, radii=[hole_r])
    new_verts = V2[n_before:]
    assert len(new_verts) > 0
    # All patch centres should be very close to z=0
    assert np.all(np.abs(new_verts[:, 2]) < 0.1)


def test_default_radii_uses_small_marker():
    """When radii=None, the default 1.5 mm radius should fill a 1.5 mm hole."""
    hole_r = 1.4   # slightly smaller than default 1.5 mm
    marker = np.array([[0.0, 0.0, 0.0]])
    V, Fc = _plane_with_hole((0.0, 0.0), hole_r, grid_half=10.0, step=0.4)
    be_before = _boundary_edges(Fc)
    V2, Fc2 = M.fill_marker_holes(V, Fc, markers=marker, radii=None)
    assert _boundary_edges(Fc2) < be_before


def test_radii_mismatch_raises():
    V, Fc = _plane_with_hole((0.0, 0.0), 1.5, grid_half=5.0, step=0.5)
    markers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="radii"):
        M.fill_marker_holes(V, Fc, markers=markers, radii=[1.5])  # only 1 radius for 2 markers
