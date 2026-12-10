# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests: marker positions are saved with the scan and survive a merge."""
import numpy as np

from scandalous.scanning.scan import HandheldSession, mesh_scan
from scandalous.geometry.merge import merge_scans


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_session_with_markers(marker_pts):
    """Return a HandheldSession whose map already has the given marker positions injected."""
    s = HandheldSession(board_mode=False)
    if len(marker_pts):
        s.map.pts = np.asarray(marker_pts, np.float32).copy()
        s.map.cnt = np.ones(len(marker_pts))
    return s


def _minimal_scan(P, O, markers=None):
    d = {"points": np.asarray(P, np.float32), "origins": np.asarray(O, np.float32),
         "frames": np.arange(len(P), dtype=np.int32), "board": np.zeros(0)}
    if markers is not None:
        d["markers"] = np.asarray(markers, np.float32).reshape(-1, 3)
    return d


def _sphere_cloud(rng, n=1000):
    theta = rng.uniform(0, np.pi, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    P = np.c_[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)] * 20.0
    O = P + P / np.linalg.norm(P, axis=1, keepdims=True) * 300.0
    return P.astype(np.float32), O.astype(np.float32)


# ---------------------------------------------------------------------------
# cleaned() must include "markers"
# ---------------------------------------------------------------------------

def test_cleaned_returns_markers_shape_n3_when_session_has_markers():
    """A session with known marker positions must return them as (N, 3) float32."""
    pts = [[10.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0], [5.0, 5.0, 5.0]]
    s = _make_session_with_markers(pts)
    result = s.cleaned(log=lambda *_: None)
    assert "markers" in result
    m = result["markers"]
    assert m.shape == (4, 3)
    assert m.dtype == np.float32
    assert np.allclose(m, pts, atol=1e-5)


def test_cleaned_returns_empty_markers_when_no_markers():
    """A session with no markers must return a (0, 3) array, not raise."""
    s = HandheldSession(board_mode=False)
    result = s.cleaned(log=lambda *_: None)
    assert "markers" in result
    m = result["markers"]
    assert m.shape == (0, 3)
    assert m.dtype == np.float32


def test_cleaned_markers_present_in_early_return_no_chunks():
    """Even when there are no laser chunks the dict must have the markers key."""
    pts = [[1.0, 2.0, 3.0]]
    s = _make_session_with_markers(pts)
    # no chunks added, so cleaned() hits the early-return path
    result = s.cleaned(log=lambda *_: None)
    assert "markers" in result
    assert result["markers"].shape == (1, 3)


# ---------------------------------------------------------------------------
# mesh_scan must not fail when "markers" is present or absent
# ---------------------------------------------------------------------------

def test_mesh_scan_accepts_scan_with_markers():
    """mesh_scan must handle a scan dict that contains 'markers'."""
    rng = np.random.default_rng(1)
    P, O = _sphere_cloud(rng)
    scan = _minimal_scan(P, O, markers=[[0.0, 0.0, 50.0], [25.0, 0.0, 0.0]])
    V, F = mesh_scan(scan, log=lambda *_: None)
    assert len(V) > 0 and len(F) > 0


def test_mesh_scan_accepts_scan_without_markers():
    """Older scans without 'markers' must still mesh fine."""
    rng = np.random.default_rng(2)
    P, O = _sphere_cloud(rng)
    scan = _minimal_scan(P, O)   # no markers key
    V, F = mesh_scan(scan, log=lambda *_: None)
    assert len(V) > 0 and len(F) > 0


# ---------------------------------------------------------------------------
# merge_scans: markers absent in old scans, markers transformed by the part R/t
# ---------------------------------------------------------------------------

def test_merge_scans_tolerates_scans_without_markers():
    """merge_scans must not fail when neither scan has a 'markers' key (old files)."""
    rng = np.random.default_rng(3)
    P, O = _sphere_cloud(rng, n=500)
    s1 = _minimal_scan(P, O)
    s2 = _minimal_scan(P + 0.1, O + 0.1)
    # pairs-based merge to skip the expensive rotation search
    pair_spec = {"fixed": P[:3], "moving": (P + 0.1)[:3]}
    result = merge_scans([s1, s2], pairs=[pair_spec])
    merged = result["scan"]
    assert "markers" in merged
    assert merged["markers"].shape[1] == 3


def test_merge_scans_markers_transformed_by_part_transform():
    """The markers of scan 2 must be moved by the same rigid transform as its points.

    Use a pure translation so the expected value is easy to compute analytically:
      scan 2 world frame = scan 1 world frame + t_true
      align_from_pairs gives R=I, t=-t_true
      merged marker = marker_in_scan2 + t = marker_in_scan2 - t_true
    """
    rng = np.random.default_rng(4)
    P, O = _sphere_cloud(rng, n=500)

    t_true = np.array([50.0, 0.0, 0.0], np.float32)   # scan 2 world frame is offset from scan 1

    P2 = (P + t_true).astype(np.float32)
    O2 = (O + t_true).astype(np.float32)

    # a marker in scan-2 world frame
    marker_in_scan2 = np.array([[60.0, 5.0, 0.0]], np.float32)
    # after merging into scan-1 frame: subtract t_true
    expected_in_scan1 = marker_in_scan2 - t_true

    s1 = _minimal_scan(P, O, markers=np.zeros((0, 3)))
    s2 = _minimal_scan(P2, O2, markers=marker_in_scan2)

    # use pairs-based merge to control the transform
    pair_spec = {"fixed": P[:4].astype(float), "moving": P2[:4].astype(float)}
    result = merge_scans([s1, s2], pairs=[pair_spec])
    merged_markers = result["scan"]["markers"]

    # only scan 2 had markers, so there should be exactly 1 marker
    assert merged_markers.shape == (1, 3)
    assert np.allclose(merged_markers, expected_in_scan1, atol=1.0), (
        f"expected ~{expected_in_scan1}, got {merged_markers}")
