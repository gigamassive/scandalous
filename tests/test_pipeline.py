# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline pieces of the scan pipeline: factory planes, cleanup, board fit, board cut."""
import numpy as np
import pytest

from scandalous_plugins.drivers.einscan_hx import paths
from scandalous_plugins.drivers.einscan_hx.planes import FILE_FOR_FAN, PlaneSet, load_factory_fans, load_planes, load_vendor_fans
from scandalous.scanning.recon import multi_frame_support, remove_outliers
from scandalous.scanning.scan import mesh_scan
from scandalous.scanning.tracking import board_plane


def vendor_plane_file(path, planes, version=1):
    """A plane file in the vendor's layout, written by us: per plane a 10-number fit block (unused), then a b c d
    with a normalised to 1."""
    import struct
    b = struct.pack("<2i", version, len(planes))
    for p in np.asarray(planes, float):
        b += struct.pack("<10d", *[0.0] * 10) + struct.pack("<4d", *(p / p[0]))
    with open(path, "wb") as f:
        f.write(b + struct.pack("<i", 8) + bytes(36 * 4))


def test_a_vendor_plane_file_decodes_to_unit_normals(tmp_path):
    want = load_factory_fans(paths.EXAMPLE_CALIB)
    for key, name in FILE_FOR_FAN.items():
        vendor_plane_file(tmp_path / name, want[key].P, version=1 if key == "-1" else 2)
    for key, name in FILE_FOR_FAN.items():
        _, P = load_planes(tmp_path / name)
        assert P.shape == (7, 4) and np.allclose(np.linalg.norm(P[:, :3], axis=1), 1.0)
        assert np.allclose(P, want[key].P, atol=1e-12)
    assert np.allclose(load_vendor_fans(str(tmp_path))["1"].P, want["1"].P, atol=1e-12)


def test_both_fans_load():
    fans = load_factory_fans(paths.EXAMPLE_CALIB)
    assert set(fans) == {"-1", "1"} and all(f.jmax == 6 for f in fans.values())
    for f in fans.values():
        assert np.allclose(np.linalg.norm(f.P[:, :3], axis=1), 1.0)


def test_truncated_plane_file_is_rejected(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_bytes((1).to_bytes(4, "little") + (7).to_bytes(4, "little") + bytes(100))
    with pytest.raises(ValueError):
        load_planes(p)


def test_index_residual_finds_the_nearest_plane():
    s = PlaneSet([[1, 0, 0, 0], [1, 0, 0, -10]])                   # x = 0 and x = 10
    j, d = s.index_residual(np.array([[1.0, 5, 5], [8.0, 5, 5]]))
    assert list(j) == [0, 1] and d == pytest.approx([1.0, 2.0])


def test_multi_frame_support_keeps_repeated_surface_only():
    surface = np.zeros((6, 3)); frames = np.arange(6) * 30         # the same spot hit by 6 well-separated frames
    stray = np.array([[50.0, 0, 0]])                               # a mispaired point seen once
    keep = multi_frame_support(np.vstack([surface, stray]), np.r_[frames, 500])
    assert keep[:6].all() and not keep[6]


def test_multi_frame_support_ignores_consecutive_frames():
    # a slow scanner repeats one mispair over neighbouring frames: that is not independent support
    assert not multi_frame_support(np.zeros((6, 3)), np.arange(6)).any()


def test_remove_outliers():
    rng = np.random.default_rng(0)
    P = np.vstack([rng.normal(0, 0.3, (50, 3)), [[40.0, 0, 0]]])
    keep = remove_outliers(P, return_mask=True)
    assert keep[:50].all() and not keep[50]


def test_board_plane_ignores_markers_off_the_board():
    rng = np.random.default_rng(0)
    board = np.c_[rng.uniform(-100, 100, (30, 2)), np.zeros(30)]
    off = rng.uniform(20, 80, (5, 3))
    c, n = board_plane(np.vstack([board, off]))
    assert abs(n[2]) == pytest.approx(1.0, abs=1e-6) and c[2] == pytest.approx(0.0, abs=1e-6)


def test_board_plane_needs_enough_markers():
    assert board_plane(np.zeros((3, 3))) is None


def test_mesh_scan_cuts_the_board_away():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(40_000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d[:, 2] = np.abs(d[:, 2])
    top = d * 20.0
    floor = np.c_[rng.uniform(-40, 40, (40_000, 2)), np.zeros(40_000)]
    P = np.vstack([top, floor])
    O = np.vstack([d * 400.0, floor + [0, 0, 400.0]])
    V, _ = mesh_scan({"points": P, "origins": O, "board": np.r_[0, 0, 0, 0, 0, 1.0]}, log=lambda *a: None)
    assert V[:, 2].min() > -1e-6 and np.abs(V[:, :2]).max() < 21   # the 80 mm floor is gone; the base sits on the board
    assert np.abs(V[V[:, 2] < 1.0][:, :2]).max() > 18                # closed by a flat base, not a bulge
