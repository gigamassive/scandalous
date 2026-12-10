# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fused cloud: one point per cell on the local surface (scandalous/geometry/fuse.py)."""
import numpy as np

from scandalous.geometry.carve import seen_through
from scandalous.geometry.fuse import backed_scan, floating, fuse, fuse_scan, write_cloud


def _wall(n=60_000, noise=0.05, seed=0, size=30.0, frames=40):
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(0, size, (n, 2)), rng.normal(0, noise, n)]
    return P, rng.integers(0, frames, n), np.tile([size / 2, size / 2, 400.0], (n, 1))


def test_a_noisy_wall_becomes_one_clean_point_per_cell():
    P, fr, O = _wall()
    P[:3000, 2] += np.random.default_rng(1).normal(0, 0.4, 3000)           # 5% far-off measurements
    out = fuse(P, fr, O, cell=0.5)
    Q = out["points"]
    assert 3000 < len(Q) <= 3600 + 200                                     # ~ (30 / 0.5)^2 cells
    assert np.sqrt(np.mean(Q[:, 2] ** 2)) < 0.02 and np.abs(Q[:, 2]).max() < 0.12      # raw: 0.1 mm RMS
    assert np.mean(np.abs(Q[:, 2]) > 0.05) < 0.02
    assert (out["normals"][:, 2] > 0.99).all()                             # facing the scanner
    assert out["counts"].sum() <= len(P) and out["origins"].shape == Q.shape


def test_an_edge_between_two_faces_is_not_smoothed_away_far():
    rng = np.random.default_rng(0)
    a = np.c_[rng.uniform(0, 20, (40_000, 2)), np.zeros(40_000)]            # floor z = 0, x 0..20
    b = np.c_[np.zeros(40_000), rng.uniform(0, 20, 40_000), rng.uniform(0, 20, 40_000)]   # wall x = 0
    P = np.vstack([a, b]) + rng.normal(0, 0.03, (80_000, 3))
    Q = fuse(P, rng.integers(0, 40, len(P)), cell=0.5)["points"]
    dist = np.minimum(np.abs(Q[:, 2]) + np.clip(-Q[:, 0], 0, None), np.abs(Q[:, 0]) + np.clip(-Q[:, 2], 0, None))
    assert np.percentile(dist, 99) < 0.3 and dist.max() < 0.4               # the corner is rounded by less than a cell
    assert np.percentile(dist[(Q[:, 0] > 1.5) | (Q[:, 2] > 1.5)], 99) < 0.02   # and only the corner
    near_edge = (Q[:, 0] < 0.5) & (Q[:, 2] < 0.5)
    assert near_edge.sum() > 30                                            # and still there


def test_a_layer_seen_in_one_frame_only_is_dropped():
    P, fr, O = _wall()
    rng = np.random.default_rng(2)
    stray = np.c_[rng.uniform(5, 25, (4000, 2)), rng.normal(3.0, 0.02, 4000)]   # a mispaired line 3 mm off, one frame
    out = fuse(np.vstack([P, stray]), np.r_[fr, np.full(4000, 99)], cell=0.5)
    assert (out["points"][:, 2] > 1.0).sum() == 0


def test_lone_cells_and_thin_hanging_cells_go():
    P, fr, O = _wall()
    rng = np.random.default_rng(3)
    speck = np.array([[10.2, 10.2, 8.2]]) + rng.normal(0, 0.05, (30, 3))    # enough points, nothing around it
    hang = np.array([[12.25, 12.25, 0.9]]) + rng.normal(0, 0.02, (3, 3))      # weakly backed, just off the surface
    out = fuse(np.vstack([P, speck, hang]), np.r_[fr, np.arange(33)], cell=0.5)
    assert (out["points"][:, 2] > 0.5).sum() == 0


def test_each_measurement_knows_its_fused_point():
    P, fr, O = _wall(n=20_000, size=10.0)
    out = fuse(P, fr, O, cell=0.5, return_index=True)
    c = out["cell"]
    assert len(c) == len(P) and c.max() == len(out["points"]) - 1
    used = c >= 0
    assert np.array_equal(np.bincount(c[used], minlength=len(out["points"])), out["counts"])
    assert np.abs(P[used] - out["points"][c[used]]).max() < 0.5 * np.sqrt(3) + 0.5


def test_nothing_in_nothing_out():
    out = fuse(np.zeros((0, 3)), origins=np.zeros((0, 3)), return_index=True)
    assert len(out["points"]) == len(out["normals"]) == len(out["origins"]) == len(out["cell"]) == 0
    assert len(fuse(np.random.default_rng(0).uniform(0, 50, (5, 3)))["points"]) == 0


def test_a_scan_is_written_as_a_levelled_cloud_with_normals(tmp_path):
    P, fr, O = _wall()
    tilt = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])              # the board is not level in the world
    shift = np.array([5.0, 6.0, 7.0])
    scan = {"points": P @ tilt.T + shift, "frames": fr, "origins": O @ tilt.T + shift,
            "board": np.r_[shift, tilt @ [0, 0, 1.0]]}
    cloud = fuse_scan(scan, cell=0.5)
    path = tmp_path / "c.ply"
    write_cloud(str(path), cloud, scan["board"])
    raw = path.read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    assert b"property float nx" in head and f"element vertex {len(cloud['points'])}".encode() in head
    rec = np.frombuffer(body, dtype=[("p", "<f4", 3), ("n", "<f4", 3)])
    assert np.ptp(rec["p"][:, 2]) < 0.1 and (rec["n"][:, 2] > 0.99).all()   # flat on z, normals up


def test_measurements_hanging_over_a_well_measured_wall_are_floating():
    # the dice of 2026-11-20: a fuzz of points up to 6 mm above the top face, each of which became a fused point
    P, fr, O = _wall()
    rng = np.random.default_rng(4)
    fuzz = np.c_[rng.uniform(2, 28, (1500, 2)), rng.uniform(0.5, 4.0, 1500)]
    f = floating(np.vstack([P, fuzz]))
    near = fuzz[:, 2] < 1.3                                               # the surface under them is within reach
    assert f[len(P):][near].mean() > 0.6 and f[:len(P)].mean() < 0.002    # the first of three nets
    Q = fuse(np.vstack([P, fuzz]), np.r_[fr, rng.integers(0, 40, 1500)], cell=0.3)["points"]
    assert (Q[:, 2] > 0.3).sum() == 0 and len(Q) > 8000                   # the higher ones are no patch of surface


def test_a_ridge_as_well_measured_as_the_wall_under_it_is_not_floating():
    P, fr, O = _wall()
    rng = np.random.default_rng(5)
    ridge = np.c_[rng.uniform(5, 25, 6000), rng.uniform(14.6, 15.4, 6000), rng.normal(1.0, 0.03, 6000)]   # 0.8 mm wide
    f = floating(np.vstack([P, ridge]))
    assert f[len(P):].mean() < 0.02
    Q = fuse(np.vstack([P, ridge]), np.r_[fr, rng.integers(0, 40, 6000)], cell=0.3)["points"]
    assert (Q[:, 2] > 0.8).sum() > 100                                    # and it is in the fused cloud


def test_a_clump_that_is_not_part_of_a_sheet_is_dropped():
    P, fr, O = _wall()
    rng = np.random.default_rng(6)
    clump = np.array([15.0, 15.0, 6.0]) + rng.normal(0, 0.25, (60, 3))      # 60 measurements hanging in the air
    Q = fuse(np.vstack([P, clump]), np.r_[fr, rng.integers(0, 40, 60)], cell=0.3)["points"]
    assert (Q[:, 2] > 1.0).sum() == 0
    kept = fuse(np.vstack([P, clump]), np.r_[fr, rng.integers(0, 40, 60)], cell=0.3, min_patch=0, floaters=False)["points"]
    assert (kept[:, 2] > 1.0).sum() > 0                                   # it is the patch rule that removes it


def test_points_other_frames_looked_through_are_carved():
    P, fr, O = _wall()
    rng = np.random.default_rng(7)
    ghost = np.c_[rng.uniform(5, 25, (800, 2)), rng.uniform(2.5, 3.5, 800)]  # a phantom layer 3 mm above the wall
    pts = np.vstack([P, ghost])
    origins = np.vstack([P + [0, 0, 400.0], ghost + [0, 0, 400.0]])         # everything was measured from above
    keep = seen_through(pts, origins)
    assert keep[len(P):].mean() < 0.1 and keep[:len(P)].mean() > 0.995
    cloud = fuse_scan({"points": pts, "frames": np.r_[fr, rng.integers(0, 40, 800)], "origins": origins}, cell=0.5)
    assert (cloud["points"][:, 2] > 1.0).sum() == 0
    full = {"points": pts, "frames": np.r_[fr, rng.integers(0, 40, 800)], "origins": origins, "board": np.zeros(6)}
    left = backed_scan(full, fuse_scan(full, cell=0.5, return_index=True))
    assert len(left["points"]) == len(left["frames"]) == len(left["origins"]) > 0.95 * len(P)
    assert (left["points"][:, 2] > 1.0).sum() == 0 and len(left["board"]) == 6      # the mesher never sees the ghost
