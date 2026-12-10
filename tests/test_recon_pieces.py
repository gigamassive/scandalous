# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The cleaning steps work a large cloud in pieces on several cores: the answer must not depend on the pieces."""
import numpy as np
from scipy.spatial import cKDTree

from scandalous.scanning import recon


def _sheet(n=130_000, frames=400, seed=0):
    """A flat sheet crossed by many frames: more points than one piece holds, so several pieces are worked."""
    rng = np.random.default_rng(seed)
    P = np.c_[rng.random((n, 2)) * [120.0, 80.0], rng.normal(0, 0.03, n)]
    return P, rng.integers(0, frames, n) * 25              # frame ids far enough apart to count as other passes


def test_the_surface_from_other_frames_is_the_same_in_pieces_as_in_one_go():
    P, FR = _sheet()
    C, N, support, flat = recon._other_frames_surface(P, FR, radius=2.5)
    for a in (0, 49_990, 50_000, 99_999, len(P) - 200):    # either side of the joins between pieces, and the last one
        rows = np.arange(a, min(a + 200, len(P)))
        d, idx = cKDTree(P).query(P[rows], 40, distance_upper_bound=2.5)
        for r, dr, ir in zip(rows, d, idx):
            near = ir[np.isfinite(dr)]
            near = near[np.abs(FR[near] - FR[r]) >= 20]
            assert support[r] == len(near)
            assert np.allclose(C[r], P[near].mean(0), atol=1e-9)
    assert flat.mean() > 0.99 and (np.abs(N[:, 2]) > 0.95).mean() > 0.99


def test_cleaning_a_large_cloud_drops_the_strays_wherever_they_fall_among_the_pieces():
    P, FR = _sheet()
    stray = np.array([10, 50_010, 100_010, len(P) - 10])
    P[stray, 2] += 1.5                                      # off the sheet the other passes agree on
    keep = recon.surface_consensus(P, FR)
    assert not keep[stray].any() and keep.mean() > 0.99
    lone = P.copy()
    lone[stray] += [0, 0, 40.0]                             # far from everything: no neighbours, no other frames
    assert not recon.remove_outliers(lone, return_mask=True)[stray].any()
    assert not recon.multi_frame_support(lone, FR)[stray].any()
    assert np.array_equal(recon.remove_outliers(lone, return_mask=True),
                          cKDTree(lone).query_ball_point(lone, 2.0, return_length=True) > 6)


def test_normals_of_a_large_cloud_are_right_in_every_piece():
    from scandalous.geometry.mesh import _normals
    rng = np.random.default_rng(2)
    n = 120_000
    P = np.c_[rng.random((n, 2)) * [200.0, 150.0], rng.normal(0, 0.02, n)]
    O = np.tile([100.0, 75.0, 300.0], (n, 1))
    N, flatness = _normals(np, P, O, 16, 2.0)
    assert N.shape == (n, 3) and (N[:, 2] > 0.95).mean() > 0.995          # up, towards the scanner, start to end
    for a in (0, 49_990, 99_990, n - 100):
        assert (N[a:a + 100, 2] > 0.9).mean() > 0.97
    whole = _normals(np, P[:40_000], O[:40_000], 16, 2.0)[0]             # one piece: no threads
    assert whole.shape == (40_000, 3) and (whole[:, 2] > 0.95).mean() > 0.99
