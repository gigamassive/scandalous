# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from scandalous.geometry.merge import (
    Alignment, align_from_markers, align_from_pairs, merge_scans, next_picks, describe, is_ambiguous, object_markers,
    object_part, plausible, refine_pairs_icp, register, rotations, undecided, _match_markers)


def block(rng, n=30000):
    """Surface points and outward normals of an asymmetric block: 90 x 50 x 30 mm with a 30 x 25 mm step cut from one corner."""
    size = np.array([90.0, 50.0, 30.0])
    P, N = [], []
    for axis in range(3):
        for side in (0, 1):
            X = rng.uniform(0, size, (n // 6, 3)); X[:, axis] = side * size[axis]
            m = np.zeros((len(X), 3)); m[:, axis] = 2 * side - 1
            P.append(X); N.append(m)
    P, N = np.vstack(P), np.vstack(N)
    keep = ~((P[:, 0] > 60) & (P[:, 1] > 25) & (P[:, 2] > 15))
    P, N = P[keep], N[keep]
    a = rng.uniform([60, 25, 15], [90, 50, 15], (n // 12, 3)); b = rng.uniform([60, 25, 15], [60, 50, 30], (n // 24, 3))
    c = rng.uniform([60, 25, 15], [90, 25, 30], (n // 24, 3))
    return np.vstack([P, a, b, c]), np.vstack([N, np.tile([0, 0, 1.0], (len(a), 1)), np.tile([1.0, 0, 0], (len(b), 1)),
                                               np.tile([0, 1.0, 0], (len(c), 1))])


def ring(P, N, height):
    """What a scanner circling the block at `height` sees: the walls plus the top or bottom, each point with its viewpoint."""
    eyes = np.array([[45 + 350 * np.cos(a), 25 + 350 * np.sin(a), height] for a in np.radians([45, 135, 225, 315])])
    facing = np.einsum("nki,ni->nk", eyes[None] - P[:, None], N)
    seen = facing.max(1) > 0
    return P[seen], eyes[facing[seen].argmax(1)]


def turn(axis, deg):
    a = np.radians(deg); k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def test_rotations_are_proper_and_spread_out():
    R = rotations(200)
    assert np.allclose(np.linalg.det(R), 1) and np.allclose(R @ R.transpose(0, 2, 1), np.eye(3))
    assert len(np.unique(np.round(R, 6), axis=0)) == 200


def test_a_scan_of_the_other_side_is_placed_where_it_belongs():
    rng = np.random.default_rng(3)
    P, N = block(rng)
    A, AO = ring(P, N, 300.0)
    B, BO = ring(P, N, -300.0)
    R, t = turn([1, 2, 3], 130), np.array([40.0, -70.0, 25.0])
    fits = register((B @ R.T + t, BO @ R.T + t), (A, AO), n_rot=1500, keep=40)
    best = fits[0]
    back = (B @ R.T + t) @ best.R.T + best.t
    assert np.median(np.linalg.norm(back - B, axis=1)) < 1.0


def test_object_part_removes_the_board_and_strays():
    rng = np.random.default_rng(0)
    obj = rng.uniform([0, 0, 2], [40, 40, 40], (4000, 3))
    board = np.c_[rng.uniform(-50, 90, (1000, 2)), np.zeros(1000)]
    stray = rng.uniform(0, 2, (10, 3)) + [400, 400, 100]
    P = np.vstack([obj, board, stray])
    P2, O2, _ = object_part({"points": P, "origins": P + [0, 0, 300], "frames": np.arange(len(P)),
                             "board": np.r_[0, 0, 0, 0, 0, 1.0]})
    assert len(P2) == 4000 and P2[:, 2].min() > 1.5


def fit(score):
    return Alignment(np.eye(3), np.zeros(3), score, score, 0.0, 0.5)


def test_only_close_fits_are_offered_and_picks_wrap_round():
    fits = [[fit(0.9), fit(0.85), fit(0.2)], [fit(0.8), fit(0.75)]]
    assert [plausible(f) for f in fits] == [2, 2]
    seen = [[0, 0]]
    for _ in range(4):
        seen.append(next_picks(fits, seen[-1]))
    assert seen == [[0, 0], [0, 1], [1, 0], [1, 1], [0, 0]]


def test_a_single_clear_fit_has_no_alternative():
    assert next_picks([[fit(0.9), fit(0.1)]], [0]) is None


def test_merging_needs_two_scans():
    with pytest.raises(ValueError):
        merge_scans([{}])


# ---------------------------------------------------------------------------
# align_from_pairs
# ---------------------------------------------------------------------------

def _make_scan(rng, n=3000):
    """A small synthetic point cloud (sphere surface) with outward normals and scanner origins."""
    theta = rng.uniform(0, np.pi, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    P = np.c_[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)] * 20.0
    N = P / np.linalg.norm(P, axis=1, keepdims=True)
    O = P + N * 300.0
    return P, O


def test_align_from_pairs_one_pair_translation_only():
    """1 pair → R=I, t = fixed - moving."""
    fixed = np.array([[10.0, 0.0, 0.0]])
    moving = np.array([[0.0, 0.0, 0.0]])
    R, t = align_from_pairs(fixed, moving)
    assert np.allclose(R, np.eye(3))
    assert np.allclose(t, [10.0, 0.0, 0.0])


def test_align_from_pairs_two_pairs_raises():
    fixed = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    moving = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="under-constrained"):
        align_from_pairs(fixed, moving)


def test_align_from_pairs_three_pairs_exact_recovery():
    """3 noiseless pairs → exact R and t."""
    rng = np.random.default_rng(7)
    R_true = turn([1, 2, 3], 37)
    t_true = np.array([5.0, -3.0, 2.0])
    moving = rng.uniform(-30, 30, (3, 3))
    fixed = moving @ R_true.T + t_true
    R, t = align_from_pairs(fixed, moving)
    assert np.allclose(R, R_true, atol=1e-10)
    assert np.allclose(t, t_true, atol=1e-10)


def test_align_from_pairs_noisy_recovery():
    """Weighted Kabsch on 10 noisy pairs recovers the transform to <1 mm."""
    rng = np.random.default_rng(42)
    R_true = turn([0, 0, 1], 55)
    t_true = np.array([10.0, -5.0, 3.0])
    moving = rng.uniform(-40, 40, (10, 3))
    noise = rng.normal(0, 0.3, (10, 3))
    fixed = moving @ R_true.T + t_true + noise
    R, t = align_from_pairs(fixed, moving)
    # apply transform to moving and check residuals
    residuals = np.linalg.norm(moving @ R.T + t - fixed, axis=1)
    assert residuals.mean() < 1.0


def test_align_from_pairs_weighted():
    """Weights: outlier pairs have zero weight and must not corrupt the result."""
    rng = np.random.default_rng(99)
    R_true = turn([1, 0, 0], 45)
    t_true = np.array([0.0, 20.0, 0.0])
    moving = rng.uniform(-20, 20, (6, 3))
    fixed = moving @ R_true.T + t_true
    # corrupt the last pair
    fixed_bad = fixed.copy()
    fixed_bad[5] += 1000.0
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    R, t = align_from_pairs(fixed_bad, moving, weights=w)
    residuals = np.linalg.norm(moving[:5] @ R.T + t - fixed[:5], axis=1)
    assert residuals.max() < 1e-6


def test_align_from_pairs_symmetric_cube_resolved_by_pairs():
    """A cube has 24-fold symmetry; specifying 3 non-collinear pairs should pin down a unique rotation."""
    R_true = turn([1, 1, 0], 60)
    t_true = np.array([3.0, -7.0, 2.0])
    # label three corners of a unit cube
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float) * 20.0
    fixed_pts = corners @ R_true.T + t_true
    moving_pts = corners
    R, t = align_from_pairs(fixed_pts, moving_pts)
    residuals = np.linalg.norm(moving_pts @ R.T + t - fixed_pts, axis=1)
    assert residuals.max() < 1e-8


# ---------------------------------------------------------------------------
# refine_pairs_icp
# ---------------------------------------------------------------------------

def test_icp_improves_perturbed_start():
    """ICP should reduce the mean distance between matched cloud and target."""
    rng = np.random.default_rng(5)
    P, O = _make_scan(rng, n=2000)
    # perturb by a small rotation and translation
    R_perturb = turn([0, 1, 0], 5)
    t_perturb = np.array([2.0, 0.0, 0.0])
    P_moving = P @ R_perturb.T + t_perturb
    O_moving = O @ R_perturb.T + t_perturb
    # initial identity transform (misaligned by the perturbation)
    R_id, t_id = np.eye(3), np.zeros(3)
    R_ref, t_ref = refine_pairs_icp((P_moving, O_moving), (P, O), R_id, t_id)
    before = np.mean(np.linalg.norm(P_moving - P, axis=1))
    after = np.mean(np.linalg.norm(P_moving @ R_ref.T + t_ref - P, axis=1))
    assert after < before


def test_icp_fallback_on_distant_clouds():
    """If clouds are too far apart ICP should return the original (R, t)."""
    rng = np.random.default_rng(6)
    P, O = _make_scan(rng, n=500)
    P2 = P + np.array([1000.0, 0.0, 0.0])
    O2 = O + np.array([1000.0, 0.0, 0.0])
    R0, t0 = turn([0, 0, 1], 20), np.array([1.0, 0.0, 0.0])
    R_ref, t_ref = refine_pairs_icp((P2, O2), (P, O), R0, t0)
    assert np.allclose(R_ref, R0) and np.allclose(t_ref, t0)


# ---------------------------------------------------------------------------
# merge_scans with pairs
# ---------------------------------------------------------------------------

def _minimal_scan(P, O):
    return {"points": P, "origins": O, "frames": np.arange(len(P)), "board": np.zeros(0)}


def test_merge_scans_uses_pairs_instead_of_rotation_search():
    """merge_scans with pairs must bypass the rotation search and place the scan correctly."""
    rng = np.random.default_rng(77)
    P_base, O_base = _make_scan(rng, n=1000)
    R_true = turn([0, 0, 1], 30)
    t_true = np.array([5.0, 0.0, 0.0])
    P2 = P_base @ R_true.T + t_true
    O2 = O_base @ R_true.T + t_true
    scan1 = _minimal_scan(P_base, O_base)
    scan2 = _minimal_scan(P2, O2)
    # pick 4 known correspondences
    idx = [0, 100, 200, 300]
    pair_spec = {
        "fixed": P_base[idx],
        "moving": P2[idx],  # points in moving frame that correspond to fixed
    }
    result = merge_scans([scan1, scan2], pairs=[pair_spec])
    # the merged scan should contain points from both scans
    assert len(result["scan"]["points"]) > len(P_base) // 2
    assert len(result["fits"]) == 1


# ---------------------------------------------------------------------------
# marker-based alignment
# ---------------------------------------------------------------------------

def _marker_set(rng, n=12, spread=200.0):
    """Random 3-D marker positions spread over a board-sized area."""
    return rng.uniform(-spread / 2, spread / 2, (n, 3)).astype(float)


def test_match_markers_partial_overlap():
    """With 6 shared markers out of 12 the matcher finds >=4 inliers."""
    rng = np.random.default_rng(1)
    all_markers = _marker_set(rng, n=12)
    # fixed sees markers 0-8, moving sees 4-11 (shared: 4-8 = 5 markers)
    fixed_m = all_markers[:9]
    moving_m = all_markers[4:]          # 8 markers; 5 are shared
    # moving is in a different coordinate frame
    R_true = turn([0, 0, 1], 42)
    t_true = np.array([10.0, -5.0, 3.0])
    moving_m_tf = moving_m @ R_true.T + t_true
    fixed_idx, moving_idx = _match_markers(fixed_m, moving_m_tf)
    assert fixed_idx is not None
    assert len(fixed_idx) >= 4


def test_match_markers_outliers():
    """Mirrored decoy markers in moving do not prevent finding the true 4 shared markers."""
    rng = np.random.default_rng(2)
    true_markers = _marker_set(rng, n=6)
    R_true = turn([1, 0, 0], 20)
    t_true = np.array([5.0, 5.0, 0.0])
    # fixed: true markers
    fixed_m = true_markers
    # moving: true markers (transformed) + 4 mirrored decoys
    moving_true = true_markers @ R_true.T + t_true
    decoys = moving_true.copy()
    decoys[:, 0] *= -1          # mirror decoys – different signature
    decoys += rng.uniform(50, 100, decoys.shape)
    moving_m = np.vstack([moving_true, decoys[:4]])
    fixed_idx, moving_idx = _match_markers(fixed_m, moving_m)
    assert fixed_idx is not None
    # all inliers must be from the true markers (indices 0-5 in moving)
    assert all(i < len(moving_true) for i in moving_idx)


def test_align_from_markers_recovers_transform():
    """align_from_markers should recover R and t to sub-mm accuracy on clean data."""
    rng = np.random.default_rng(3)
    all_markers = _marker_set(rng, n=10)
    R_true = turn([1, 2, 3], 55)
    t_true = np.array([7.0, -3.0, 2.0])
    fixed_m = all_markers
    moving_m = all_markers @ R_true.T + t_true
    R, t = align_from_markers(fixed_m, moving_m)
    residuals = np.linalg.norm(moving_m @ R.T + t - fixed_m, axis=1)
    assert residuals.mean() < 0.5


def test_align_from_markers_raises_when_too_few():
    """align_from_markers raises ValueError with fewer than 4 shared markers."""
    rng = np.random.default_rng(4)
    fixed_m = _marker_set(rng, n=3)      # only 3
    moving_m = _marker_set(rng, n=3)
    with pytest.raises(ValueError, match="4"):
        align_from_markers(fixed_m, moving_m)


def _minimal_scan_with_markers(P, O, markers):
    return {"points": P, "origins": O, "frames": np.arange(len(P)),
            "board": np.zeros(0), "markers": markers.astype(np.float32)}


def test_merge_scans_uses_markers_when_available():
    """merge_scans should use marker alignment (not rotation search) when both scans have >=4 shared markers."""
    rng = np.random.default_rng(5)
    P_base, O_base = _make_scan(rng, n=800)
    R_true = turn([0, 1, 0], 25)
    t_true = np.array([3.0, 0.0, 1.0])
    P2 = P_base @ R_true.T + t_true
    O2 = O_base @ R_true.T + t_true

    all_markers = _marker_set(rng, n=8, spread=100.0)
    markers1 = all_markers                               # fixed frame
    markers2 = all_markers @ R_true.T + t_true          # moving frame

    scan1 = _minimal_scan_with_markers(P_base, O_base, markers1)
    scan2 = _minimal_scan_with_markers(P2, O2, markers2)

    logs = []
    result = merge_scans([scan1, scan2], log=logs.append)
    assert any("marker" in m for m in logs), "marker path was not taken"
    assert len(result["scan"]["points"]) > len(P_base) // 2


def test_merge_scans_falls_back_to_shape_when_markers_insufficient():
    """When one scan has no markers merge_scans falls back to shape alignment."""
    rng = np.random.default_rng(6)
    P_base, O_base = _make_scan(rng, n=800)
    R_true = turn([0, 0, 1], 15)
    t_true = np.array([2.0, 0.0, 0.0])
    P2 = P_base @ R_true.T + t_true
    O2 = O_base @ R_true.T + t_true

    scan1 = _minimal_scan(P_base, O_base)                # no markers
    scan2 = _minimal_scan(P2, O2)                        # no markers

    logs = []
    # run with tiny n_rot to keep it fast; just check the fallback path is taken
    result = merge_scans([scan1, scan2], n_rot=50, keep=5, log=logs.append)
    assert not any("marker" in m for m in logs), "marker path should not be taken without markers"
    assert len(result["scan"]["points"]) > 0


def test_each_scans_colours_stay_with_its_points_through_a_merge():
    """Every scan of a series can have its own colour pass: the merged scan keeps each point's colour."""
    rng = np.random.default_rng(77)
    P, O = _make_scan(rng, n=1000)
    R, t = turn([0, 0, 1], 30), np.array([5.0, 0.0, 0.0])
    one, two = _minimal_scan(P, O), _minimal_scan(P @ R.T + t, O @ R.T + t)
    one["colors"], one["colored"] = np.tile(np.array([250, 10, 10], np.uint8), (len(P), 1)), np.ones(len(P), bool)
    idx = [0, 100, 200, 300]
    spec = {"fixed": P[idx], "moving": (P @ R.T + t)[idx]}
    scan = merge_scans([one, two], pairs=[spec])["scan"]                        # the second scan had no colour pass
    n1 = len(object_part(one)[0])
    assert len(scan["colors"]) == len(scan["points"]) == len(scan["colored"])
    assert scan["colored"][:n1].all() and not scan["colored"][n1:].any()
    assert (scan["colors"][:n1] == [250, 10, 10]).all()
    assert "colors" not in merge_scans([_minimal_scan(P, O), two], pairs=[spec])["scan"]     # none had: none made up


# ---------------------------------------------------------------------------
# an object turned over on its board between two scans
# ---------------------------------------------------------------------------

def plate(rng, n=40000):
    """Surface points and outward normals of a flat part: 70 x 44 x 6 mm with a 24 x 16 mm corner cut away, so its
    outline is not its own mirror image."""
    size = np.array([70.0, 44.0, 6.0])
    P, N = [], []
    for axis, share in ((0, 0.06), (1, 0.08), (2, 0.36)):
        for side in (0, 1):
            X = rng.uniform(0, size, (int(n * share), 3)); X[:, axis] = side * size[axis]
            m = np.zeros((len(X), 3)); m[:, axis] = 2 * side - 1
            P.append(X); N.append(m)
    P, N = np.vstack(P), np.vstack(N)
    keep = ~((P[:, 0] > 46) & (P[:, 1] > 28))
    a = rng.uniform([46, 28, 0], [46, 44, 6], (n // 40, 3)); b = rng.uniform([46, 28, 0], [70, 28, 6], (n // 30, 3))
    return (np.vstack([P[keep], a, b]),
            np.vstack([N[keep], np.tile([1.0, 0, 0], (len(a), 1)), np.tile([0, 1.0, 0], (len(b), 1))]))


def on_board(P, N, rng, markers):
    """A scan of the part lying on the board z = 0, from above: its top and sides, and the board's own markers."""
    eyes = np.array([[35 + 300 * np.cos(a), 22 + 300 * np.sin(a), 250.0] for a in np.radians([45, 135, 225, 315])])
    facing = np.einsum("nki,ni->nk", eyes[None] - P[:, None], N)
    seen = (facing.max(1) > 0) & (N[:, 2] > -0.5)
    Q = P[seen] + rng.normal(0, 0.03, (int(seen.sum()), 3))
    return {"points": Q, "origins": eyes[facing[seen].argmax(1)], "frames": np.arange(len(Q)) // 50,
            "board": np.array([0, 0, 0, 0, 0, 1.0]), "markers": markers}


def test_board_markers_and_strays_do_not_place_a_scan():
    rng = np.random.default_rng(1)
    P, N = plate(rng, 8000)
    on_it = np.array([[10.0, 10.0, 6.0], [40.0, 30.0, 6.0]])
    board = np.c_[rng.uniform(-80, 150, (12, 2)), np.zeros(12)]
    stray = np.array([[200.0, 50.0, 60.0], [-90.0, 0.0, -40.0]])                # a reflection taken for a marker
    scan = on_board(P, N, rng, np.vstack([board, on_it, stray]))
    got = object_markers(scan)
    assert len(got) == 2 and np.allclose(np.sort(got, 0), np.sort(on_it, 0))
    in_place = dict(scan, board=np.zeros(0))
    assert len(object_markers(in_place)) == 16                                  # no board: every marker is the object's


def test_a_flat_part_turned_over_on_the_board_is_merged_turned_over():
    """2026-11-28: a phone scanned, turned over and scanned again came out with its back laid on its front: the board's
    markers had not moved, and by shape a flat part overlaps best the same way up."""
    rng = np.random.default_rng(2)
    P, N = plate(rng)
    board = np.c_[rng.uniform(-80, 150, (14, 2)), np.zeros(14)]                 # the same board under both scans
    first = on_board(P, N, rng, board)
    F = np.diag([1.0, -1.0, -1.0])                                              # turned over about x, ...
    R = turn([0, 0, 1], 70) @ F                                                 # ... and put down at another angle
    t = np.array([25.0, -10.0, 6.0])
    second = on_board(P @ R.T + t, N @ R.T, rng, board)
    logs = []
    result = merge_scans([first, second], n_rot=400, keep=10, log=logs.append)
    fit = result["fits"][0][0]
    assert fit.turned > 0.8 and any("turned over" in m for m in logs) and not any("(markers)" in m for m in logs)
    assert "turned over, outlines match" in describe(result)[0]
    truth = (second["points"] - t) @ R                                          # where its points are on the part
    back = second["points"] @ fit.R.T + fit.t
    assert np.median(np.linalg.norm(back - truth, axis=1)) < 1.0
    assert plausible(result["fits"][0]) >= 2                                    # the fits by shape stay on offer
    merged = result["scan"]["points"]
    assert np.percentile(merged[:, 2], 1) < 0.5 and np.percentile(merged[:, 2], 99) > 5.5      # both faces, 6 mm apart


def slab(rng, n=160000):
    """A phone-like part: a plain 70 x 44 x 6 mm slab, the same outline after half a turn, but for one button 12 mm
    long standing 1 mm proud of a long side, off its middle."""
    size = np.array([70.0, 44.0, 6.0])
    P, N = [], []
    for axis, share in ((0, 0.06), (1, 0.08), (2, 0.36)):
        for side in (0, 1):
            X = rng.uniform(0, size, (int(n * share), 3)); X[:, axis] = side * size[axis]
            m = np.zeros((len(X), 3)); m[:, axis] = 2 * side - 1
            P.append(X); N.append(m)
    for z, up in ((1.0, -1.0), (5.0, 1.0)):                                     # the button's top and underside
        P.append(np.c_[rng.uniform([10, -1.0], [22, 0], (n // 60, 2)), np.full(n // 60, z)])
        N.append(np.tile([0, 0, up], (n // 60, 1)))
    P.append(np.c_[rng.uniform(10, 22, n // 60), np.full(n // 60, -1.0), rng.uniform(1, 5, n // 60)])   # its face
    N.append(np.tile([0, -1.0, 0], (n // 60, 1)))
    return np.vstack(P), np.vstack(N)


def test_a_button_on_the_edge_says_which_way_round_a_turned_over_part_goes():
    """2026-11-28: a phone's outline is the same after half a turn, so two turned-over fits matched alike and the one
    with the buttons on the wrong side came first."""
    rng = np.random.default_rng(3)
    P, N = slab(rng)
    board = np.zeros((0, 3))
    first = on_board(P, N, rng, board)
    R = turn([0, 0, 1], 70) @ np.diag([1.0, -1.0, -1.0])
    t = np.array([25.0, -10.0, 6.0])
    second = on_board(P @ R.T + t, N @ R.T, rng, board)
    logs = []
    fits = merge_scans([first, second], n_rot=200, keep=5, log=logs.append)["fits"][0]
    assert fits[0].turned > 0.8 and fits[1].turned > 0.8                        # both ways round match by outline
    assert fits[0].proud < 0.5 * fits[1].proud and any("details on its edge" in m for m in logs)
    truth = (second["points"] - t) @ R
    back = second["points"] @ fits[0].R.T + fits[0].t
    assert np.median(np.linalg.norm(back - truth, axis=1)) < 0.5               # the button lies on the button
    wrong = second["points"] @ fits[1].R.T + fits[1].t
    assert np.median(np.linalg.norm(wrong - truth, axis=1)) > 10               # the other is the half turn


def test_thinning_by_packed_cell_keys_keeps_the_same_points_as_sorting_rows():
    from scandalous.geometry.merge import _thin
    rng = np.random.default_rng(4)
    P = rng.uniform(-300, 300, (20000, 3))
    _, i = np.unique(np.floor(P / 1.5).astype(np.int64), axis=0, return_index=True)
    assert np.array_equal(_thin(P, 1.5), np.sort(i))


def die(rng, marks=True, n=150000, size=40.0, r=4.0, depth=2.0):
    """A cube with a different pattern of round recesses on each face (1 to 6 of them), like a die: it fits itself 24
    ways and only the recesses say which is which. -> points, outward normals, lying on z = 0."""
    spots = np.array([[0.5, 0.5], [0.2, 0.2], [0.8, 0.8], [0.2, 0.8], [0.8, 0.2], [0.2, 0.5], [0.8, 0.5]]) * size
    counts = {(0, 0): 1, (0, 1): 6, (1, 0): 2, (1, 1): 5, (2, 0): 3, (2, 1): 4}       # opposite faces add up to seven
    P, N = [], []
    for axis in range(3):
        for side in (0, 1):
            X = rng.uniform(0, size, (n // 6, 3)); X[:, axis] = side * size
            m = np.zeros((len(X), 3)); m[:, axis] = 2 * side - 1
            if marks:
                uv = np.delete(X, axis, 1)
                near = np.linalg.norm(uv[:, None] - spots[None, :counts[axis, side]], axis=2).min(1)
                X[near < r, axis] -= (2 * side - 1) * depth              # the floor of each recess
            P.append(X); N.append(m)
    return np.vstack(P), np.vstack(N)


def from_above(P, N, rng):
    """A scan of the object lying on the board z = 0: its top and sides, seen from four places above it."""
    c = P.mean(0)
    eyes = np.array([[c[0] + 300 * np.cos(a), c[1] + 300 * np.sin(a), 250.0] for a in np.radians([45, 135, 225, 315])])
    facing = np.einsum("nki,ni->nk", eyes[None] - P[:, None], N)
    seen = (facing.max(1) > 0) & (N[:, 2] > -0.5)
    Q = P[seen] + rng.normal(0, 0.03, (int(seen.sum()), 3))
    return {"points": Q, "origins": eyes[facing[seen].argmax(1)], "frames": np.arange(len(Q)) // 50,
            "board": np.array([0, 0, 0, 0, 0, 1.0]), "markers": np.zeros((0, 3), np.float32)}


def tipped(P, N, rng):
    """The same object tipped onto a side (a quarter turn about x), put down at another angle and place."""
    R = turn([0, 0, 1], 35) @ turn([1, 0, 0], 90)
    Q = P @ R.T
    t = np.array([60.0, -30.0, -Q[:, 2].min()])
    return from_above(Q + t, N @ R.T, rng), R, t


def test_a_die_tipped_onto_a_side_is_joined_by_its_pips():
    """2026-12-05: a die scanned, tipped onto a side and scanned again was joined 'turned over', the pips of one scan
    lying on plain faces of the other. Every face of a cube has the same outline, so the turned-over test always
    passes, and laying top on top overlaps most: only the pips say which of the 24 ways is right."""
    rng = np.random.default_rng(5)
    P, N = die(rng)
    first = from_above(P, N, rng)
    second, R, t = tipped(P, N, rng)
    logs = []
    result = merge_scans([first, second], n_rot=1500, keep=40, log=logs.append)
    fits = result["fits"][0]
    fit = fits[0]
    truth = (second["points"] - t) @ R                                          # where its points are on the die
    back = second["points"] @ fit.R.T + fit.t
    assert np.median(np.linalg.norm(back - truth, axis=1)) < 1.0
    assert fit.by_detail and fit.detail < 0.01 and any("the details agree in one" in m for m in logs)
    assert "chosen by its details" in describe(result)[0] and "Pick Matching Points" not in describe(result)[0]
    assert not is_ambiguous(fits) and not undecided(fits)
    assert plausible(fits) >= 2 and all(a.by_detail is False for a in fits[1:])  # the other ways stay on offer


def test_a_plain_cube_is_left_as_the_shape_ranks_it():
    """With nothing on its faces every way round is as good as another: no fit is called the one the details chose."""
    rng = np.random.default_rng(6)
    P, N = die(rng, marks=False, n=60000)
    first = from_above(P, N, rng)
    second, _, _ = tipped(P, N, rng)
    result = merge_scans([first, second], n_rot=400, keep=10)
    assert not any(a.by_detail for a in result["fits"][0])
    assert "chosen by its details" not in describe(result)[0] and "Pick Matching Points" not in describe(result)[0]


def _fit(score, detail, turned=0.0, by_detail=False):
    return Alignment(np.eye(3), np.zeros(3), score, score, 0.0, 0.2, turned=turned, detail=detail, by_detail=by_detail)


def test_when_no_fit_stands_out_the_user_is_told_and_pointed_to_picking_points():
    fits = [_fit(0.72, 0.05, turned=0.83), _fit(0.95, 0.04), _fit(0.94, 0.035), _fit(0.5, float("nan"))]
    assert undecided(fits) and plausible(fits) == 3
    line = describe({"fits": [fits], "picks": [0]})[0]
    assert line.startswith("Scan 2: turned over, outlines match 83%, fit 1 of 3") and "Pick Matching Points" in line
    assert "Pick Matching Points" in describe({"fits": [fits], "picks": [1]})[0]
    quiet = [_fit(0.95, 0.002), _fit(0.94, 0.003)]                              # nothing disagrees: nothing to warn of
    assert not undecided(quiet) and "Pick Matching Points" not in describe({"fits": [quiet], "picks": [0]})[0]
    never_compared = [_fit(0.95, float("nan")), _fit(0.94, float("nan"))]
    assert not undecided(never_compared)


def test_the_fit_chosen_by_its_details_is_on_offer_even_below_the_others():
    # It leads the list although its score is under PLAUSIBLE of the best: it and the rest are all offered.
    fits = [_fit(0.70, 0.004, by_detail=True), _fit(0.72, 0.05, turned=0.83), _fit(0.95, 0.04), _fit(0.94, 0.03),
            _fit(0.60, 0.06)]
    assert plausible(fits) == 4 and not is_ambiguous(fits) and not undecided(fits)
    assert next_picks([fits], [0]) == [1] and next_picks([fits], [3]) == [0]
