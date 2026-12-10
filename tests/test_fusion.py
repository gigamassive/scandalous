# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from scandalous.geometry import fusion


def stripes_on(surface_z, n_frames=12, noise=0.1, seed=0, x=(-10, 10), y=(-10, 10), spacing=0.35, origin_z=300.0):
    """Laser frames over z = surface_z(x, y): each frame is a few straight stripes in stripe order, with noise."""
    r = np.random.default_rng(seed)
    P, O, FR = [], [], []
    for f in range(n_frames):
        ang = r.uniform(0, np.pi)
        d = np.array([np.cos(ang), np.sin(ang)])
        for off in np.linspace(-8, 8, 7) + r.uniform(-1, 1):
            s = np.arange(-15, 15, spacing)
            xy = off * np.array([-d[1], d[0]]) + s[:, None] * d
            ok = (xy[:, 0] > x[0]) & (xy[:, 0] < x[1]) & (xy[:, 1] > y[0]) & (xy[:, 1] < y[1])
            xy = xy[ok]
            z = surface_z(xy[:, 0], xy[:, 1]) + r.normal(0, noise, len(xy))
            P.append(np.c_[xy, z]); FR.append(np.full(len(xy), f))
            O.append(np.repeat([[r.uniform(-50, 50), r.uniform(-50, 50), origin_z]], len(xy), 0))
    return np.vstack(P), np.vstack(O), np.concatenate(FR)


def test_segments_join_neighbours_on_one_stripe_only():
    P = np.array([[0, 0, 0], [0.4, 0, 0], [0.8, 0, 0], [5, 0, 0], [5.3, 0, 0]], float)
    seg = fusion.stripe_segments(P, np.array([1, 1, 1, 1, 2]))
    assert seg.tolist() == [[0, 1], [1, 2]]          # the 4.2 mm jump and the frame change are not joined


def test_fused_plane_is_flatter_than_the_points():
    P, O, FR = stripes_on(lambda x, y: np.zeros_like(x), noise=0.1)
    field = fusion.fuse(P, O, FR, voxel=0.2, min_weight=0)
    V, F = fusion.field_mesh(field)
    inner = (np.abs(V[:, 0]) < 7) & (np.abs(V[:, 1]) < 7)
    assert inner.sum() > 1000
    assert np.abs(V[inner, 2]).mean() < 0.04             # the points scatter 0.08 mm mean about the plane
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert (fn[:, 2] > 0).mean() > 0.95                  # faces towards the scanner


def test_a_stripe_from_one_frame_is_dropped():
    P, O, FR = stripes_on(lambda x, y: np.zeros_like(x), noise=0.05)
    s = np.arange(-8, 8, 0.35)
    stray = np.c_[s, np.zeros_like(s), np.full_like(s, 3.0)]   # a mispaired line 3 mm above the surface
    P = np.vstack([P, stray]); O = np.vstack([O, np.repeat([[0, 0, 300.0]], len(s), 0)])
    FR = np.r_[FR, np.full(len(s), 99)]
    V, _ = fusion.field_mesh(fusion.fuse(P, O, FR, voxel=0.2))
    assert (V[:, 2] > 1.5).sum() == 0


def test_line_of_sight_removes_a_surface_the_scanner_looked_through():
    P, O, FR = stripes_on(lambda x, y: np.zeros_like(x), noise=0.05, n_frames=40)
    ghost = stripes_on(lambda x, y: np.full_like(x, 2.0), noise=0.05, n_frames=2, seed=5, x=(-6, 6), y=(-6, 6))
    P = np.vstack([P, ghost[0]]); O = np.vstack([O, ghost[1]]); FR = np.r_[FR, ghost[2] + 100]
    kept = fusion.fused_points(fusion.fuse(P, O, FR, voxel=0.2, min_weight=0))[0]
    no_carve = fusion.fused_points(fusion.fuse(P, O, FR, voxel=0.2, min_weight=0, carve=0))[0]
    assert (no_carve[:, 2] > 1.5).sum() > 300              # 2 frames agree on it ...
    assert (kept[:, 2] > 1.5).sum() < 0.25 * (no_carve[:, 2] > 1.5).sum()   # ... but rays from 40 passed through it
    assert (kept[:, 2] < 0.5).sum() > 0.9 * (no_carve[:, 2] < 0.5).sum()    # the real surface stays


def test_mesh_scan_uses_the_fusion_when_frames_are_known():
    from scandalous.scanning.scan import mesh_scan
    P, O, FR = stripes_on(lambda x, y: np.zeros_like(x), noise=0.05, n_frames=16)
    logs = []
    mesh_scan({"points": P, "origins": O, "frames": FR, "board": np.zeros(0), "setup": np.array("in_place")},
              log=logs.append)
    assert any("fusing" in m for m in logs)
    logs.clear()
    mesh_scan({"points": P, "origins": O, "board": np.zeros(0), "setup": np.array("in_place")}, log=logs.append)
    assert not any("fusing" in m for m in logs)          # no frame ids (an old file): Poisson as before


def test_closed_mesh_keeps_the_fused_surface():
    def bump(x, y):
        return 2.0 * np.exp(-(x ** 2 + y ** 2) / 20.0)
    P, O, FR = stripes_on(bump, noise=0.08, n_frames=16)
    field = fusion.fuse(P, O, FR, voxel=0.2)
    V, F = fusion.close_mesh(field)
    assert len(F) > 1000
    from scipy.spatial import cKDTree
    unseen = cKDTree(P).query(V)[0] > 3
    assert unseen.any()                                  # Poisson closed the sheet beyond what the laser saw
    seen = (cKDTree(P).query(V)[0] < 0.3) & (np.abs(V[:, 0]) < 6) & (np.abs(V[:, 1]) < 6)
    assert seen.sum() > 500
    assert np.abs(V[seen, 2] - bump(V[seen, 0], V[seen, 1])).mean() < 0.05


def test_fusing_on_several_cores_gives_the_same_field_as_on_one():
    P, O, FR = stripes_on(lambda x, y: 0.05 * x, n_frames=30)
    one = fusion.fuse(P, O, FR, voxel=0.2, min_weight=0, chunk=400, workers=1)       # small pieces: many of them
    many = fusion.fuse(P, O, FR, voxel=0.2, min_weight=0, chunk=400, workers=4)
    whole = fusion.fuse(P, O, FR, voxel=0.2, min_weight=0, chunk=10 ** 9, workers=1)  # one piece
    for f in (many, whole):
        assert np.array_equal(one["key"], f["key"]) and np.array_equal(one["frames"], f["frames"])
        assert np.allclose(one["sdf"], f["sdf"], atol=1e-12) and np.allclose(one["weight"], f["weight"], atol=1e-12)


def test_the_quick_first_test_lets_through_every_voxel_a_segment_reaches():
    """The fusing tests each segment against a ball of voxels with two matrix products, then exactly. Checked against
    the plain way: every voxel centre within S of the segment and between its end planes."""
    r = np.random.default_rng(3)
    P = r.uniform(0, 4, (40, 3)); P[1::2] = P[::2] + r.normal(0, 0.25, (20, 3))        # 20 segments of varied length
    P[3] = P[2]                                                                        # and one of no length
    seg = np.c_[np.arange(0, 40, 2), np.arange(1, 40, 2)]
    lo, voxel, S = np.array([-3.0, -3.0, -3.0]), 0.2, 0.5
    N, O = np.tile([0, 0, 1.0], (40, 1)), np.tile([0, 0, 300.0], (40, 1))
    L = np.linalg.norm(P[seg[:, 1]] - P[seg[:, 0]], axis=1)
    sid, vox, w, n, v = fusion._reached(seg, fusion._offsets(np.ceil((S + L.max() / 2) / voxel * 2) / 2), P, O, N, lo, voxel, S, 0.04)
    got = {(int(s), *map(int, x)) for s, x in zip(sid, vox)}
    g = np.stack(np.meshgrid(*[np.arange(50)] * 3, indexing="ij"), -1).reshape(-1, 3)
    C = lo + (g + 0.5) * voxel
    want = set()
    for s, (i, j) in enumerate(seg):
        AB = P[j] - P[i]; L2 = AB @ AB
        t = (C - P[i]) @ AB / L2 if L2 > 0 else np.zeros(len(C))
        inside = (t >= 0) & (t < 1) if L2 > 0 else np.ones(len(C), bool)
        d = np.linalg.norm(P[i] + np.clip(t, 0, 1)[:, None] * AB - C, axis=1)
        want |= {(s, *map(int, x)) for x in g[inside & (d <= S)]}
    assert got == want and len(want) > 500


def test_a_frame_counts_once_however_its_points_are_split():
    """A voxel seen by a stripe segment and by a lone point of the same frame was seen by one frame, not two."""
    x = np.arange(0, 6, 0.35)
    line = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    # after the stripe: a jump away, one point back beside the stripe, a jump away again. The gaps leave it alone.
    P = np.r_[line, [[40.0, 0, 0]], [[3.0, 0.1, 0.0]], [[50.0, 0, 0]]]
    FR = np.zeros(len(P), int)
    O = np.tile([0.0, 0.0, 300.0], (len(P), 1)); N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    # chunk=5: the work is cut into pieces far smaller than the frame, and the frame must still count once
    assert fusion.fuse(P, O, FR, N=N, voxel=0.2, min_frames=2, min_weight=0, carve=0, chunk=5) is None
    field = fusion.fuse(P, O, FR, N=N, voxel=0.2, min_frames=1, min_weight=0, carve=0, chunk=5)
    assert field["frames"].max() == 1


def test_pieces_are_summed_as_they_arrive_and_give_the_same_field(monkeypatch):
    """The pieces of a scan hold many times the rows of the field (10.6 GB on a 2.8 million point series): they are
    summed in a few at a time, never all held, and the field is the same."""
    rng = np.random.default_rng(3)
    keys = [np.unique(rng.integers(0, 500, 300)) for _ in range(40)]
    parts = [(k, rng.random((len(k), 9))) for k in keys] + [None]
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    want = np.zeros((len(u), 9))
    np.add.at(want, inv, np.concatenate([p[1] for p in parts[:-1]]))
    held, most = [0], [0]

    def feed():
        for p in parts:
            held[0] += 0 if p is None else len(p[0])
            yield p

    real_unique = np.unique

    def unique(k, **kw):
        out = real_unique(k, **kw)
        most[0] = max(most[0], len(k)); held[0] = len(out[0])
        return out

    monkeypatch.setattr(fusion, "FOLD_ROWS", 1000)
    monkeypatch.setattr(fusion.np, "unique", unique)
    got_u, got = fusion._fold(feed())
    assert np.array_equal(got_u, u) and np.allclose(got, want)
    assert most[0] < 0.4 * sum(map(len, keys))                    # never all the rows at once
    assert fusion._fold(iter([None])) == (None, None)


def test_threads_run_only_a_few_pieces_ahead_of_the_summing():
    from concurrent.futures import ThreadPoolExecutor
    started = []

    def work(j):
        started.append(j); return j

    with ThreadPoolExecutor(2) as pool:
        it = fusion._ahead(pool, work, range(50), 4)
        assert next(it) == 0
        import time; time.sleep(0.1)
        assert len(started) <= 5
        assert list(it) == list(range(1, 50))
