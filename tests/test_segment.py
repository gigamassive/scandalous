# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for scandalous.geometry.segment and scandalous.agent.render.render_regions. Synthetic data only."""
import io

import numpy as np
from PIL import Image

from scandalous.geometry.segment import segment, segment_full, box_crop, radius_crop, _adaptive_params, _crease_regions
from scandalous.agent.render import render_regions


# ---- synthetic scene builders ------------------------------------------

def _rng(seed=0):
    return np.random.default_rng(seed)


def plane_points(n, centre=(0, 0, 0), normal=(0, 0, 1), size=200.0, noise=0.1, rng=None):
    """n points on a flat plane with small Gaussian noise along the normal."""
    if rng is None:
        rng = _rng()
    c = np.asarray(centre, float)
    n_vec = np.asarray(normal, float)
    n_vec = n_vec / np.linalg.norm(n_vec)
    e1 = np.cross(n_vec, [1, 0, 0] if abs(n_vec[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_vec, e1)
    uv = rng.uniform(-size / 2, size / 2, (n, 2))
    nz = rng.normal(0, noise, n)
    return (c + uv[:, 0:1] * e1 + uv[:, 1:2] * e2 + nz[:, None] * n_vec).astype(np.float32)


def box_surface_points(n, lo=(0, 0, 0), hi=(40, 40, 40), rng=None):
    """Points sampled uniformly on the surface of an axis-aligned box."""
    if rng is None:
        rng = _rng()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    sizes = hi - lo
    face_areas = np.array([sizes[1] * sizes[2], sizes[1] * sizes[2],
                           sizes[0] * sizes[2], sizes[0] * sizes[2],
                           sizes[0] * sizes[1], sizes[0] * sizes[1]])
    face_areas /= face_areas.sum()
    counts = rng.multinomial(n, face_areas)
    pts = []
    axes = [(0, 1, 2), (0, 1, 2), (1, 0, 2), (1, 0, 2), (2, 0, 1), (2, 0, 1)]
    sides = [0, 1, 0, 1, 0, 1]
    for (ax0, ax1, ax2), side, cnt in zip(axes, sides, counts):
        u = rng.uniform(lo[ax1], hi[ax1], cnt)
        v = rng.uniform(lo[ax2], hi[ax2], cnt)
        w = np.full(cnt, lo[ax0] if side == 0 else hi[ax0])
        p = np.empty((cnt, 3))
        p[:, ax0] = w; p[:, ax1] = u; p[:, ax2] = v
        pts.append(p)
    return np.vstack(pts).astype(np.float32)


def sphere_cap_points(n, r=30.0, centre=(0, 0, 0), z_above=0.0, rng=None):
    """Points on the upper cap of a sphere (z > z_above)."""
    if rng is None:
        rng = _rng()
    c = np.asarray(centre, float)
    pts = []
    total = 0
    while total < n:
        batch = rng.normal(0, 1, (n * 4, 3))
        batch /= np.linalg.norm(batch, axis=1, keepdims=True)
        batch = c + r * batch
        batch = batch[batch[:, 2] > z_above]
        pts.append(batch)
        total += len(batch)
    return np.vstack(pts)[:n].astype(np.float32)


# ---- tests --------------------------------------------------------------

def test_box_on_plane_separate_labels():
    """A box standing on a large plane -> plane and box are separate labels (not all one label)."""
    rng = _rng(1)
    # large ground plane
    ground = plane_points(5000, centre=(0, 0, 0), normal=(0, 0, 1), size=200, noise=0.05, rng=rng)
    # box sitting ~5 mm above the plane
    box = box_surface_points(3000, lo=(-20, -20, 5), hi=(20, 20, 45), rng=rng)
    P = np.vstack([ground, box])
    scan = {"points": P}

    labels, regions = segment(scan)
    assert labels.shape == (len(P),)
    assert labels.dtype == np.int32

    # labels 0 means noise — should be very few
    n_labelled = (labels > 0).sum()
    assert n_labelled > 0.9 * len(P), "most points should be labelled"

    # there should be at least 2 non-zero labels (ground plane + box)
    unique_nonzero = np.unique(labels[labels > 0])
    assert len(unique_nonzero) >= 2, f"expected >= 2 labels, got {unique_nonzero}"

    # the ground plane should be detected as a plane region
    plane_kinds = [r["kind"] for r in regions]
    assert "plane" in plane_kinds, f"no plane region found; kinds: {plane_kinds}"

    # region summaries are well-formed
    for r in regions:
        assert r["label"] > 0
        assert r["kind"] in ("plane", "surface", "clump")
        assert r["point_count"] > 0
        assert len(r["centroid"]) == 3
        assert len(r["bbox_size"]) == 3
        if r["kind"] == "plane":
            assert "plane_point" in r
            assert "plane_normal" in r
            assert "plane_rms" in r
            assert len(r["plane_point"]) == 3
            assert len(r["plane_normal"]) == 3
            assert r["plane_rms"] >= 0


def test_two_separate_boxes_two_labels():
    """Two separate boxes far apart -> at least two distinct labels."""
    rng = _rng(2)
    box1 = box_surface_points(2000, lo=(0, 0, 0), hi=(30, 30, 30), rng=rng)
    box2 = box_surface_points(2000, lo=(200, 0, 0), hi=(230, 30, 30), rng=rng)
    P = np.vstack([box1, box2])
    labels, regions = segment({"points": P})
    unique_nonzero = np.unique(labels[labels > 0])
    assert len(unique_nonzero) >= 2, f"expected >= 2 labels for two separate boxes, got {unique_nonzero}"


def test_tiny_scattered_points_are_clump_or_zero():
    """A handful of scattered points (< 500) far from each other -> clump or 0 label."""
    # 50 points on a 10x5x1 coarse grid, 10 mm apart — far enough to be disconnected at 2 mm voxel
    gx, gy = np.meshgrid(np.arange(10) * 10.0, np.arange(5) * 10.0)
    P = np.c_[gx.ravel(), gy.ravel(), np.zeros(50)].astype(np.float32)  # all in z=0 plane, 10 mm apart
    labels, regions = segment({"points": P})
    # all should be labelled 0 or clump
    for r in regions:
        assert r["kind"] == "clump", f"expected clump for tiny scatter, got {r['kind']}"


def test_sphere_cap_on_plane():
    """A sphere cap sitting on a plane: plane should be detected as a plane region, cap as surface."""
    rng = _rng(4)
    ground = plane_points(4000, centre=(0, 0, 0), normal=(0, 0, 1), size=150, noise=0.05, rng=rng)
    cap = sphere_cap_points(2000, r=25.0, centre=(0, 0, 0), z_above=1.0, rng=rng)
    P = np.vstack([ground, cap])
    labels, regions = segment({"points": P})

    unique_nonzero = np.unique(labels[labels > 0])
    assert len(unique_nonzero) >= 2

    plane_kinds = [r["kind"] for r in regions]
    assert "plane" in plane_kinds


def test_determinism():
    """Calling segment twice on the same data gives identical results."""
    rng = _rng(5)
    ground = plane_points(3000, rng=rng)
    box = box_surface_points(2000, lo=(-15, -15, 5), hi=(15, 15, 35), rng=rng)
    P = np.vstack([ground, box])
    scan = {"points": P}

    labels1, regions1 = segment(scan)
    labels2, regions2 = segment(scan)

    assert np.array_equal(labels1, labels2), "labels differ between runs"
    assert len(regions1) == len(regions2)
    for r1, r2 in zip(regions1, regions2):
        assert r1["label"] == r2["label"]
        assert r1["kind"] == r2["kind"]
        assert r1["point_count"] == r2["point_count"]


def test_labels_sorted_largest_first():
    """Label 1 must be the largest region."""
    rng = _rng(6)
    # big plane + tiny box
    big = plane_points(5000, size=200, rng=rng)
    small = box_surface_points(300, lo=(0, 0, 5), hi=(10, 10, 15), rng=rng)
    P = np.vstack([big, small])
    labels, regions = segment({"points": P})
    if len(regions) >= 2:
        assert regions[0]["point_count"] >= regions[1]["point_count"], "regions not sorted by size"


def test_render_regions_returns_valid_rgb_pngs():
    """render_regions returns a dict of valid PNG bytes for each requested view."""
    rng = _rng(7)
    ground = plane_points(3000, rng=rng)
    box = box_surface_points(1500, lo=(-10, -10, 5), hi=(10, 10, 25), rng=rng)
    P = np.vstack([ground, box])
    scan = {"points": P}
    labels, _ = segment(scan)

    views = ["top", "front"]
    pngs = render_regions(scan, labels, views=views, size=128)

    assert set(pngs.keys()) == set(views), f"unexpected views: {set(pngs.keys())}"
    for view, png_bytes in pngs.items():
        assert isinstance(png_bytes, bytes)
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", f"{view} not a PNG"
        img = np.asarray(Image.open(io.BytesIO(png_bytes)))
        assert img.shape == (128, 128, 3), f"{view} wrong shape: {img.shape}"


def test_render_regions_more_than_two_colours():
    """The rendered image must contain more than two distinct colours (not just background + one colour)."""
    rng = _rng(8)
    ground = plane_points(4000, size=200, rng=rng)
    box = box_surface_points(2000, lo=(-15, -15, 5), hi=(15, 15, 35), rng=rng)
    P = np.vstack([ground, box])
    scan = {"points": P}
    labels, _ = segment(scan)

    pngs = render_regions(scan, labels, views=["top"], size=256)
    img = np.asarray(Image.open(io.BytesIO(pngs["top"])))

    # Count distinct RGB triples
    flat = img.reshape(-1, 3)
    unique_colours = np.unique(flat, axis=0)
    assert len(unique_colours) > 2, f"only {len(unique_colours)} colours in render, expected > 2"


def test_render_regions_default_views():
    """render_regions with no views argument uses the four default views."""
    rng = _rng(9)
    P = plane_points(2000, rng=rng)
    labels = np.ones(len(P), dtype=np.int32)
    pngs = render_regions({"points": P}, labels)
    assert set(pngs.keys()) == {"top", "front", "side", "iso"}


def test_empty_scan():
    """segment on an empty scan returns empty results without crashing."""
    P = np.zeros((0, 3), np.float32)
    labels, regions = segment({"points": P})
    assert len(labels) == 0
    assert regions == []


# ---- helpers for new scale/crease/hierarchy tests ----------------------

def _cylinder_points(n, radius, height, centre=(0, 0, 0), rng=None):
    """Sample n points on the lateral surface of a cylinder."""
    if rng is None:
        rng = _rng()
    c = np.asarray(centre, float)
    theta = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0, height, n)
    pts = np.c_[radius * np.cos(theta), radius * np.sin(theta), z]
    return (pts + c).astype(np.float32)


def _u_handle_points(n, body_radius, height, rng=None):
    """Sample n points on a U-shaped handle attached to a cylinder.

    The handle is a rectangular-section U-bridge on the +x side.
    Returns points that physically touch the cylinder surface so they
    end up in the same connected component.
    """
    if rng is None:
        rng = _rng()
    # horizontal arms: two segments running radially outward
    arm_len = body_radius * 1.5
    arm_pts = int(n * 0.4)
    bridge_pts = n - 2 * arm_pts
    # bottom arm (z ≈ height * 0.2)
    t1 = rng.uniform(0, arm_len, arm_pts)
    bot = np.c_[body_radius + t1, rng.normal(0, 0.5, arm_pts), np.full(arm_pts, height * 0.2)]
    # top arm (z ≈ height * 0.8)
    t2 = rng.uniform(0, arm_len, arm_pts)
    top = np.c_[body_radius + t2, rng.normal(0, 0.5, arm_pts), np.full(arm_pts, height * 0.8)]
    # vertical bridge at x = body_radius + arm_len
    t3 = rng.uniform(height * 0.2, height * 0.8, bridge_pts)
    bridge = np.c_[np.full(bridge_pts, body_radius + arm_len),
                   rng.normal(0, 0.5, bridge_pts), t3]
    return np.vstack([bot, top, bridge]).astype(np.float32)


def _bent_cylinder_points(n, r=8.0, length=40.0, rng=None):
    """Two cylinder sections meeting at 90°, which makes a concave crease at the bend.

    Section 1 has its axis along Z (z in [0, length]), section 2 along X (x in [0, length]). They share the corner
    neighbourhood at (0, 0, 0), so they form one connected component. Neither is planar, so segment() classifies the
    whole shape as 'surface' rather than 'plane'. The normals of the two sections diverge by ~90° at the junction,
    which crease splitting detects.
    """
    if rng is None:
        rng = _rng()
    n_each = n // 2
    theta1 = rng.uniform(0, 2 * np.pi, n_each)
    z1 = rng.uniform(0.0, length, n_each)
    sec1 = np.c_[r * np.cos(theta1), r * np.sin(theta1), z1]

    theta2 = rng.uniform(0, 2 * np.pi, n_each)
    x2 = rng.uniform(0.0, length, n_each)
    sec2 = np.c_[x2, r * np.cos(theta2), r * np.sin(theta2)]

    return np.vstack([sec1, sec2]).astype(np.float32)


# ---- scale tests -------------------------------------------------------

def test_adaptive_scale_3cm_mug_with_handle():
    """3 cm scale: mug body + handle are both detected as labelled regions."""
    rng = _rng(20)
    # mug body: cylinder r=15 mm, h=30 mm → ~3 cm scale
    body = _cylinder_points(1500, radius=15.0, height=30.0, rng=rng)
    handle = _u_handle_points(600, body_radius=15.0, height=30.0, rng=rng)
    P = np.vstack([body, handle])
    result = segment_full({"points": P}, split_surfaces=False)

    assert result.labels.shape == (len(P),)
    assert result.labels.dtype == np.int32
    n_labelled = (result.labels > 0).sum()
    assert n_labelled > 0.8 * len(P), "most points should be labelled at 3 cm"
    assert len(result.regions) >= 1


def test_adaptive_scale_30cm_knob_on_panel():
    """30 cm scale: flat panel + cylindrical knob both detected."""
    rng = _rng(21)
    # flat panel 300 × 300 mm
    panel = plane_points(3000, centre=(0, 0, 0), normal=(0, 0, 1),
                         size=300.0, noise=0.5, rng=rng)
    # knob: cylinder r=15 mm, h=25 mm sitting on the panel
    knob = _cylinder_points(600, radius=15.0, height=25.0,
                             centre=(50.0, 50.0, 0.0), rng=rng)
    P = np.vstack([panel, knob])
    result = segment_full({"points": P}, split_surfaces=False)

    assert result.labels.shape == (len(P),)
    n_labelled = (result.labels > 0).sum()
    assert n_labelled > 0.8 * len(P), "most points should be labelled at 30 cm"
    # panel should produce at least one plane region
    kinds = [r["kind"] for r in result.regions]
    assert "plane" in kinds, f"no plane found at 30 cm scale; kinds={kinds}"


def test_adaptive_scale_2m_box_on_table():
    """2 m scale: large table plane + box on top both detected."""
    rng = _rng(22)
    # table: 2000 × 1000 mm plane
    table = plane_points(4000, centre=(0, 0, 0), normal=(0, 0, 1),
                         size=1500.0, noise=2.0, rng=rng)
    # box 200 × 200 × 200 mm sitting 10 mm above the table
    box = box_surface_points(1500, lo=(-100, -100, 10), hi=(100, 100, 210), rng=rng)
    P = np.vstack([table, box])
    result = segment_full({"points": P}, split_surfaces=False)

    assert result.labels.shape == (len(P),)
    n_labelled = (result.labels > 0).sum()
    assert n_labelled > 0.8 * len(P), "most points should be labelled at 2 m"
    unique_nonzero = np.unique(result.labels[result.labels > 0])
    assert len(unique_nonzero) >= 2, "table and box should be distinct labels at 2 m"
    kinds = [r["kind"] for r in result.regions]
    assert "plane" in kinds, f"table plane not detected at 2 m; kinds={kinds}"


def test_adaptive_params_scale_invariance():
    """_adaptive_params must produce consistent relative thresholds at 3 cm and 2 m."""
    rng = _rng(30)
    # 3 cm object: points in a ~30 mm cube
    P_small = rng.uniform(0, 30, (1000, 3)).astype(np.float32)
    # 2 m object: same relative density, 100× larger
    P_large = (P_small * (2000.0 / 30.0)).astype(np.float32)

    ap_small = _adaptive_params(P_small)
    ap_large = _adaptive_params(P_large)

    # voxel/extent ratio should be similar (within 10×)
    ratio_small = ap_small["voxel"] / ap_small["extent"]
    ratio_large = ap_large["voxel"] / ap_large["extent"]
    assert ratio_large / ratio_small < 10.0, (
        f"voxel/extent ratio inconsistent: small={ratio_small:.4f}, large={ratio_large:.4f}")


# ---- crease / hierarchy tests ------------------------------------------

def test_crease_regions_explicit_normals():
    """_crease_regions splits two adjacent point clusters with clearly divergent normals.

    Left half (x < 0) has normals (0, 0, 1); right half (x > 0) has normals (0, 1, 0).
    The dot product of cross-boundary normals is 0, which is below cos(60°) = 0.5,
    so every cross-boundary edge is blocked and the two halves become separate regions.
    """
    rng = _rng(40)
    n = 500
    x = rng.uniform(-8.0, 8.0, n)
    y = rng.uniform(-8.0, 8.0, n)
    pts = np.c_[x, y, np.zeros(n)]
    left = x < 0
    normals = np.where(left[:, None],
                       np.array([[0., 0., 1.]]),
                       np.array([[0., 1., 0.]])).astype(np.float64)

    sub = _crease_regions(pts, normals, search_radius=3.0, crease_angle_deg=60.0)
    n_sub = int(sub.max()) + 1
    assert n_sub >= 2, f"expected >=2 sub-regions from explicit normals, got {n_sub}"


def test_hierarchy_parent_children():
    """Piece-level hierarchy: each region has a piece parent; parent's children include it."""
    rng = _rng(50)
    ground = plane_points(3000, size=200.0, rng=rng)
    box = box_surface_points(1500, lo=(-15, -15, 5), hi=(15, 15, 35), rng=rng)
    P = np.vstack([ground, box])
    result = segment_full({"points": P}, split_surfaces=False)

    for r in result.regions:
        if r["kind"] == "piece":
            continue  # pieces are roots, no parent
        lbl = r["label"]
        par = result.parent(lbl)
        assert par is not None, f"region {lbl} (kind={r['kind']}) has no parent"
        ch = result.children(par)
        assert lbl in ch, f"region {lbl} not in parent {par}'s children: {ch}"


def test_split_then_merge_round_trip():
    """split() followed by merge() of the new children restores single-label coverage."""
    rng = _rng(60)
    P = _bent_cylinder_points(1500, r=8.0, length=40.0, rng=rng)
    result = segment_full({"points": P}, split_surfaces=False)

    surface_labels = [r["label"] for r in result.regions
                      if r["kind"] in ("surface", "clump")]
    assert surface_labels

    lbl = surface_labels[0]
    pts_before = int((result.labels == lbl).sum())
    children = result.split(lbl, crease_angle_deg=60.0)

    if len(children) >= 2:
        # all points now carry a child label
        child_pts = sum((result.labels == c).sum() for c in children)
        assert child_pts == pts_before, (
            f"split lost points: before={pts_before}, after={child_pts}")

        # merge back — point coverage should be restored under the first child's label
        merged = result.merge(children)
        pts_after = int((result.labels == merged).sum())
        assert pts_after == pts_before, (
            f"merge did not restore coverage: before={pts_before}, after={pts_after}")


def test_segment_full_returns_segment_result():
    """segment_full returns a SegmentResult, not a plain tuple."""
    from scandalous.geometry.segment import SegmentResult
    rng = _rng(70)
    P = plane_points(2000, rng=rng)
    result = segment_full({"points": P})
    assert isinstance(result, SegmentResult)
    assert hasattr(result, "labels")
    assert hasattr(result, "regions")


def test_segment_full_empty_scan():
    """segment_full on an empty scan returns empty SegmentResult."""
    from scandalous.geometry.segment import SegmentResult
    P = np.zeros((0, 3), np.float32)
    result = segment_full({"points": P})
    assert isinstance(result, SegmentResult)
    assert len(result.labels) == 0
    assert result.regions == []


# ---- crop helper tests -------------------------------------------------

def test_box_crop_basic():
    """box_crop selects only points inside the box."""
    P = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [-1, 0, 0]], dtype=float)
    mask = box_crop(P, lo=[0, 0, 0], hi=[1.5, 1.5, 1.5])
    assert mask.dtype == bool
    assert mask.tolist() == [True, True, False, False]


def test_box_crop_inclusive_boundaries():
    """box_crop boundaries are inclusive."""
    P = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
    assert box_crop(P, lo=[0, 0, 0], hi=[1, 1, 1]).all()


def test_radius_crop_basic():
    """radius_crop selects points within the given radius."""
    P = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
    mask = radius_crop(P, center=[0, 0, 0], r=1.5)
    assert mask.tolist() == [True, True, False]


def test_radius_crop_on_scan():
    """radius_crop applied to a synthetic scan reduces the point count."""
    rng = _rng(80)
    P = plane_points(3000, size=200.0, rng=rng)
    mask = radius_crop(P, center=P.mean(0), r=50.0)
    assert 0 < mask.sum() < len(P), "crop should select a subset of points"


def test_box_crop_on_scan():
    """box_crop applied to a synthetic scan reduces the point count."""
    rng = _rng(81)
    P = plane_points(3000, size=200.0, rng=rng)
    lo = P.mean(0) - 20
    hi = P.mean(0) + 20
    mask = box_crop(P, lo=lo, hi=hi)
    assert 0 < mask.sum() < len(P), "box crop should select a subset of points"
