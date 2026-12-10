# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import cv2
import numpy as np
import pytest

from scandalous_plugins.drivers.einscan_hx.laser import SIZE
from scandalous_plugins.drivers.einscan_hx.structured import SpeckleReconstructor


@pytest.fixture(scope="module")
def recon():
    return SpeckleReconstructor()


def _rays(cam):
    """Unit view rays (left-camera frame) of every pixel of a calibrated camera, distortion included."""
    xy = np.stack(np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1])), -1).reshape(-1, 1, 2).astype(np.float32)
    u = cv2.undistortPoints(xy, cam.K, cam.dist).reshape(-1, 2)
    d = np.c_[u, np.ones(len(u))]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _scene(origin, d, plane, sphere):
    """Distance along each ray to the first hit of a plane (n, h: n.X = h) and a sphere (c, r); inf for none."""
    n, hgt = plane
    den = d @ n
    t = np.where(np.abs(den) > 1e-9, (hgt - origin @ n) / np.where(np.abs(den) > 1e-9, den, 1), np.inf)
    t = np.where(t > 0, t, np.inf)
    if sphere is not None:
        c, r = sphere
        oc = origin - c
        b = d @ oc
        disc = b * b - (oc @ oc - r * r)
        ts = -b - np.sqrt(np.maximum(disc, 0))
        t = np.where((disc > 0) & (ts > 0) & (ts < t), ts, t)
    return t


def _render(rig, plane, sphere=None, texture=True, seed=0):
    """Left/right images of the scene lit by a speckle projector midway between the cameras."""
    rng = np.random.default_rng(seed)
    pat = (rng.random((700, 900)) < 0.3).astype(np.float32)
    pat = cv2.GaussianBlur(pat, (0, 0), 1.2)
    pat /= pat.max()
    Rr = rig.R.R @ rig.L.R.T
    tr = rig.R.T - Rr @ rig.L.T
    right_origin = -Rr.T @ tr
    proj = right_origin / 2
    imgs = []
    for cam, origin, rot in ((rig.L, np.zeros(3), np.eye(3)), (rig.R, right_origin, Rr.T)):
        d = _rays(cam) @ rot.T
        t = _scene(origin, d, plane, sphere)
        X = origin + d * np.where(np.isfinite(t), t, 0)[:, None]
        q = X - proj
        u = 900 * q[:, 0] / q[:, 2] + 450
        v = 900 * q[:, 1] / q[:, 2] + 350
        val = cv2.remap(pat, u.reshape(SIZE[1], SIZE[0]).astype(np.float32),
                        v.reshape(SIZE[1], SIZE[0]).astype(np.float32), cv2.INTER_LINEAR) if texture else 0.5
        img = 30 + 180 * np.asarray(val).reshape(SIZE[1], SIZE[0]) if texture else np.full((SIZE[1], SIZE[0]), 120.0)
        img = img + rng.normal(0, 2, img.shape)
        img[~np.isfinite(t).reshape(SIZE[1], SIZE[0])] = 0
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    left, right = imgs
    return left, right[::-1, ::-1].copy()             # as the HX sends them: slot B is the right camera upside down


def test_flat_wall_is_flat_and_at_the_right_depth(recon):
    n = np.array([0.15, -0.1, 1.0]); n /= np.linalg.norm(n)
    mono = _render(recon.rig, (n, 460.0))
    P, info = recon(mono)
    assert info["points"] > 20_000, info
    res = P @ n - 460.0
    assert abs(np.median(res)) < 0.1
    assert np.sqrt(np.mean(res ** 2)) < 0.15
    assert np.mean(np.abs(res) > 1.0) < 0.002          # next to no mismatches


def test_sphere_on_a_wall_keeps_its_radius(recon):
    n = np.array([0.0, 0.0, 1.0])
    c, r = np.array([30.0, 10.0, 470.0]), 25.0
    P, info = recon(_render(recon.rig, (n, 500.0), (c, r)))
    on = np.abs(np.linalg.norm(P - c, axis=1) - r) < 3.0
    assert on.sum() > 500                         # ~1,000 samples fall on it at 1.4 mm spacing
    res = np.linalg.norm(P[on] - c, axis=1) - r     # only a cap is seen, so measure against the true sphere
    assert abs(res.mean()) < 0.1 and np.sqrt(np.mean(res ** 2)) < 0.25
    wall = np.abs(P[:, 2] - 500.0) < 3.0
    assert wall.sum() > 10_000
    stray = ~on & ~wall
    assert stray.mean() < 0.005


def test_no_texture_gives_no_points(recon):
    P, info = recon(_render(recon.rig, (np.array([0.0, 0.0, 1.0]), 460.0), texture=False))
    assert len(P) == 0


def test_outside_the_working_range_gives_no_points(recon):
    P, _ = recon(_render(recon.rig, (np.array([0.0, 0.0, 1.0]), 800.0)))
    assert len(P) < 0.01 * 40_000                     # a few chance matches; the in-range wall gives ~40,000
    assert ((P[:, 2] > 300) & (P[:, 2] < 680)).all()    # the band is in rectified depth, a little off camera z


def test_handheld_session_takes_the_speckle_reconstructor(recon, monkeypatch):
    from scandalous.scanning import scan
    n = np.array([0.0, 0.0, 1.0])
    mono = _render(recon.rig, (n, 460.0))
    S = scan.HandheldSession(recon=recon)
    monkeypatch.setattr(scan, "triangulate", lambda rig, l, r: np.array([[0, 0, 460.0]] * 6) / scan.SCALE)
    monkeypatch.setattr(S.map, "update", lambda M: (True, np.eye(3), np.zeros(3), 6, 0.05))
    W, info = S.process(mono, 0)
    assert info["points"] == len(W) > 20_000
    assert abs(np.median(W[:, 2]) - 460.0 * scan.SCALE) < 0.5


def test_a_steeply_turned_wall_stays_sharp(recon):
    # a fixed window spans ~3 px of disparity on a face turned like this, and parabola peaks lock to whole pixels:
    # without the tilted-window refinement the RMS is ~0.23 mm
    n = np.array([0.5, -0.1, 1.0]); n /= np.linalg.norm(n)
    P, _ = recon(_render(recon.rig, (n, 460.0)))
    res = P @ n - 460.0
    assert len(P) > 20_000 and np.sqrt(np.mean(res ** 2)) < 0.1


def test_slopes_next_to_gaps_come_from_the_valid_neighbours():
    from scandalous_plugins.drivers.einscan_hx.structured import _slope
    G = np.array([[np.nan, -200.0, -199.0, -198.0, np.nan, np.nan]])
    assert np.allclose(_slope(G, 1), [[0.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    assert np.allclose(_slope(G, 0), 0.0)


def test_a_flat_window_does_not_stop_the_frame(recon):
    # scale bar replay, 2026-11-23: a saturated right window next to an edge (flat values, a gradient at its border)
    # made one sample's 3x3 system singular (~1e14) and np.linalg.solve raised for the whole frame
    rng = np.random.default_rng(1)
    L = rng.integers(0, 255, (SIZE[1], SIZE[0])).astype(np.uint8)
    R = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
    R[:, 700:] = 0
    xs, ys = np.array([600, 300]), np.array([500, 500])
    d, c = recon.tilted(L, R, xs, ys, np.array([-95.0, -100.0]), np.zeros(2), np.zeros(2))
    assert np.isnan(d[0])
