# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Markers the object partly hides, and laser centres next to blanked markers (wave scan, 2026-11-23)."""
import cv2
import numpy as np

from scandalous_plugins.drivers.einscan_hx.laser import peaks
from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor, blank_known, blank_markers, project_markers


def _line_image(x=100.0, slope=0.3):
    """A laser line 5 px wide, leaning, on a dark image."""
    img = np.zeros((200, 200), np.float32)
    ys, xs = np.mgrid[:200, :200]
    img += 200 * np.exp(-0.5 * ((xs - (x + slope * (ys - 100))) / 1.6) ** 2)
    return np.clip(img + 10, 0, 255).astype(np.uint8)


def test_centres_cut_by_a_blanked_marker_are_dropped_not_shifted():
    img = _line_image()
    void = np.zeros(img.shape, np.uint8)
    cv2.circle(void, (108, 100), 9, 1, -1)                  # a marker disc that cuts into the line from one side
    cut = img.copy(); cut[void > 0] = 0
    true_x = lambda y: 100 + 0.3 * (y - 100)
    p_old, _ = peaks(cut, 25, min_len=20, contrast=15)
    err_old = np.abs(p_old[:, 0] - true_x(p_old[:, 1]))
    assert err_old.max() > 0.5                              # the blanked half pulls the centroid away
    p_new, _ = peaks(cut, 25, min_len=20, contrast=15, void=void > 0)
    assert 100 < len(p_new) < len(p_old)
    assert np.abs(p_new[:, 0] - true_x(p_new[:, 1])).max() < 0.1


def test_a_marker_fragment_is_blanked_where_the_map_says_a_marker_is():
    img = _line_image(x=40.0)
    cv2.ellipse(img, (150, 100), (9, 9), 0, -60, 60, 255, -1)       # a crescent: a dot half hidden by the object
    cv2.circle(img, (141, 100), 9, 10, -1)
    assert len(blank_markers(img.copy())[0]) and (blank_markers(img.copy())[0] > 200).sum() > 30   # the detector misses it
    void = np.zeros(img.shape, bool)
    out, void = blank_known(img.copy(), void, np.array([[150.0, 100.0]]), np.array([9.0]))
    assert (out[80:120, 135:165] > 100).sum() == 0 and void[100, 155]
    assert (out[:, 30:60] > 100).sum() == (img[:, 30:60] > 100).sum()          # the laser line is untouched


def test_a_laser_line_across_a_hidden_marker_is_left_alone():
    img = _line_image(x=100.0, slope=0.0)                   # the object covers the marker; a line runs over the spot
    before = img.copy()
    out, void = blank_known(img, np.zeros(img.shape, bool), np.array([[100.0, 100.0]]), np.array([9.0]))
    assert np.array_equal(out, before) and not void.any()


def test_markers_project_into_both_images():
    rig = LaserReconstructor().rig
    X = np.array([[0.0, 0.0, 450.0], [30.0, -20.0, 500.0], [0.0, 0.0, -100.0]])    # the last is behind the camera
    (uvl, rl), (uvr, rr) = project_markers(rig, X)
    assert len(uvl) == len(uvr) == 2
    back = cv2.undistortPoints(uvl.reshape(-1, 1, 2).astype(np.float32), rig.L.K, rig.L.dist).reshape(-1, 2)
    assert np.allclose(back, X[:2, :2] / X[:2, 2:], atol=1e-4)
    assert np.allclose(rl, rig.L.K[0, 0] * 3.0 / X[:2, 2]) and (uvl[0, 0] != uvr[0, 0])


def test_the_session_hands_the_map_markers_to_the_laser_step(monkeypatch):
    from scandalous.scanning import scan
    S = scan.HandheldSession(recon=LaserReconstructor())
    world = np.array([[0, 0, 460.0], [40, 0, 460], [0, 40, 460], [40, 40, 465], [80, 10, 455], [10, 80, 470]]) * scan.SCALE
    S.map.pts = world.copy()
    R, t = np.eye(3), np.array([5.0, 0.0, 0.0])
    monkeypatch.setattr(scan, "triangulate", lambda rig, l, r: (world - t) / scan.SCALE)
    monkeypatch.setattr(S.map, "update", lambda M: (True, R, t, 6, 0.05))
    seen = {}
    monkeypatch.setattr(type(S.recon), "__call__", lambda self, mono, known=None: (seen.update(known=known),
                                                                                  (np.zeros((0, 3)), {}))[1])
    mono = (np.zeros((1024, 1280), np.uint8), np.zeros((1024, 1280), np.uint8))
    S.process(mono, 0)
    assert np.allclose(seen["known"], (world - t) / scan.SCALE)          # camera frame, calibration units
