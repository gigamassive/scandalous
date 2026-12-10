# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import struct
import numpy as np

from scandalous_plugins.drivers.einscan_hx.color import (
    ColorCamera, apply_ccm, color_points, demosaic, load_para_ccm, load_para_dark,
    pose_at, vertex_colors,
)
from scandalous.geometry.mesh import write_ply_mesh
from scandalous.scanning.scan import HandheldSession

H, W = 1024, 1280
CAM = ColorCamera(K=np.array([[1000.0, 0, 640], [0, 1000.0, 512], [0, 0, 1]]), dist=np.zeros(5),
                  R=np.eye(3), t=np.zeros(3))
POSES = {0: (np.eye(3), np.zeros(3)), 2: (np.eye(3), np.zeros(3))}     # the color frame (id 1) sits between them


def mosaic(rgb_upright):
    """The raw frame the HX would deliver for an upright RGB image (stored upside down, Bayer GB)."""
    x = np.ascontiguousarray(rgb_upright[::-1, ::-1])
    raw = np.zeros(x.shape[:2], np.uint8)
    raw[0::2, 0::2] = x[0::2, 0::2, 1]          # G   (OpenCV's BayerGB layout, checked against cv2)
    raw[0::2, 1::2] = x[0::2, 1::2, 0]          # R
    raw[1::2, 0::2] = x[1::2, 0::2, 2]          # B
    raw[1::2, 1::2] = x[1::2, 1::2, 1]          # G
    return raw


def halves():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :W // 2] = (200, 30, 30)             # left half red
    img[:, W // 2:] = (30, 30, 200)             # right half blue
    return img


def plane(z=500.0, n=2000, seed=0):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(-150, 150, n), r.uniform(-100, 100, n), np.full(n, z)]


def test_demosaic_turns_the_frame_upright():
    img = halves()
    out = demosaic(mosaic(img))
    assert out.shape == (H, W, 3)
    assert out[512, 200, 0] > 150 and out[512, 200, 2] < 80          # red stays on the left
    assert out[512, 1100, 2] > 150 and out[512, 1100, 0] < 80        # blue stays on the right


def test_pose_is_interpolated_between_tracked_frames():
    poses = {0: (np.eye(3), np.zeros(3)), 4: (np.eye(3), np.array([8.0, 0, 0]))}
    R, t = pose_at(poses, 1)
    assert np.allclose(t, [2, 0, 0]) and np.allclose(R, np.eye(3))
    assert pose_at(poses, 5) is None                                  # nothing tracked after it
    assert pose_at({0: poses[0], 20: poses[4]}, 10) is None           # tracking gap too long


def test_points_take_the_color_they_project_onto():
    P = plane()
    rgb, seen = color_points(P, [(1, mosaic(halves()))], POSES, CAM, balance=False)
    assert seen.all()
    left, right = P[:, 0] < -10, P[:, 0] > 10
    assert (rgb[left, 0] > 150).all() and (rgb[left, 2] < 80).all()
    assert (rgb[right, 2] > 150).all() and (rgb[right, 0] < 80).all()


def test_hidden_points_are_not_colored():
    g = np.mgrid[-150:0:0.5, -100:100:0.5].reshape(2, -1).T
    near = np.c_[g, np.full(len(g), 400.0)]            # a dense wall covering the left half (scan-like spacing)
    far = plane(z=600.0, n=3000, seed=1)
    P = np.vstack([near, far])
    _, seen = color_points(P, [(1, mosaic(halves()))], POSES, CAM, balance=False)
    behind = np.r_[np.zeros(len(near), bool), far[:, 0] < -60]       # well inside the wall's shadow
    assert seen[:len(near)].all()
    assert not seen[behind].any()
    assert seen[len(near):][far[:, 0] > 60].all()


def test_untracked_color_frames_are_skipped():
    _, seen = color_points(plane(), [(9, mosaic(halves()))], POSES, CAM)
    assert not seen.any()


def test_vertex_colors_come_from_the_nearest_colored_points():
    P = np.array([[0.0, 0, 0], [10, 0, 0]])
    rgb = np.array([[255, 0, 0], [0, 0, 255]], np.uint8)
    vc = vertex_colors(np.array([[1.0, 0, 0], [9, 0, 0]]), P, rgb, np.array([True, True]), k=1)
    assert vc.tolist() == [[255, 0, 0], [0, 0, 255]]
    gray = vertex_colors(np.zeros((2, 3)), P, rgb, np.array([False, False]))
    assert (gray == 128).all()


def test_ply_mesh_with_vertex_colors(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float); F = np.array([[0, 1, 2]])
    path = tmp_path / "m.ply"
    write_ply_mesh(str(path), V, F, np.array([[255, 0, 0]] * 3, np.uint8))
    data = path.read_bytes()
    head, body = data.split(b"end_header\n")
    assert b"property uchar red" in head and len(body) == 3 * 15 + 13
    write_ply_mesh(str(path), V, F)
    assert b"red" not in path.read_bytes().split(b"end_header\n")[0]


def _write_para_dark(path, h=H, w=W, value=20):
    """Write a synthetic ParaDark file (uint16 LE, constant value)."""
    arr = np.full((h, w), value, dtype="<u2")
    path.write_bytes(arr.tobytes())


def _write_para_ccm(path, matrix=None):
    """Write a synthetic ParaCCM file (9 float64 LE, identity by default)."""
    if matrix is None:
        matrix = np.eye(3, dtype=np.float64)
    path.write_bytes(struct.pack("<9d", *matrix.ravel()))


def test_load_para_dark_round_trips(tmp_path):
    p = tmp_path / "ParaDark_test"
    _write_para_dark(p, value=42)
    dark = load_para_dark(str(p))
    assert dark.shape == (H, W)
    assert dark.dtype == np.float32
    assert (dark == 42).all()


def test_load_para_dark_missing_raises():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_para_dark("/nonexistent/ParaDark_x")


def test_load_para_dark_wrong_size_raises(tmp_path):
    import pytest
    p = tmp_path / "ParaDark_bad"
    p.write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="size mismatch"):
        load_para_dark(str(p))


def test_load_para_ccm_round_trips(tmp_path):
    p = tmp_path / "ParaCCM_test"
    mat = np.array([[1.1, 0.0, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.05]], dtype=np.float64)
    _write_para_ccm(p, mat)
    out = load_para_ccm(str(p))
    assert out.shape == (3, 3)
    assert np.allclose(out, mat)


def test_load_para_ccm_missing_raises():
    import pytest
    with pytest.raises(FileNotFoundError):
        load_para_ccm("/nonexistent/ParaCCM_x")


def test_demosaic_with_dark_subtracts_before_demosaic():
    """A dark frame with nonzero values should reduce the output brightness."""
    img = halves()
    raw = mosaic(img)
    dark_zero = np.zeros((H, W), np.float32)
    out_nodark = demosaic(raw, dark=dark_zero).astype(float)
    dark_nonzero = np.full((H, W), 20.0, np.float32)
    out_dark = demosaic(raw, dark=dark_nonzero).astype(float)
    # Brighter areas should decrease after dark subtraction
    assert out_dark[512, 200, 0] < out_nodark[512, 200, 0]


def test_apply_ccm_identity_is_passthrough():
    rgb = np.array([[100.0, 50.0, 200.0], [30.0, 60.0, 90.0]])
    out = apply_ccm(rgb, np.eye(3))
    assert np.allclose(out, rgb)


def test_apply_ccm_swaps_channels():
    """A CCM that swaps R and B channels should flip the colors."""
    rgb = np.array([[200.0, 128.0, 50.0]])
    swap = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    out = apply_ccm(rgb, swap)
    assert np.allclose(out, [[50.0, 128.0, 200.0]])


def test_color_points_uses_ccm_instead_of_gray_world():
    """With an identity CCM loaded, points' average color should not be gray-world shifted."""
    P = plane()
    cam_ccm = ColorCamera(
        K=CAM.K, dist=CAM.dist, R=CAM.R, t=CAM.t,
        dark=None, ccm=np.eye(3),
    )
    rgb_ccm, seen_ccm = color_points(P, [(1, mosaic(halves()))], POSES, cam_ccm, balance=False)
    rgb_gw, seen_gw = color_points(P, [(1, mosaic(halves()))], POSES, CAM, balance=False)
    # Both approaches should color the same set of points
    assert seen_ccm.sum() == seen_gw.sum()
    # With identity CCM the channel fractions should still preserve red left / blue right distinction
    left = P[:, 0] < -10
    assert (rgb_ccm[left, 0] > 100).all() and (rgb_ccm[left, 2] < 80).all()


def test_color_points_dark_reduces_brightness():
    """A constant dark frame should reduce the averaged per-point brightness."""
    P = plane()
    cam_dark = ColorCamera(
        K=CAM.K, dist=CAM.dist, R=CAM.R, t=CAM.t,
        dark=np.full((H, W), 30.0, np.float32), ccm=None,
    )
    rgb_dark, _ = color_points(P, [(1, mosaic(halves()))], POSES, cam_dark, balance=False)
    rgb_base, _ = color_points(P, [(1, mosaic(halves()))], POSES, CAM, balance=False)
    assert rgb_dark.astype(float).mean() < rgb_base.astype(float).mean()


def test_from_calib_loads_para_files_when_present(tmp_path, monkeypatch):
    """ColorCamera.from_calib picks up ParaDark_* and ParaCCM_* from the calibration folder."""
    import shutil

    # The example cameras.json stands in for a unit's own
    calib_dir = str(tmp_path)
    example = __import__("scandalous_plugins.drivers.einscan_hx.paths", fromlist=["EXAMPLE_CALIB"]).EXAMPLE_CALIB
    shutil.copy(f"{example}/cameras.json", str(tmp_path / "cameras.json"))

    # Write synthetic vendor files
    _write_para_dark(tmp_path / "ParaDark_color", value=5)
    _write_para_ccm(tmp_path / "ParaCCM_color")

    cam = ColorCamera.from_calib(calib_dir)
    assert cam.dark is not None and cam.dark.shape == (H, W)
    assert cam.ccm is not None and cam.ccm.shape == (3, 3)


def test_from_calib_dark_ccm_none_when_absent(tmp_path):
    """ColorCamera.from_calib sets dark=None, ccm=None when vendor files are absent."""
    import shutil
    example = __import__("scandalous_plugins.drivers.einscan_hx.paths", fromlist=["EXAMPLE_CALIB"]).EXAMPLE_CALIB
    shutil.copy(f"{example}/cameras.json", str(tmp_path / "cameras.json"))

    cam = ColorCamera.from_calib(str(tmp_path))
    assert cam.dark is None
    assert cam.ccm is None


def test_session_keeps_color_frames_and_thins_them_when_full(monkeypatch):
    s = HandheldSession.__new__(HandheldSession)
    s.color_frames = []
    monkeypatch.setattr(HandheldSession, "MAX_COLOR_FRAMES", 10)
    for i in range(11):
        s.add_color(np.zeros((4, 4), np.uint8), i)
    assert len(s.color_frames) == 6 and s.color_frames[0][0] == 0
