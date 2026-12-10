# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from scandalous.geometry.mesh import weld
from scandalous.scanning.scan import HandheldSession, board_frame, extend_walls, mesh_scan

BOARD = np.r_[0.0, 0, 0, 0, 0, 1]


def test_board_frame_decodes_the_plane_and_normalises_the_normal():
    board = np.r_[1.0, 2.0, 3.0, 0.0, 0.0, 7.0]
    c, n = board_frame(board)
    assert np.allclose(c, [1.0, 2.0, 3.0])
    assert np.allclose(n, [0.0, 0.0, 1.0]) and np.linalg.norm(n) == 1.0
    # a tilted board keeps its direction
    c2, n2 = board_frame(np.r_[0, 0, 0, 3.0, 4.0, 0.0])
    assert np.allclose(n2, [0.6, 0.8, 0.0])


def box_scan(w=20.0, h=10.0, step=0.4, lowest=1.6, board=True, seed=0):
    """A w x w x h box standing on z = 0, as a scan sees it: the top, and the walls down to `lowest` mm.
    Origins (scanner positions) sit outside each face, so normals come out pointing outward."""
    a = np.arange(-w / 2, w / 2 + 1e-9, step)
    zs = np.arange(lowest, h + 1e-9, step)
    top = np.array([[x, y, h] for x in a for y in a])
    walls = [np.array([[x, s * w / 2, z] for x in a for z in zs]) for s in (-1, 1)]
    walls += [np.array([[s * w / 2, y, z] for y in a for z in zs]) for s in (-1, 1)]
    P = np.vstack([top] + walls)
    O = np.vstack([top + [0, 0, 300]] + [Wl * [30, 30, 1] + [0, 0, 100] for Wl in walls])
    P = P + np.random.default_rng(seed).normal(0, 0.02, P.shape)
    return {"points": P, "origins": O, "frames": np.zeros(len(P), int), "board": BOARD if board else np.zeros(0),
            "setup": np.array("board" if board else "in_place")}


def width_at(V, z, tol=0.15):
    k = np.abs(V[:, 2] - z) < tol
    k &= np.abs(V[:, 1]) < 5
    return np.ptp(V[k, 0])


def test_walls_are_extended_straight_down_to_the_board():
    s = box_scan()
    W, WO = extend_walls(np.asarray(s["points"]), np.asarray(s["origins"]), BOARD)
    assert len(W) and W[:, 2].min() < 0.3
    assert np.abs(np.abs(W[:, :2]).max(1) - 10).max() < 0.3          # still on the walls, nothing on the top face


def test_no_flared_lip_at_the_base():
    V, F = mesh_scan(box_scan(), voxel=0.5, log=lambda m: None)
    assert abs(width_at(V, 0.5) - 20) < 0.5 and abs(width_at(V, 1.0) - 20) < 0.5
    assert abs(width_at(V, 5.0) - 20) < 0.5


def _boundary_edges(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())


def test_in_place_scans_are_saved_as_open_surfaces():
    s = box_scan(board=False, lowest=0.0)
    top_half = s["points"][:, 2] > 5                               # only the top half was scanned
    s = {k: (v[top_half] if k in ("points", "origins", "frames") else v) for k, v in s.items()}
    V, F = weld(*mesh_scan(s, voxel=0.5, log=lambda m: None))
    assert _boundary_edges(F) > 0 and V[:, 2].min() > 3.0


def _session(pts, board_mode=True):
    s = HandheldSession(recon=object(), board_mode=board_mode)
    s.map.pts = np.asarray(pts, float)
    s.scanner_path = [np.array([0, 0, 400.0])]
    return s


def test_board_needs_most_markers_on_one_plane():
    r = np.random.default_rng(0)
    flat = np.c_[r.uniform(-150, 150, (40, 2)), np.zeros(40)]
    assert _session(flat).board() is not None
    scattered = np.vstack([flat[:12], r.uniform(-150, 150, (28, 3))])  # markers stuck around an object, a few coplanar
    s = _session(scattered)
    assert s.board() is None and "in-place" in s.board_note
    assert _session(flat, board_mode=False).board() is None


def test_a_board_is_found_among_markers_on_things_around_it():
    # 2026-11-23: 38-40 markers on the board, 26-60 more on the stand and the background 50-370 mm away; under half the
    # map on one plane, so the scans were saved as in-place: not levelled, nothing cut away
    r = np.random.default_rng(1)
    flat = np.c_[r.uniform(-150, 150, (38, 2)), r.normal(0, 0.2, 38)]
    around = np.c_[r.uniform(-300, 300, (40, 2)), r.choice([-1, 1], 40) * r.uniform(50, 370, 40)]
    s = _session(np.vstack([flat, around]))
    c, n = s.board()
    assert abs(c[2]) < 0.5 and abs(abs(n[2]) - 1) < 1e-3 and s.board_note == ""


def test_mesh_resolution_follows_the_size_of_the_object():
    import numpy as np
    from scandalous.scanning.scan import RESOLUTIONS, auto_resolution
    rng = np.random.default_rng(0)
    names = list(RESOLUTIONS)
    board = np.array([0, 0, 0, 0, 0, 1.0])
    floor = np.c_[rng.uniform(-200, 200, (5000, 2)), np.zeros(5000)]          # the board is not the object

    def scan(size):
        box = rng.uniform(0, 1, (5000, 3)) * [size, size / 2, size / 3] + [0, 0, 5]
        return {"points": np.vstack([floor, box]), "board": board}
    assert auto_resolution(scan(60))[0] == names[0]
    assert auto_resolution(scan(180)) == (names[1], RESOLUTIONS[names[1]])
    assert auto_resolution(scan(400))[0] == names[2]
    assert auto_resolution({"points": rng.uniform(0, 400, (5000, 3))})[0] == names[2]      # in place: everything counts
    assert auto_resolution({"points": np.zeros((0, 3))})[0] == names[2]
