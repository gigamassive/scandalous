# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Mesher regressions, on a synthetic dome (r = 30 mm, open at the bottom) seen from outside."""
import numpy as np
import pytest

from scandalous.geometry import mesh as M

R = 30.0


def dome(n=70_000, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 2] = np.abs(d[:, 2])
    return d * (R + rng.normal(0, noise, (n, 1))), d * 400.0


@pytest.fixture(scope="module")
def meshed():
    P, O = dome()
    return M.mesh_points(P, O)


def boundary_edges(F):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return (c == 1).sum()


def outward_fraction(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return (np.einsum("ij,ij->i", fn, V[F].mean(1)) > 0).mean()


def test_no_phantom_skin_behind_the_surface(meshed):
    # the band's default "outside" value used to make a second skin ~1.5 mm under the real one
    V, _ = meshed
    r = np.linalg.norm(V, axis=1)
    assert np.percentile(np.abs(r - R), 99.9) < 0.4


def test_triangles_face_outward(meshed):
    assert outward_fraction(*meshed) > 0.99


def test_unscanned_bottom_stays_open(meshed):
    assert boundary_edges(meshed[1]) > 100


def test_area_matches_the_dome(meshed):
    V, F = meshed
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2
    assert area == pytest.approx(2 * np.pi * R ** 2, rel=0.05)


def test_smoothing_reduces_noise():
    P, O = dome(noise=0.2)
    rough = [np.linalg.norm(M.mesh_points(P, O, smooth=s)[0], axis=1).std() for s in (0, 10)]
    assert rough[1] < 0.9 * rough[0]


def test_taubin_keeps_the_size():
    P, O = dome(30_000)
    V, F = M.mesh_points(P, O, voxel=1.0, smooth=0)
    S = M.taubin(V, F, 10)
    assert np.linalg.norm(S, axis=1).mean() == pytest.approx(np.linalg.norm(V, axis=1).mean(), abs=0.1)


def test_small_pieces_are_dropped():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [6, 5, 5], [5, 6, 5], [6, 6, 5]], float)
    F = np.array([[0, 1, 2], [3, 4, 5], [4, 6, 5]])
    kept, Fk = M.largest_components(V, F, min_faces=2)
    assert len(Fk) == 2 and len(kept) == 4


def test_fill_holes_closes_a_small_loop_with_matching_winding():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3]])                 # tetrahedron missing the face 0-3-2
    V2, F2 = M.fill_holes(V, F)
    assert boundary_edges(F2) == 0 and len(V2) == 5
    e = np.r_[F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]
    assert len(np.unique(e, axis=0)) == len(e)                      # every directed edge once = consistent winding


def test_fill_holes_leaves_big_openings(meshed):
    V, F = meshed
    assert len(M.fill_holes(V, F, max_edges=8)[1]) - len(F) < 0.01 * len(F)
    assert boundary_edges(M.fill_holes(V, F, max_edges=8)[1]) > 100


def test_write_stl(tmp_path, meshed):
    V, F = meshed
    p = tmp_path / "m.stl"
    M.write_stl(p, V, F)
    b = p.read_bytes()
    assert len(b) == 84 + 50 * len(F) and int.from_bytes(b[80:84], "little") == len(F)
    rec = np.frombuffer(b, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], offset=84)
    assert np.allclose(rec["v"], V[F], atol=1e-3)
    assert (np.einsum("ij,ij->i", rec["n"], rec["v"].mean(1)) > 0).mean() > 0.99


def test_write_ply_mesh(tmp_path, meshed):
    V, F = meshed
    p = tmp_path / "m.ply"
    M.write_ply_mesh(p, V, F)
    b = p.read_bytes()
    head = b[:b.index(b"end_header\n") + 11]
    assert f"element vertex {len(V)}".encode() in head and f"element face {len(F)}".encode() in head
    assert len(b) == len(head) + 12 * len(V) + 13 * len(F)


def test_read_ply_round_trips_a_point_cloud(tmp_path):
    P = np.array([[0.0, 0.0, 0.0], [1.0, -2.5, 3.25], [-4.0, 5.0, 6.0]])
    p = tmp_path / "cloud.ply"
    with open(p, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
                b"property float x\nproperty float y\nproperty float z\nend_header\n")
        f.write(np.asarray(P, "<f4").tobytes())
    got = M.read_ply(p)
    assert np.allclose(got, P)


def test_read_stl_round_trips_the_writer(tmp_path, meshed):
    V, F = meshed
    p = tmp_path / "m.stl"
    M.write_stl(p, V, F)
    V2, F2 = M.read_stl(p)
    assert len(F2) == len(F)
    # shared vertices are welded back: the surface is the same
    r = np.linalg.norm(V2, axis=1)
    assert abs(np.median(r) - R) < 0.4


def test_read_stl_rejects_an_empty_file(tmp_path):
    p = tmp_path / "empty.stl"
    p.write_text("solid empty\nendsolid empty\n")
    with pytest.raises(ValueError, match="holds no triangles"):
        M.read_stl(p)


def sphere(n=60_000, r=20.0, noise=0.0, seed=2):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * (r + rng.normal(0, noise, (n, 1))), d


def test_poisson_surface_is_closed_and_accurate():
    P, N = sphere(noise=0.15)
    V, F = M.poisson_surface(P, N, voxel=0.5)
    assert boundary_edges(F) == 0
    assert outward_fraction(V, F) > 0.99
    r = np.linalg.norm(V, axis=1)
    assert abs(np.median(r) - 20.0) < 0.15 and r.std() < 0.1          # noise of 0.15 mm averages out


def test_poisson_drops_stray_blobs():
    P, N = sphere(40_000)
    Q, QN = sphere(300, r=1.0, seed=3)
    V, F = M.poisson_surface(np.vstack([P, Q + 60]), np.vstack([N, QN]), voxel=0.5)
    assert np.linalg.norm(V, axis=1).max() < 21


def test_solid_mesh_closes_an_open_scan():
    P, O = dome(40_000)
    V, F = M.solid_mesh(P, O, voxel=0.75)
    assert boundary_edges(F) == 0
