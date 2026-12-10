# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from scandalous.cad import surfaces as cad
from scandalous.cad.freeform import fit_bspline
from scandalous.geometry.mesh import marching_cubes, weld

VOX = 0.4


def _wave(x, y):
    return 10 + 2 * np.sin(2 * np.pi * x / 20) * np.cos(2 * np.pi * y / 16)


def wave_sdf(X):
    """A 40 x 32 block whose top is a wave (like hx_wave_v1, smaller). Negative inside."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    return np.max(np.stack([-x, x - 40, -y, y - 32, -z, (z - _wave(x, y)) / 1.6]), axis=0)


def egg_sdf(X):
    """A 40 x 30 x 4 plate with a half ellipsoid (14 x 9 x 7 mm semi-axes) on top (like hx_egg_v1, smaller)."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    plate = np.max(np.stack([-x, x - 40, -y, y - 30, -z, z - 4]), axis=0)
    q = np.sqrt(((x - 20) / 14) ** 2 + ((y - 15) / 9) ** 2 + ((z - 4) / 7) ** 2)
    egg = np.maximum((q - 1) * 7, -z)
    return np.minimum(plate, egg)


def _mesh(sdf, size):
    lo = np.full(3, -2.0) + 0.0371
    g = [lo[i] + (np.arange(int((n + 4) / VOX)) + 0.5) * VOX for i, n in enumerate(size)]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1)
    V, F = marching_cubes(sdf(G).astype(np.float32), lo, VOX)
    V, F = weld(V, F, tol=1e-4)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def test_bspline_recovers_a_wave_through_reflections():
    r = np.random.default_rng(0)
    x, y = r.uniform(0, 40, (2, 20000))
    X = np.c_[x, y, _wave(x, y)] + r.normal(0, 0.03, (20000, 3))
    gx = 2 * 2 * np.pi / 20 * np.cos(2 * np.pi * x / 20) * np.cos(2 * np.pi * y / 16)
    gy = -2 * 2 * np.pi / 16 * np.sin(2 * np.pi * x / 20) * np.sin(2 * np.pi * y / 16)
    N = np.c_[-gx, -gy, np.ones_like(x)]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    junk = np.c_[r.uniform(0, 40, (1000, 2)), r.uniform(5, 15, 1000)]
    surf, rms, share = fit_bspline(np.vstack([X, junk]), np.vstack([N, np.tile([0, 0, 1.0], (1000, 1))]))
    assert surf.kind == "bspline" and rms < 0.06 and share > 0.9
    q = r.uniform(2, 38, (2, 3000))
    Q = np.c_[q[0], q[1], _wave(*q)]
    assert np.abs(surf.dist(Q)).max() < 0.05
    P = surf.project(Q + [0, 0, 0.7])
    assert np.abs(surf.dist(P)).max() < 1e-6
    assert np.abs(P[:, 2] - _wave(P[:, 0], P[:, 1])).max() < 0.05


def test_a_closed_shape_is_not_a_height_field():
    r = np.random.default_rng(1)
    N = r.normal(size=(5000, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    assert fit_bspline(10 * N, N) is None


def test_the_occ_face_is_the_same_surface():
    from OCP.BRep import BRep_Tool
    from OCP.gp import gp_Pnt
    from scandalous.cad.step import bspline_face
    r = np.random.default_rng(2)
    x, y = r.uniform(0, 40, (2, 5000))
    X = np.c_[x, y, _wave(x, y)]
    N = np.tile([0, 0, 1.0], (5000, 1))
    surf, _, _ = fit_bspline(X, N, min_height_field=0.0)
    g = BRep_Tool.Surface_s(bspline_face(surf))
    (ua, ub), (va, vb) = surf.domain
    p = gp_Pnt()
    for u, v in r.uniform([ua, va], [ub, vb], (50, 2)):
        g.D0(float(u), float(v), p)
        want = surf.o + u * surf.e1 + v * surf.e2 + float(surf.height([u], [v])[0]) * surf.n
        assert np.allclose([p.X(), p.Y(), p.Z()], want, atol=1e-6)


def test_wave_block_becomes_planes_and_one_freeform_top():
    from scandalous.cad.step import build_solid
    V, F = _mesh(wave_sdf, (40, 32, 13))
    model = cad.fit_model(V, F, log=lambda *a: None)
    ff = [r for r in model.regions if r.surface.kind == "bspline"]
    assert len(ff) == 1 and ff[0].rms < 0.05
    assert sum(r.surface.kind == "plane" for r in model.regions) <= 8
    err = np.abs(wave_sdf(model.snapped()))
    assigned = np.unique(model.F[model.labels >= 0])
    assert np.percentile(err[assigned], 90) < 0.08
    solid, check = build_solid(model, log=lambda *a: None, up=(0, 0, 1))
    exact = 40 * 32 * 10                   # the wave averages out over whole periods
    assert check["valid"] and abs(check["volume_mm3"] / exact - 1) < 0.01
    assert check["explained"] > 0.95


def test_egg_dome_is_added_on_its_plate():
    from scandalous.cad.step import build_solid
    V, F = _mesh(egg_sdf, (40, 30, 11))
    model = cad.fit_model(V, F, log=lambda *a: None)
    ff = [r for r in model.regions if r.surface.kind == "bspline"]
    assert ff and max(r.area for r in ff) > 0.5 * (2 * np.pi * 14 * 9)      # most of the dome is one patch
    solid, check = build_solid(model, log=lambda *a: None)
    exact = 40 * 30 * 4 + 2 / 3 * np.pi * 14 * 9 * 7
    assert check["valid"] and abs(check["volume_mm3"] / exact - 1) < 0.02
    assert check["explained"] > 0.9
