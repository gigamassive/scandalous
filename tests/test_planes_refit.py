# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The laser planes refitted to this unit's scans (calib/laser/planes_refit.json) and the fit that makes them."""
import json
import os
import shutil

import numpy as np

from scandalous_plugins.drivers.einscan_hx import paths
from scandalous_plugins.drivers.einscan_hx.planes import FACTORY, REFIT, fit_plane, load_factory_fans, load_fans
from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor


def test_fit_plane_finds_the_plane_most_points_lie_on():
    rng = np.random.default_rng(0)
    n = np.array([0.76, 0.49, 0.42]); n /= np.linalg.norm(n)
    u, v = np.linalg.svd(n[None])[2][1:]
    X = rng.uniform(-80, 80, (4000, 1)) * u + rng.uniform(-80, 80, (4000, 1)) * v + n * (160 + rng.normal(0, 0.05, (4000, 1)))
    X[:800] += n * rng.uniform(2, 6, (800, 1))                    # a fifth of the points are off the plane, all to one side
    guess = np.r_[n + [0.02, -0.01, 0.0], -158.0]
    plane, keep = fit_plane(X, guess)
    assert np.degrees(np.arccos(plane[:3] @ n)) < 0.02 and abs(plane[3] + 160) < 0.05
    assert keep[800:].mean() > 0.95 and not keep[:800].any()
    assert fit_plane(X, -guess)[0] @ plane < 0                    # the guess settles the normal's direction


def test_refitted_planes_replace_the_factory_ones_plane_by_plane(tmp_path):
    os.mkdir(tmp_path / "laser")
    shutil.copy(os.path.join(paths.EXAMPLE_CALIB, "laser", FACTORY), tmp_path / "laser" / FACTORY)
    factory = load_factory_fans(paths.EXAMPLE_CALIB)
    for key, fan in load_fans(str(tmp_path)).items():             # no refit file: the factory planes
        assert np.array_equal(fan.P, factory[key].P)
    new = [0.6, 0.0, 0.8, -150.0]
    json.dump({"planes": {"-1": {"2": new}, "1": {}}}, open(tmp_path / "laser" / REFIT, "w"))
    fans = load_fans(str(tmp_path))
    assert np.allclose(fans["-1"].P[2], new)
    assert np.array_equal(np.delete(fans["-1"].P, 2, 0), np.delete(factory["-1"].P, 2, 0))
    assert np.array_equal(fans["1"].P, factory["1"].P)


def test_the_units_refit_is_what_the_reconstructor_pairs_with():
    factory = load_factory_fans(paths.EXAMPLE_CALIB)
    recon = LaserReconstructor(calib=paths.EXAMPLE_CALIB)
    assert set(recon.fans) == set(factory)
    moved = 0
    for key, fan in recon.fans.items():
        assert fan.P.shape == factory[key].P.shape and np.allclose(np.linalg.norm(fan.P[:, :3], axis=1), 1)
        tilt = np.degrees(np.arccos(np.clip((fan.P[:, :3] * factory[key].P[:, :3]).sum(1), -1, 1)))
        assert tilt.max() < 2.0 and np.abs(fan.P[:, 3] - factory[key].P[:, 3]).max() < 5.0     # a correction, not a new fan
        moved += int((tilt > 0.05).sum())
    assert moved >= 10                                            # measured 2026-12-01: every plane is off by 0.09-1.26 degrees
    for key, fan in LaserReconstructor(planes="factory").fans.items():
        assert np.array_equal(fan.P, factory[key].P)
