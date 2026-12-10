# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from scandalous.scanning.live_shade import BASE, KEY, normals, shade


def test_normals_of_a_plane_and_a_sphere():
    r = np.random.default_rng(0)
    plane = np.c_[r.uniform(0, 20, (2000, 2)), np.zeros(2000)]
    assert np.all(np.abs(normals(plane[:50], plane)[:, 2]) > 0.99)
    d = r.normal(size=(4000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    S = 10 * d
    n = normals(S[:100], S)
    assert np.all(np.abs(np.einsum("ij,ij->i", n, d[:100])) > 0.98)


def test_a_surface_facing_the_light_is_brighter_and_lit_on_the_scanned_side():
    up, side = shade(np.array([KEY])), shade(np.array([[KEY[1], -KEY[0], 0.0]]))
    assert up[0, :3].sum() > side[0, :3].sum()
    P = np.zeros((1, 3))
    lit = shade(np.array([[0.0, 0.0, -1.0]]), towards=np.array([0, 0, 100.0]), P=P)   # normal flipped to the scanner
    assert np.allclose(lit, shade(np.array([[0.0, 0.0, 1.0]])))


def test_colours_are_light_blue_and_opaque():
    c = shade(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    assert c.shape == (2, 4) and np.all(c[:, 3] == 1) and np.all(c[:, 2] >= c[:, 0])
    assert BASE[2] > BASE[0]
