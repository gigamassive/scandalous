# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The live cloud leaves out points facing away from the view: each point keeps the normal it was lit with."""
# ruff: noqa: F811  (the fixtures are test_app's, imported below)
import time

import numpy as np

from scandalous.scanning import live_shade
from test_app import _start_handheld, _tracked, hxmod, qapp, win  # noqa: F401  (fixtures)


def _wall(win, n=6, per=80, seed=0):
    """Frames of a flat wall at z = 0 (world), seen by a scanner standing at z = +400."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        P = (rng.random((per, 3)) * [60, 60, 0.05]).astype(np.float32)
        win.on_points(P, dict(_tracked(), frame=k * 30 + seed * 1000, scanner=np.array([30.0, 30.0, 400.0])))


def test_lighting_gives_each_point_a_normal_facing_the_scanner_that_saw_it():
    rng = np.random.default_rng(1)
    wall = np.c_[rng.random((400, 2)) * 50, rng.normal(0, 0.01, 400)]
    cols, norms = live_shade.lit([wall[:200], wall[200:]], [np.array([25, 25, 300.0]), np.array([25, 25, -300.0])], wall)
    assert [c.shape for c in cols] == [(200, 4), (200, 4)] and norms[0].dtype == np.float32
    assert (norms[0][:, 2] > 0.9).all() and (norms[1][:, 2] < -0.9).all()      # one side each, as each was seen
    assert np.array_equal(live_shade.light([wall], [np.array([25, 25, 300.0])], wall)[0],
                          live_shade.lit([wall], [np.array([25, 25, 300.0])], wall)[0][0])


def test_the_live_cloud_hands_the_view_its_normals_and_points_not_lit_yet_have_none(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    _wall(win)
    win.draw_cloud()                                        # nothing lit yet: drawn whichever way they face
    assert win.cloud.normal.shape == (len(win.cloud.pos), 3) and not win.cloud.normal.any()
    win.light_due(wait=True)
    win.draw_cloud()
    n = win.cloud.normal
    assert n.shape == (len(win.cloud.pos), 3) and np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)
    towards = win._to_gl(np.array([[30.0, 30.0, 400.0]]))[0] - win.cloud.pos
    assert (np.einsum("ij,ij->i", n, towards) > 0).all()    # in the view's frame, towards where the scanner stood


def test_settled_blocks_and_thinning_keep_the_normals_in_step(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    win.SETTLE_AFTER = 4
    _wall(win, n=8)
    win.light_due(wait=True)
    for C in win.cloud_chunks:
        win.cloud_shading[id(C)][1] = 3
    win.draw_cloud()
    win.draw_cloud()
    assert len(win._old) == 1
    block = win._old[0]
    assert block["item"].normal.shape == (len(block["P"]), 3) and block["item"].normal.any()
    win.max_points = 100
    _wall(win, n=1, seed=1)                                 # over the limit: every chunk is thinned
    v = win.cloud_shading[id(win.cloud_chunks[0])]
    assert len(v[4]) == len(win.cloud_chunks[0]) == len(v[0])


def test_the_switch_under_view_turns_culling_off_and_on_for_every_part_of_the_cloud(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    win.SETTLE_AFTER = 4
    _wall(win, n=8)
    for C in win.cloud_chunks:
        v = win.cloud_shading[id(C)]
        v[0], v[1] = np.full((len(C), 4), 0.5, np.float32), 3
    win.draw_cloud()
    items = [win.cloud] + [b["item"] for b in win._old]
    assert len(items) == 2 and win.cull_box.isChecked() and all(i.cull for i in items)
    win.cull_box.setChecked(False)
    assert not any(i.cull for i in items)
    _wall(win, n=8, seed=1)                                 # a block made while it is off starts off
    for C in win.cloud_chunks:
        v = win.cloud_shading[id(C)]
        v[0], v[1] = np.full((len(C), 4), 0.5, np.float32), 3
    win.draw_cloud()
    assert len(win._old) == 2 and not win._old[1]["item"].cull
    win.cull_box.setChecked(True)
    assert all(b["item"].cull for b in win._old) and win.cloud.cull


def test_points_set_without_normals_are_drawn_whole_and_the_shader_has_both_dialects(hxmod, qapp):
    item = hxmod.CullScatter(pos=np.zeros((4, 3)), normal=np.ones((4, 3)))
    assert item.normal.shape == (4, 3)
    item.setData(pos=np.zeros((2, 3)))                      # a finished scan's cloud, shown in the same item
    assert item.normal is None
    item.setData(color=(1, 1, 1, 1))                        # colour alone leaves the normals be
    item.setData(pos=np.zeros((2, 3)), normal=np.ones((2, 3)))
    item.setData(size=3.0)
    assert item.normal.shape == (2, 3)
    old, new = hxmod.shader_sources("#version 120\n"), hxmod.shader_sources("#version 140\n")
    assert "attribute vec3 a_normal" in old[0] and "gl_FragColor" in old[1] and "varying" in old[1]
    assert "in vec3 a_normal" in new[0] and "out vec4 fragColor" in new[1] and "u_cull" in new[0]


def test_a_machine_whose_gl_will_not_draw_it_gets_the_plain_item(hxmod, qapp, monkeypatch):
    item = hxmod.CullScatter(pos=np.zeros((2, 3)), normal=np.ones((2, 3)))
    plain = []
    monkeypatch.setattr(hxmod.gl.GLScatterPlotItem, "paint", lambda self: plain.append(1))
    monkeypatch.setattr(hxmod.CullScatter, "program", classmethod(lambda cls: 1))
    monkeypatch.setattr(hxmod.CullScatter, "_paint_culled", lambda self, program: 1 / 0)
    monkeypatch.setattr(hxmod.CullScatter, "_cull_failed", False)
    item.paint()
    assert plain == [1] and hxmod.CullScatter._cull_failed
