# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A live cloud over the view's limit is thinned evenly: a larger cell, one point each, and later frames the same."""
# ruff: noqa: F811  (the fixtures are test_app's, imported below)
import time

import numpy as np

from scandalous.scanning.live_support import LiveSupport
from test_app import _start_handheld, _tracked, hxmod, qapp, win  # noqa: F401  (fixtures)


def _cells(P, cell):
    return np.unique(np.floor(np.asarray(P, float) / cell).astype(np.int64), axis=0)


def test_coarsen_keeps_one_point_for_each_larger_cell_and_later_frames_follow_it():
    rng = np.random.default_rng(0)
    s = LiveSupport(dot=0.5)
    chunks = []
    for k in range(6):
        P = np.c_[rng.random((4000, 2)) * 40.0, np.zeros(4000)]
        chunks.append(P[s.fresh(P)])
    before = sum(len(C) for C in chunks)
    keeps = s.coarsen(chunks)
    after = [C[k] for C, k in zip(chunks, keeps)]
    G = np.vstack(after)
    assert np.isclose(s.dot, 0.5 * 2 ** 0.5)
    assert len(G) == len(_cells(G, s.dot)) == len(_cells(np.vstack(chunks), s.dot))     # one each, no cell emptied
    assert 0.35 * before < len(G) < 0.75 * before                                       # about half of a surface
    again = np.c_[rng.random((4000, 2)) * 40.0, np.zeros(4000)]
    new = again[s.fresh(again)]
    assert len(np.vstack([G, new])) == len(_cells(np.vstack([G, new]), s.dot))          # still one to a cell
    assert len(new) < 0.2 * len(G)                                                      # ground already drawn adds little
    far = again + [100.0, 0, 0]
    assert s.fresh(far).sum() == len(_cells(far, s.dot))                                # new ground fills at the new cell


def test_coarsen_keeps_the_preferred_point_of_a_cell():
    s = LiveSupport(dot=1.0)
    a = np.array([[0.1, 0.1, 0.0], [5.1, 0.1, 0.0]])
    b = np.array([[0.9, 0.9, 0.0], [5.5, 0.9, 0.0]])       # the same larger cells as a's points
    keeps = s.coarsen([a, b], prefer=[np.array([False, True]), np.array([True, False])])
    assert keeps[0].tolist() == [False, True] and keeps[1].tolist() == [True, False]
    keeps = LiveSupport(dot=1.0).coarsen([a, b])            # no preference: the first drawn
    assert keeps[0].tolist() == [True, True] and keeps[1].tolist() == [False, False]
    assert [k.tolist() for k in LiveSupport().coarsen([np.zeros((0, 3))])] == [[]]


def _sweep(win, n, seed, x=0.0):
    rng = np.random.default_rng(seed)
    for k in range(n):
        P = (np.c_[rng.random((400, 2)) * 30.0, np.zeros(400)] + [x, 0, 0]).astype(np.float32)
        win.on_points(P, dict(_tracked(), frame=seed * 1000 + k * 30, scanner=np.array([15.0, 15.0, 400.0])))


def test_a_live_cloud_over_the_limit_is_thinned_to_a_larger_cell_with_everything_in_step(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    win.SETTLE_AFTER = 4
    win.max_points = 10 ** 9
    _sweep(win, 8, 0)
    win.light_due(wait=True)
    for C in win.cloud_chunks:
        win.cloud_shading[id(C)][1] = 3
    win.draw_cloud()
    win.draw_cloud()
    assert len(win._old) == 1
    dot, n = win.support.dot, win.cloud_n
    win.max_points = n                                      # the next new point takes the cloud over the limit
    _sweep(win, 1, 1, x=40.0)
    assert win.support.dot > dot and win.cloud_n <= 0.7 * n
    G = np.vstack(win.cloud_chunks)
    assert len(G) == win.cloud_n == len(_cells(G, win.support.dot))        # one point to each larger cell
    for C, rows in zip(win.cloud_chunks, win.cloud_rows):
        v = win.cloud_shading[id(C)]
        assert len(rows) == len(C)
        assert v[0] is None or len(v[0]) == len(C)
        assert not isinstance(v[4], np.ndarray) or len(v[4]) == len(C)
        assert np.ndim(v[3]) == 1 or len(v[3]) == len(C)
    assert win._old[0]["P"] is win.cloud_chunks[0] and win._old[0]["dirty"]
    win.max_points = 10 ** 9
    n = win.cloud_n
    _sweep(win, 3, 2)                                       # over ground already drawn: next to nothing new
    assert win.cloud_n - n < 0.2 * n
    G = np.vstack(win.cloud_chunks)
    assert len(G) == len(_cells(G, win.support.dot))
    win.draw_cloud()                                        # and it still draws
    assert win.dots()["size"] == 1.3 * win.support.dot


def test_a_cloud_that_is_not_handheld_still_loses_every_other_point(win):
    win.max_points = 100
    P = np.random.default_rng(0).random((300, 3)).astype(np.float32)
    win.on_points(P, {})
    assert win.support is None and win.cloud_n == 150 and len(win.cloud_chunks[0]) == 150
