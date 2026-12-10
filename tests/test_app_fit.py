# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D view keeps the whole scan in sight: it zooms out as a large part grows past its edge."""
# ruff: noqa: F811  (the fixtures are test_app's, imported below)
import math

import numpy as np
from PySide6 import QtCore, QtGui

from test_app import _start_handheld, _tracked, hxmod, qapp, win  # noqa: F401  (fixtures)


def _sweep(win, x0, x1, frames=40, per=60, seed=0):
    """Frames of a handheld scan along a part lying from x0 to x1 (mm), 60 mm wide."""
    rng = np.random.default_rng(seed)
    for k in range(frames):
        x = x0 + (x1 - x0) * k / max(frames - 1, 1)
        P = (rng.random((per, 3)) * [20, 60, 10] + [x, -30, 0]).astype(np.float32)
        win.on_points(P, dict(_tracked(), frame=k * 30 + seed * 10_000, scanner=np.array([x, 0.0, 400.0])))


CLOCK = [5e9]        # a clock ahead of the real one, moved on by hand


def _begin(win):
    """A handheld scan under way, with its board found and its first frames drawn and centred."""
    import time
    _start_handheld(win)
    win.board_xf, win.last_board = (np.zeros(3), np.eye(3)), time.time() + 1e6
    win.unconfirmed_box.setChecked(True)
    _sweep(win, -40, 40)
    win.draw_cloud()
    assert win.cloud_centered == "board" and win.view3d.opts["distance"] == 450


def _settle(win, n=40):
    for _ in range(n):                                      # the view glides: each check goes part of the way
        CLOCK[0] += 1.0
        win.fit_view(now=CLOCK[0])


def _in_sight(win):
    centre, radius = win.scan_ball()
    c = win.view3d.opts["center"]
    off = float(np.linalg.norm(centre - [c.x(), c.y(), c.z()]))
    return win.view3d.opts["distance"] >= (off + radius) / math.sin(math.radians(win.view3d.opts["fov"]) / 2)


def test_the_view_zooms_out_as_the_scan_grows_past_its_edge_and_stays_for_a_small_one(win):
    _begin(win)                                             # a small part
    _settle(win)
    start = win.view3d.opts["distance"]
    assert start == 450 and _in_sight(win)                  # in sight already: the view is not touched
    _sweep(win, -40, 900, seed=1)                           # a part nearly a metre long
    _settle(win)
    assert win.view3d.opts["distance"] > 900 and _in_sight(win)
    far = win.view3d.opts["distance"]
    _sweep(win, 0, 50, seed=2)                              # back over a small area: it does not zoom in again
    _settle(win)
    assert win.view3d.opts["distance"] == far


def test_the_view_glides_and_a_stray_point_does_not_move_it(win):
    _begin(win)
    P = np.random.default_rng(3).random((60, 3)).astype(np.float32) * 20
    P[0] = [50_000, 0, 0]                                   # one stray point 50 m away
    win.on_points(P, dict(_tracked(), frame=99_000, scanner=np.zeros(3)))
    _settle(win)
    assert win.view3d.opts["distance"] == 450
    _sweep(win, -40, 900, seed=1)
    d0 = win.view3d.opts["distance"]
    CLOCK[0] += 1.0
    win.fit_view(now=CLOCK[0])
    d1 = win.view3d.opts["distance"]
    win.fit_view(now=CLOCK[0] + 0.01)                            # too soon after the last check
    assert d0 < d1 < win.fit_distance(win.scan_ball()[1]) and win.view3d.opts["distance"] == d1


def test_after_the_user_zooms_or_pans_the_view_is_left_alone_until_reset_view(win, qapp):
    _begin(win)
    _settle(win)
    wheel = QtGui.QWheelEvent(QtCore.QPointF(50, 50), QtCore.QPointF(50, 50), QtCore.QPoint(0, 0), QtCore.QPoint(0, 120),
                              QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                              QtCore.Qt.ScrollPhase.NoScrollPhase, False)
    win.view3d.wheelEvent(wheel)                            # the user zooms in
    mine = win.view3d.opts["distance"]
    assert mine < 450
    _sweep(win, -40, 900, seed=1)
    _settle(win)
    assert win.view3d.opts["distance"] == mine              # theirs
    win.reset_view_btn.click()
    assert _in_sight(win) and win.view3d.opts["distance"] > 900
    _sweep(win, -40, 1500, seed=2)                          # and the view follows the scan again
    _settle(win)
    assert _in_sight(win) and win.view3d.opts["distance"] > 1400

    win.on_button("down")                                   # the scanner's zoom button is the user's zoom too
    held = win.view3d.opts["distance"]
    _sweep(win, -40, 3000, seed=3)
    _settle(win)
    assert win.view3d.opts["distance"] == held


def test_a_new_scan_starts_with_no_box_and_reset_view_with_nothing_scanned_is_as_before(win):
    _start_handheld(win)
    _sweep(win, -40, 900)
    win.clear_cloud()
    assert win._bounds is None and not win._fit_hold
    win.reset_view()
    assert win.view3d.opts["distance"] == 450


def test_reset_view_brings_a_small_scan_close(win):
    _begin(win)
    win.reset_view_btn.click()
    assert 150 <= win.view3d.opts["distance"] < 450 and _in_sight(win)
