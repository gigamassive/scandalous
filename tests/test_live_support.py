# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from scandalous.scanning.live_support import LiveSupport


def patch(seed=0, n=400):
    """A 20 x 20 mm flat patch, as one frame's laser points would hit it."""
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(0, 20, n), r.uniform(0, 20, n), np.zeros(n)]


def test_a_spot_hit_in_one_frame_is_not_confirmed():
    s = LiveSupport()
    rows = s.add(patch(), 0)
    assert not s.confirmed(rows).any()


def test_three_passes_far_enough_apart_confirm_a_spot():
    s = LiveSupport()
    P = patch()
    rows = [s.add(P, f) for f in (0, 25, 50)]
    assert s.confirmed(rows[0]).all() and s.confirmed(rows[2]).all()


def test_frames_in_a_row_count_as_one_pass():
    s = LiveSupport()
    P = patch()
    rows = [s.add(P, f) for f in range(15)]       # a slow scanner repeating the same mispair
    assert not s.confirmed(rows[-1]).any()


def test_a_stray_line_stays_hidden_on_a_confirmed_surface():
    s = LiveSupport()
    surface = [s.add(patch(seed=f), f) for f in (0, 30, 60, 90)]
    stray = s.add(np.c_[np.linspace(0, 30, 50), np.full(50, 10.0), np.full(50, 15.0)], 95)
    assert s.confirmed(surface[-1]).mean() > 0.9
    assert not s.confirmed(stray).any()


def test_a_restarted_frame_counter_still_counts():
    s = LiveSupport()
    P = patch()
    s.add(P, 100); s.add(P, 130)
    rows = s.add(P, 0)                            # Stop, then Start on the same scan: the camera counter restarts at 0
    assert s.confirmed(rows).all()


def test_rows_stay_valid_as_the_table_grows():
    s = LiveSupport()
    first = s.add(patch(), 0)
    for f in range(1, 40):                        # many new cells force the arrays to grow
        s.add(np.random.default_rng(f).uniform(-500, 500, (3000, 3)), 100 + f * 30)
    s.add(patch(), 2000); s.add(patch(), 2030)
    assert s.n_cells > 4096 and s.confirmed(first).all()


def test_empty_frame():
    s = LiveSupport()
    assert len(s.add(np.zeros((0, 3)), 0)) == 0


def test_one_point_is_drawn_for_each_small_cell_however_often_it_is_swept():
    # 2026-11-28: every laser point was drawn, so the surface showed as the stripes of the first sweeps
    s = LiveSupport(dot=1.0)
    stripe = np.c_[np.linspace(0, 10, 500), np.full(500, 0.5), np.full(500, 0.5)]       # 500 points along 10 mm
    first = s.fresh(stripe)
    assert 10 <= first.sum() <= 11                                              # one for each mm it crosses
    assert s.fresh(stripe).sum() == 0                                           # the same ground again: nothing new
    beside = stripe + [0, 1.0, 0]
    assert s.fresh(np.vstack([stripe, beside])).sum() == first.sum()            # the gap beside it fills in
    assert s.fresh(np.zeros((0, 3))).shape == (0,)


def test_a_sheet_the_scanner_keeps_looking_through_is_not_confirmed():
    """2026-11-30: laser lines paired with the wrong neighbour landed on the same sheet 40 mm over the board at every
    pass, were confirmed by three passes and stayed floating over the part."""
    eye = np.array([10.0, 10.0, 450.0])
    sheet = patch(seed=99) + [0, 0, 40.0]
    s = LiveSupport()
    plain = LiveSupport()                                     # the same frames, the scanner's place not known
    for k, f in enumerate(range(0, 400, 25)):
        surface = s.add(patch(seed=f), f, eye); plain.add(patch(seed=f), f)
        if k in (2, 6, 10):                                   # three separate passes put a line on the sheet
            ghost = s.add(sheet, f + 1, eye); kept = plain.add(sheet, f + 1)
    assert plain.confirmed(kept).all()                        # three passes alone confirm it
    assert s.confirmed(ghost).mean() < 0.1                    # looked through at the surface behind: it is not there
    assert s.confirmed(surface).mean() > 0.9                  # the surface itself stays


def test_a_surface_in_front_of_another_stays_confirmed():
    """A raised part is not looked through: rays to the board beside it pass it by, and it is hit as often as seen."""
    eye = np.array([10.0, 10.0, 450.0])
    s = LiveSupport()
    for f in range(0, 400, 25):
        board = patch(seed=f, n=1500) * [3, 3, 1] - [20, 20, 0]          # 60 x 60 mm around ...
        board = board[(np.abs(board[:, :2] - 10) > 6).any(1)]            # ... a 12 mm square block that hides it
        top = s.add(patch(seed=f + 1) * [0.5, 0.5, 1] + [5, 5, 30.0], f, eye)
        s.add(board, f, eye)
    assert s.confirmed(top).all()


def test_a_scanner_that_stays_looks_through_a_cell_once_a_pass():
    """2026-12-01: a look was counted on every frame and a hit once a pass, so the outline of a raised shape, which
    rays to the plate behind it graze for as long as the scanner stays, was hidden again after it had shown."""
    eye = np.array([10.0, 10.0, 450.0])
    s = LiveSupport()
    for f in (0, 25, 50, 75):                                 # four passes put lines on the plate and on the edge
        s.add(patch(seed=f), f)
        edge = s.add(patch(seed=99) + [0, 0, 40.0], f)
    for f in range(100, 131):                                 # then the scanner stays on the plate behind it
        s.add(patch(seed=f), f, eye)
    assert s.through.max() == 2 and s.confirmed(edge).all()   # two passes' worth of looks, not 31


def test_a_point_nobody_confirmed_does_not_say_the_scanner_saw_through():
    """A stray point behind the surface would say the scanner saw through the real surface in front of it."""
    eye = np.array([10.0, 10.0, 450.0])
    s = LiveSupport()
    for f in (0, 25, 50, 75):
        real = s.add(patch(seed=7), f)
    for k, f in enumerate(range(100, 300, 25)):               # strays 40 mm behind it, never twice in one place
        s.add(patch(seed=1000 + f, n=40) * [1, 1, 0] + [0, 0, -40.0 - 3 * k], f, eye)
    assert s.through.max() == 0 and s.confirmed(real).all()
