# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One smooth centre per row and line (scandalous_plugins.drivers.einscan_hx.laser.tidy_lines; scale bar recording, 2026-11-23)."""
import numpy as np

from scandalous_plugins.drivers.einscan_hx.laser import peaks, tidy_lines


def _line(rows=120, x0=300.0, slope=-0.4, curve=0.002):
    y = np.arange(100, 100 + rows, dtype=float)
    return np.c_[x0 + slope * (y - 100) + curve * (y - 160) ** 2, y]


def test_row_jitter_is_fitted_away_and_the_shape_stays():
    true = _line()
    rng = np.random.default_rng(0)
    noisy = true + np.c_[rng.normal(0, 0.12, len(true)), np.zeros(len(true))]
    P, seg = tidy_lines(noisy, np.ones(len(true), int))
    assert len(P) == len(true)
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    assert rms(P[5:-5, 0] - true[5:-5, 0]) < 0.06 and rms(noisy[:, 0] - true[:, 0]) > 0.1
    assert np.abs(P[:, 0] - true[:, 0]).max() < 0.25                    # the curve is followed, not flattened


def test_a_row_far_off_the_line_is_dropped_without_bending_its_neighbours():
    true = _line()
    bad = true.copy()
    bad[60, 0] += 2.5
    P, seg = tidy_lines(bad, np.ones(len(true), int))
    assert len(P) == len(true) - 1 and 160.0 not in P[:, 1]
    near = np.isin(P[:, 1], np.arange(155, 166))
    assert np.abs(P[near, 0] - true[np.isin(true[:, 1], P[near, 1]), 0]).max() < 0.05


def test_of_two_centres_in_a_row_the_one_on_the_line_is_kept():
    true = _line()
    ghost = true[40:70] + [4.0, 0.0]                                    # a second maximum 4 px beside the line
    P, seg = tidy_lines(np.vstack([true, ghost]), np.ones(len(true) + len(ghost), int))
    assert len(P) == len(true) and len(np.unique(P[:, 1])) == len(P)
    assert np.abs(P[:, 0] - true[:, 0]).max() < 0.05


def test_rows_where_no_centre_continues_the_line_are_left_out():
    true = _line(rows=60)
    a, b = true[20:40] + [-5.0, 0.0], true[20:40] + [5.0, 0.0]          # the line splits in two for 20 rows
    P, seg = tidy_lines(np.vstack([true[:20], a, b, true[40:]]), np.ones(80, int))
    assert not np.isin(P[:, 1], true[22:38, 1]).any()
    assert len(P) >= 15 and np.abs(P[:, 0] - true[np.isin(true[:, 1], P[:, 1]), 0]).max() < 0.05


def test_lines_are_tidied_separately_and_short_leftovers_go():
    one, two = _line(x0=300.0), _line(x0=500.0, slope=0.3)
    stub = _line(rows=8, x0=700.0)
    P, seg = tidy_lines(np.vstack([one, two, stub]), np.r_[np.full(120, 3), np.full(120, 7), np.full(8, 9)], min_len=15)
    assert sorted(np.unique(seg)) == [3, 7] and (np.bincount(seg)[[3, 7]] == 120).all()


def test_peaks_gives_one_centre_per_row_on_a_doubled_line():
    img = np.full((200, 200), 12, np.float32)
    ys, xs = np.mgrid[:200, :200]
    centre = 100 + 0.2 * (ys - 100)
    img += 180 * np.exp(-0.5 * ((xs - centre) / 1.5) ** 2)
    img[60:90] += 150 * np.exp(-0.5 * ((xs[60:90] - centre[60:90] - 5) / 1.2) ** 2)     # a glint joined to the line
    img = np.clip(img + np.random.default_rng(0).normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    raw, _ = peaks(img, 25, min_len=20, contrast=15, tidy=False)
    assert len(raw) > len(np.unique(raw[:, 1]))                         # two centres in the doubled rows
    P, seg = peaks(img, 25, min_len=20, contrast=15)
    assert len(P) == len(np.unique(P[:, 1])) > 150
    err = np.abs(P[:, 0] - (100 + 0.2 * (P[:, 1] - 100)))
    assert np.median(err) < 0.05 and err.max() < 0.4                    # beside the glint the centroid itself is pulled
