# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merging scans of the same object by fitting each added scan to the first (scandalous/geometry/merge.py)."""
from scandalous.geometry import merge
from scandalous.interfaces.stage import Merge


class StandardMerge(Merge):
    name, version = "Standard (fit to the first scan)", "1.0"

    def merge_scans(self, scans, **kw):
        return merge.merge_scans(scans, **kw)

    def align_from_pairs(self, fixed, moving, weights=None):
        return merge.align_from_pairs(fixed, moving, weights)

    def refine_pairs_icp(self, moving, fixed, R, t):
        return merge.refine_pairs_icp(moving, fixed, R, t)

    def next_picks(self, fits, picks):
        return merge.next_picks(fits, picks)

    def describe(self, result):
        return merge.describe(result)
