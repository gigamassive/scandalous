# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic cleaning: strays removed from a scan, with a report of what and why (scandalous/geometry/auto_clean.py)."""
from scandalous.geometry import auto_clean
from scandalous.interfaces.stage import Clean


class StandardClean(Clean):
    name, version = "Standard (automatic)", "1.0"

    def clean(self, scan, **kw):
        return auto_clean.auto_clean(scan, **kw)
