# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fusion by cells: the measurements in each cell become one point with a normal (scandalous/geometry/fuse.py)."""
from scandalous.geometry import fuse
from scandalous.interfaces.stage import Fusion


class StandardFusion(Fusion):
    name, version = "Standard (one point per cell)", "1.0"

    def fuse_scan(self, scan, **kw):
        return fuse.fuse_scan(scan, **kw)

    def fuse(self, points, **kw):
        return fuse.fuse(points, **kw)

    def backed_scan(self, scan, cloud):
        return fuse.backed_scan(scan, cloud)

    def write_cloud(self, path, cloud, board=None):
        return fuse.write_cloud(path, cloud, board)
