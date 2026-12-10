# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Meshing a scan from its fused field (scandalous/scanning/scan.py, scandalous/geometry/mesh.py)."""
from scandalous.geometry import mesh
from scandalous.scanning import scan as scan_
from scandalous.interfaces.stage import Mesh


class StandardMesh(Mesh):
    name, version = "Standard (fused field)", "1.0"

    def mesh_scan(self, scan, **kw):
        return scan_.mesh_scan(scan, **kw)

    def level_on_board(self, V, board):
        return scan_.level_on_board(V, board)

    def auto_resolution(self, scan):
        return scan_.auto_resolution(scan)

    def write_stl(self, path, V, F):
        return mesh.write_stl(path, V, F)

    def write_ply_mesh(self, path, V, F, colors=None):
        return mesh.write_ply_mesh(path, V, F, colors)
