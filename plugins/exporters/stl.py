# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The model's mesh as a binary STL file (_cad.stl)."""
from scandalous.interfaces.exporter import Exporter
from scandalous.geometry.mesh import write_stl


class StlExporter(Exporter):
    id, name, version = "stl", "STL", "1.0"
    needs = ("V", "F")

    def write(self, result, base, log=print):
        path = base + "_cad.stl"
        write_stl(path, result.V, result.F)
        log("wrote %s" % path)
        return path
