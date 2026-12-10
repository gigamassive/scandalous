# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The solid as a STEP file (.step)."""
from scandalous.cad.step import write_step
from scandalous.interfaces.exporter import Exporter


class StepExporter(Exporter):
    id, name, version = "step", "STEP", "1.0"
    needs = ("solid",)

    def write(self, result, base, log=print):
        path = base + ".step"
        solid = result.solid
        write_step(getattr(solid, "wrapped", solid), path)       # a cadquery Shape wraps the OCP shape
        log("wrote %s" % path)
        return path
