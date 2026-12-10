# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The cadquery script that rebuilds the solid (_cad.py)."""
from scandalous.cad import surfaces as cad
from scandalous.cad.script import write_script
from scandalous.cad.step import build_solid
from scandalous.interfaces.exporter import Exporter


class ScriptExporter(Exporter):
    id, name, version = "script", "cadquery script", "1.0"
    needs = ("solid", "report")

    def write(self, result, base, log=print):
        if result.body is not None:         # a solid built from a description has no recipe to write out
            log("the cadquery script is not available for the description modeller")
            return None
        model = cad.fit_model(result.V, result.F, P=result.points, log=log)
        keep = {}
        build_solid(model, log=log, keep=keep)
        path = base + "_cad.py"
        write_script(path, model, keep["recipe"], keep.get("up"))
        log("wrote %s" % path)
        return path
