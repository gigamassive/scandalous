# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that exports the surface-fitted CAD files."""

from PySide6 import QtCore



from app.workers.cad_model import _count_surfaces
from app.workers.job import Cancelled, Job


class CadExportWorker(Job):
    """Run scandalous.cad.surfaces.fit_model + scandalous.cad.step.build_solid off the UI thread and write the output files."""
    done = QtCore.Signal(str)   # status message
    log = QtCore.Signal(str)
    CANCEL_NOTE = "CAD export cancelled: no file was written."

    def __init__(self, V, F, P, path):
        """V, F: mesh vertices/faces; P: scan points (Nx3); path: output STEP path (prefix derived from it)."""
        super().__init__()
        self.V, self.F, self.P, self.path = V, F, P, path

    def run(self):
        try:
            from scandalous.cad import surfaces as cad_mod
            from scandalous.cad.step import build_solid, write_cad_artifacts
            base = self.path.removesuffix(".step")
            self.tell("fitting CAD surfaces…")
            model = cad_mod.fit_model(self.V, self.F, P=self.P, log=self.tell)
            report = {"surfaces": model.report(), "dimensions": model.dimensions()}
            self.tell("building solid…")
            result = build_solid(model, log=self.tell)
            if result is None:
                self.done.emit("CAD export: could not build a solid from this mesh"); return
            solid, check = result
            report["solid"] = check
            self.check()
            write_cad_artifacts(base, solid, report, model.snapped(), self.F)
            # Build summary log line
            kinds = [r["kind"] for r in report["surfaces"]]
            surface_summary = ", ".join(f"{kinds.count(k)} {k}(s)" for k in ("plane", "cylinder", "cone", "sphere") if kinds.count(k))
            dims = model.dimensions()
            dim_parts = []
            for d in dims:
                if d["what"] == "plane distance":
                    dim_parts.append(f"{d['mm']:.1f} mm between planes")
                elif d["what"] in ("cone at plane", "cylinder at plane"):
                    dim_parts.append(f"{d['what']}: ⌀{d['diameter_mm']:.1f} mm")
            explained = check.get("explained", 0.0)
            self.tell(f"surfaces: {surface_summary}" + (f" | dims: {', '.join(dim_parts)}" if dim_parts else ""))
            warn = "  ⚠ explained < 80%" if explained < 0.80 else ""
            self.done.emit(f"CAD export: {_count_surfaces(kinds)} surfaces, {explained:.0%} explained{warn} → {base}.step")
        except Cancelled:
            pass
        except Exception as exc:
            self.done.emit(f"CAD export failed: {type(exc).__name__}: {exc}")
