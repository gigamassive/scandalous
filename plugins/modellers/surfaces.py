# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The surface-fitting modeller: planes, cylinders, cones, spheres and freeform patches fitted to the mesh."""
from scandalous.cad import surfaces as cad
from scandalous.cad.step import build_solid
from scandalous.interfaces.modeller import Modeller, Result


class SurfaceModeller(Modeller):
    """The surface-fitting modeller: fit planes, cylinders, cones, spheres and freeform patches to the mesh."""

    id, name, version = "surfaces", "By surface fitting", "1.0"

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        V = scan.get("V")
        F = scan.get("F")
        P = scan.get("points")
        if V is None or F is None:
            raise ValueError("the surface-fitting modeller needs a mesh (V, F) in the scan")

        log("Fitting CAD surfaces…")
        model = cad.fit_model(V, F, P=P, log=log)
        report = {"surfaces": model.report(), "dimensions": model.dimensions()}
        log("Building solid…")
        result = build_solid(model, log=log)
        if result is None:
            raise RuntimeError("could not build a solid from this mesh")
        solid, check = result
        report["solid"] = check

        match = {"within2": check.get("explained", 0.0)}

        return Result(
            solid=solid,
            report=report,
            match=match,
            questions=[],
            revisable=False,
            V=V, F=F,
            points=P, frame=None,
            scan_seen=None,
            summary="surfaces: %d, explained %.0f%%" % (len(report["surfaces"]), 100 * match["within2"]),
            body=None, candidates=None, miss=None,
        )
