# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import re

import numpy as np

from scandalous.cad import surfaces as cad
from scandalous.cad.script import intent, script
from scandalous.cad.step import build_solid
from scandalous.geometry.mesh import marching_cubes, weld

from test_cad import VOX, part_mesh, stepped_sdf


def _run(text, **params):
    for k, v in params.items():
        text, n = re.subn(rf"^{k} = .*$", f"{k} = {v!r}", text, flags=re.M)
        assert n == 1, k
    ns = {"__name__": "hx_test"}
    exec(compile(text, "part_cad.py", "exec"), ns)
    return ns


def _build(V, F, **kw):
    model = cad.fit_model(V, F, log=lambda *a: None)
    keep = {}
    solid, check = build_solid(model, log=lambda *a: None, keep=keep, **kw)
    return model, solid, check, script(model, keep["recipe"], keep["up"])


def test_intent_rounds_only_within_the_uncertainty():
    assert intent(39.98, 0.05) == 40.0
    assert intent(39.8, 0.05) == 39.8             # not to 40: that would move it 0.2 mm
    assert intent(7.93, 0.01) == 7.93
    assert intent(12.04, 0.1) == 12.0
    assert intent(-0.003, 0.02) == 0.0


def test_script_rebuilds_the_part_and_its_dimensions_can_be_changed():
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    model, solid, check, text = _build(*part_mesh())
    for name in ("LENGTH_X", "LENGTH_Y", "LENGTH_Z", "PIP_1_HALF_ANGLE", "HOLE_1_DIAMETER"):
        assert re.search(rf"^{name} = ", text, flags=re.M), name
    assert "HOLE_1_DIAMETER = 8.0" in text and "PIP_1_HALF_ANGLE = 45.0" in text
    ns = _run(text)
    assert abs(ns["part"].Volume() / check["volume_mm3"] - 1) < 0.005
    longer = _run(text, LENGTH_X=45.0)["part"].Volume()
    assert abs(longer - ns["part"].Volume() - 5 * 40 * 40) < 0.01 * 5 * 40 * 40
    placed = _run(text, PLACE_IN_SCAN_FRAME=True)["part"]
    boxes = []
    for shape in (solid, placed.wrapped):
        b = Bnd_Box()
        BRepBndLib.Add_s(shape, b)
        boxes.append(np.array(b.Get()))
    assert np.abs(boxes[0] - boxes[1]).max() < 0.2


def test_script_of_a_stepped_part_has_steps_and_a_peg():
    lo = np.full(3, -2.0) + 0.0371
    g = [lo[i] + (np.arange(int(n / VOX)) + 0.5) * VOX for i, n in enumerate((44, 34, 19))]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1)
    V, F = marching_cubes(stepped_sdf(G).astype(np.float32), lo, VOX)
    V, F = weld(V, F, tol=1e-4)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, [0, 2, 1]]
    model, solid, check, text = _build(V, F, up=(0, 0, 1))
    assert check["body"] == "stepped"
    assert re.search(r"^STEP_\d+_TOP = 15\.0", text, flags=re.M)
    assert re.search(r"^PEG_1_DIAMETER = 8\.0", text, flags=re.M)
    assert re.search(r"^HOLE_1_DIAMETER = 6\.0", text, flags=re.M)
    ns = _run(text)
    assert abs(ns["part"].Volume() / check["volume_mm3"] - 1) < 0.005
    taller = _run(text, PEG_1_TOP=14.0)["part"].Volume()
    assert abs(taller - ns["part"].Volume() - np.pi * 16 * 2) < 0.05 * np.pi * 16 * 2


def test_script_keeps_a_freeform_patch():
    from test_freeform import _mesh, wave_sdf
    model, solid, check, text = _build(*_mesh(wave_sdf, (40, 32, 13)), up=(0, 0, 1))
    assert "FREEFORM_1 = " in text
    ns = _run(text)
    assert abs(ns["part"].Volume() / check["volume_mm3"] - 1) < 0.005
