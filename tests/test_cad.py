# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os
import tempfile

import numpy as np

from scandalous.cad import surfaces as cad
from scandalous.geometry.mesh import marching_cubes, weld

VOX = 0.4


def part_sdf(X):
    """A 40 mm cube (0..40) with a 90 degree cone pip in the top (mouth 10 mm, 5 mm deep) and an 8 mm hole 6 mm deep
    in the +x face. Negative inside the solid."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    box = np.max(np.stack([-x, x - 40, -y, y - 40, -z, z - 40]), axis=0)
    r_c = np.hypot(x - 20, y - 20)
    cone = (r_c - (z - 35)) / np.sqrt(2)                 # apex at z = 35, 45 degree half-angle; < 0 inside the pip
    r_h = np.hypot(y - 20, z - 20)
    hole = np.maximum(r_h - 4, 34 - x)                    # < 0 inside the hole
    return np.maximum(box, np.maximum(-cone, -hole))


def part_mesh():
    lo = np.full(3, -3.0)
    g = np.arange(int(46 / VOX)) * VOX
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1) + lo
    V, F = marching_cubes(part_sdf(G + VOX / 2).astype(np.float32), lo, VOX)
    V, F = weld(V, F, tol=1e-4)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def test_primitive_fits_survive_outliers():
    r = np.random.default_rng(0)
    h = r.uniform(0.5, 4.5, 2000); th = r.uniform(0, 2 * np.pi, 2000)
    X = np.c_[h * np.cos(th), h * np.sin(th), h] + r.normal(0, 0.03, (2000, 3))    # 45 degree cone, apex at 0
    N = np.c_[np.cos(th), np.sin(th), -np.ones(2000)] / np.sqrt(2)
    junk = r.uniform([-3, -3, 1], [3, 3, 5], (900, 3))                               # reflections inside the cavity
    X = np.vstack([X, junk]); N = np.vstack([N, np.tile([0, 0, 1.0], (900, 1))])
    cone, rms, share = cad.fit_revolved(X, N, [np.array([0, 0, 1.0])])
    assert cone.kind == "cone"
    assert abs(np.degrees(cone.alpha) - 45) < 1.0
    assert np.linalg.norm(cone.apex) < 0.15
    th = r.uniform(0, 2 * np.pi, 1500); zz = r.uniform(0, 10, 1500)
    Y = np.c_[3 * np.cos(th), 3 * np.sin(th), zz] + r.normal(0, 0.03, (1500, 3))
    cyl, _, _ = cad.fit_revolved(Y, np.c_[np.cos(th), np.sin(th), np.zeros(1500)], [np.array([0, 0, 1.0])])
    assert cyl.kind == "cylinder" and abs(cyl.r - 3) < 0.03


def test_the_part_is_rebuilt_from_its_mesh():
    V, F = part_mesh()
    model = cad.fit_model(V, F, log=lambda *a: None)
    kinds = [r.surface.kind for r in model.regions]
    assert kinds.count("plane") >= 6
    dims = model.dimensions()
    widths = [d["mm"] for d in dims if d["what"] == "plane distance"]
    assert len(widths) == 3 and all(abs(w - 40) < 0.1 for w in widths)
    cones = [d for d in dims if d["what"] == "cone at plane"]
    assert len(cones) == 1
    assert abs(cones[0]["half_angle_deg"] - 45) < 1.0
    assert abs(cones[0]["depth_mm"] - 5) < 0.3 and abs(cones[0]["diameter_mm"] - 10) < 0.3
    holes = [d for d in dims if d["what"] == "cylinder at plane"]
    assert len(holes) == 1 and abs(holes[0]["diameter_mm"] - 8) < 0.15


def test_snapped_mesh_lies_on_the_design_surfaces():
    V, F = part_mesh()
    V = V + np.random.default_rng(1).normal(0, 0.05, V.shape)       # scan noise
    model = cad.fit_model(V, F, log=lambda *a: None)
    before = np.abs(part_sdf(V))
    after = np.abs(part_sdf(model.snapped()))
    assigned = np.isin(np.arange(len(V)), np.unique(F[model.labels >= 0]))
    assert np.median(after[assigned]) < 0.5 * np.median(before[assigned])
    assert np.percentile(after[assigned], 90) < 0.08


def test_cone_projection_rebuilds_an_unseen_tip():
    cone = cad.Cone(np.zeros(3), np.array([0, 0, 1.0]), np.radians(45))
    bowl = np.array([[0.3, 0, 2.0], [0, 0.1, 2.0], [1.0, 0, 2.2]])     # a shallow guessed bottom
    P = cone.project(bowl)
    assert np.allclose(np.abs(cone.dist(P)), 0, atol=1e-9)
    assert P[1, 2] < 0.2                                                # the point near the axis goes to the tip


def test_step_solid_of_the_part():
    from scandalous.cad.step import build_solid, write_step
    V, F = part_mesh()
    model = cad.fit_model(V, F, log=lambda *a: None)
    solid, check = build_solid(model, log=lambda *a: None)
    cone = np.pi * 5 ** 2 * 5 / 3
    hole = np.pi * 4 ** 2 * 6
    assert check["valid"] and check["holes_cut"] == 2
    assert abs(check["volume_mm3"] - (40 ** 3 - cone - hole)) < 0.01 * 40 ** 3
    assert check["explained"] > 0.9
    with tempfile.TemporaryDirectory() as d:
        write_step(solid, os.path.join(d, "p.step"))
        assert os.path.getsize(os.path.join(d, "p.step")) > 1000


def test_write_cad_artifacts_writes_step_json_and_stl(tmp_path):
    """One helper writes the part's .step, _cad.json and _cad.stl the way the app worker and cad_fit do."""
    import json
    from scandalous.cad.step import build_solid, write_cad_artifacts
    V, F = part_mesh()
    model = cad.fit_model(V, F, log=lambda *a: None)
    solid, check = build_solid(model, log=lambda *a: None)
    report = {"surfaces": model.report(), "dimensions": model.dimensions(), "solid": check}
    base = str(tmp_path / "part")
    got = write_cad_artifacts(base, solid, report, model.snapped(), F)
    assert got == [base + ".step", base + "_cad.json", base + "_cad.stl"]
    assert os.path.getsize(base + ".step") > 1000
    with open(base + "_cad.json") as f:
        assert json.load(f) == report
    assert os.path.getsize(base + "_cad.stl") > 100


def test_write_cad_artifacts_skips_the_step_when_there_is_no_solid(tmp_path):
    """cad_fit's --no-step: the JSON and STL are still written, the .step is not."""
    import json
    from scandalous.cad.step import write_cad_artifacts
    V, F = part_mesh()
    base = str(tmp_path / "part")
    got = write_cad_artifacts(base, None, {"surfaces": []}, V, F)
    assert got == [base + "_cad.json", base + "_cad.stl"]
    assert not os.path.exists(base + ".step")
    with open(base + "_cad.json") as f:
        assert json.load(f) == {"surfaces": []}


def test_write_cad_artifacts_skips_the_stl_when_asked(tmp_path):
    """The app's CAD model worker writes the .step and the description JSON, no STL: write_stl=False must hold."""
    import json
    from scandalous.cad.step import build_solid, write_cad_artifacts
    V, F = part_mesh()
    model = cad.fit_model(V, F, log=lambda *a: None)
    solid, check = build_solid(model, log=lambda *a: None)
    base = str(tmp_path / "part")
    got = write_cad_artifacts(base, solid, None, V, F,
                              step_suffix="_cad.step", json_suffix="_description.json",
                              json_data={"description": {"object": "lid"}, "measured": ["a lid"]},
                              write_stl=False)
    assert got == [base + "_cad.step", base + "_description.json"]
    assert os.path.getsize(base + "_cad.step") > 1000
    assert not os.path.exists(base + "_cad.stl")
    with open(base + "_description.json") as f:
        assert json.load(f) == {"description": {"object": "lid"}, "measured": ["a lid"]}


def stepped_sdf(X):
    """A 40 x 30 x 5 mm plate with a 10 x 10 block up to 15 mm, an 8 mm peg up to 12 mm and a 6 mm through-hole."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]

    def box(x0, x1, y0, y1, z0, z1):
        return np.max(np.stack([x0 - x, x - x1, y0 - y, y - y1, z0 - z, z - z1]), axis=0)
    s = box(0, 40, 0, 30, 0, 5)
    s = np.maximum(s, 3 - np.hypot(x - 30, y - 8))                      # through-hole
    s = np.minimum(s, box(4, 14, 4, 14, 1, 15))                         # block
    s = np.minimum(s, np.maximum(np.hypot(x - 28, y - 21) - 4, np.maximum(1 - z, z - 12)))   # peg
    return s


def test_stepped_part_becomes_a_stepped_solid():
    from scandalous.cad.step import build_solid
    lo = np.full(3, -2.0) + 0.0371
    g = [lo[i] + (np.arange(int(n / VOX)) + 0.5) * VOX for i, n in enumerate((44, 34, 19))]
    G = np.stack(np.meshgrid(*g, indexing="ij"), -1)
    V, F = marching_cubes(stepped_sdf(G).astype(np.float32), lo, VOX)
    V, F = weld(V, F, tol=1e-4)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, [0, 2, 1]]
    model = cad.fit_model(V, F, log=lambda *a: None)
    solid, check = build_solid(model, log=lambda *a: None)
    exact = 40 * 30 * 5 - np.pi * 9 * 5 + 100 * 10 + np.pi * 16 * 7
    assert check["body"] == "stepped" and check["valid"]
    assert abs(check["volume_mm3"] / exact - 1) < 0.01
    assert check["explained"] > 0.95
