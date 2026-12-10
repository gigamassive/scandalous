# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A plate standing on the body (scandalous.cad.describe.plate): its outline is traced from the scan."""
import cadquery as cq

from scandalous.cad import describe as D
from test_describe import cloud

# the plate's outline seen from its side, mm: a foot, an arch that opens onto the base, a horn that runs out past
# the base's end and a curved underside to it
OUTLINE = [(-40, 0), (-40, 22), (-95, 40), (-95, 46), (45, 46), (45, 0), (20, 0), (20, 8), (14, 16), (4, 16), (-2, 8),
           (-2, 0)]


def part(thick=8.0, turn=12.0, chamfer=0.0):
    """A 120 x 50 x 10 base with a plate standing across it at an angle: one round opening through the plate."""
    base = cq.Workplane("XY").box(120, 50, 10).translate((0, 0, 5))
    plate = cq.Workplane("XZ").polyline(OUTLINE).close().extrude(thick).translate((0, thick / 2, 0))
    if chamfer:
        plate = plate.faces("|Y").edges().chamfer(chamfer)
    plate = plate.cut(cq.Workplane("XZ").center(25, 30).circle(6).extrude(40, both=True))
    plate = plate.rotate((0, 0, 0), (0, 0, 1), turn).translate((0, 0, 10))
    return base.union(plate)


def model(solid, form, **kw):
    P, _ = cloud(solid, turn=0.0, move=(0.0, 0.0), **kw)
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    boss = max((c for c in cands if c.sort == "out" and c.face == "top"), key=lambda c: c.mask.sum())
    desc = {"object": "test", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": "upright", "kind": "boss", "form": form, "outline": "rounded_rectangle",
                          "candidates": [boss.id]}]}
    fit = D.fit_description(desc, P, body, cands)
    solid = D.build(fit)
    return fit, solid, D.grade(solid, P)


def test_a_plate_is_traced_from_its_side_with_its_opening_its_overhang_and_its_angle():
    fit, solid, g = model(part(), "plate")
    it = fit["features"][0]["items"][0]
    p = it["plate"]
    assert abs(p["thickness"] - 8.0) < 0.15
    assert abs((p["turn"] - 12.0 + 90) % 180 - 90) < 0.5 and p["lean"] < 0.5
    assert abs(p["length"] - 140.0) < 1.0                 # the horn runs 35 mm out past the base's end: it is all there
    assert abs(it["height"] - 46.0) < 0.5
    assert len(p["openings"]) == 1 and p["edge"] is None  # the round hole; the arch opens onto the base: outline
    assert solid.isValid() and fit["skipped"] == []
    assert g["within2"] > 0.93 and g["far"] < 0.01
    line = [x for x in D.summary(fit).splitlines() if "plate" in x][0]
    assert "8.0" in line and "1 through" in line and "edges sharp" in line


def test_the_same_part_as_a_block_is_far_off_which_is_what_the_plate_form_is_for():
    _, _, block = model(part(), "prism")
    _, _, plate = model(part(), "plate")
    assert block["far"] > 0.04 and plate["far"] < 0.01 and plate["within2"] > block["within2"]


def test_a_plates_chamfered_edges_are_measured_and_built():
    fit, solid, g = model(part(thick=14.0, chamfer=2.5), "plate")
    p = fit["features"][0]["items"][0]["plate"]
    assert abs(p["thickness"] - 14.0) < 0.2
    assert p["edge"] is not None and p["edge"]["kind"] == "chamfer" and abs(p["edge"]["size"] - 2.5) < 0.4
    assert solid.isValid() and g["within2"] > 0.90 and g["far"] < 0.01


def test_something_that_is_no_plate_is_refused_as_one():
    base = cq.Workplane("XY").box(120, 50, 10).translate((0, 0, 5))
    cone = cq.Workplane("XY").add(cq.Solid.makeCone(15, 2, 30, pnt=cq.Vector(0, 0, 10), dir=cq.Vector(0, 0, 1)))
    try:
        model(base.union(cone), "plate")
    except ValueError as exc:
        assert "plate" in str(exc)
    else:
        raise AssertionError("a cone was taken for a plate")
