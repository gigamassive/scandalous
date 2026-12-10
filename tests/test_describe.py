# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.cad.describe: a description names the features, the cloud says where they are. Every cloud here is sampled from a
solid of known dimensions, turned and moved on the board, with scan-like noise."""
import cadquery as cq
import numpy as np
import pytest

from scandalous.cad import describe as D


def cloud(solid, turn=20.0, move=(30.0, -12.0), noise=0.03, spacing=0.25, seed=0):
    """Points on the solid's surface as a scan would have them: nothing from the underside, a little noise."""
    shape = solid.val().rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), turn).translate(cq.Vector(move[0], move[1], 0))
    P = D.surface_samples(shape, spacing=spacing, seed=seed)
    P = P[P[:, 2] > 0.05]
    return P + np.random.default_rng(seed).normal(0, noise, P.shape), shape


def slab(w=40.0, h=24.0, H=12.0, rc=3.0, rtop=2.0):
    s = cq.Workplane("XY").box(w, h, H).translate((0, 0, H / 2)).edges("|Z").fillet(rc)
    return s.faces(">Z").edges().fillet(rtop) if rtop else s


def run(solid, desc, **kw):
    P, shape = cloud(solid, **kw)
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    return P, body, cands, D.fit_description(desc, P, body, cands)


def test_body_is_measured_whatever_its_pose():
    P, _ = cloud(slab())
    body = D.fit_body(P)
    assert np.allclose(body.size, [40, 24, 12], atol=0.15)
    assert abs(body.rc - 3.0) < 0.3
    assert body.edge["kind"] == "round" and abs(body.edge["round"] - 2.0) < 0.4
    assert np.linalg.norm(body.c - [30, -12, 6]) < 0.15


def test_a_plain_slab_has_no_candidates():
    P, _ = cloud(slab())
    assert D.candidates(P, D.fit_body(P)) == []                               # its rounded edges are not features


def test_boss_is_found_measured_and_built():
    part = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5).edges("|Z").fillet(2.0))
    desc = {"object": "slab with a raised island", "body": {"shape": "box", "edges": {"kind": "round", "where": "top"}},
            "features": [{"name": "island", "kind": "boss", "outline": "rounded_rectangle", "candidates": "all"}]}
    P, body, cands, fit = run(part, desc, turn=0.0, move=(0.0, 0.0))
    assert [c.sort for c in cands] == ["out"]
    it = fit["features"][0]["items"][0]
    o = it["outline"]
    assert abs(o["w"] - 10) < 0.3 and abs(o["h"] - 8) < 0.3 and abs(it["height"] - 1.5) < 0.1
    assert np.hypot(o["c"][0] + 9, o["c"][1] - 3) < 0.2
    g = D.grade(D.build(fit), P)
    assert g["within2"] > 0.97 and fit["unexplained"] == []


def dice(extra=None):
    s = cq.Workplane("XY").box(30, 30, 30).edges().chamfer(1.0)
    X, Y, Z = np.eye(3)
    faces = {6: (Z, X, Y), 1: (-Z, X, -Y), 4: (X, Y, Z), 3: (-X, -Y, Z), 2: (Y, -X, Z), 5: (-Y, X, Z)}
    for n, (nrm, a, b) in faces.items():
        for i, j in D.DICE[n] + (extra if extra and n == 2 else []):
            p = nrm * 15.5 + a * (7.0 * i) + b * (7.0 * j)
            s = s.cut(cq.Workplane("XY").add(cq.Solid.makeCone(2.5 + 0.5, 0, 3.0, pnt=cq.Vector(*p), dir=cq.Vector(*(-nrm)))))
    return s.translate((0, 0, 15))


DIE = {"object": "die", "body": {"shape": "box", "edges": {"kind": "broken", "where": "all"}},
       "features": [{"name": "pips", "kind": "dimple", "profile": "cone", "candidates": "all"}],
       "rules": [{"rule": "dice_pips", "of": "pips"}]}


def test_dice_pips_are_counted_and_the_unseen_bottom_filled_in():
    P, body, cands, fit = run(dice(), DIE)
    pips = fit["features"][0]
    count = fit["rules"][0]["counts"]
    assert count["top"] == 6 and count["+x"] + count["-x"] == 7 and count["+y"] + count["-y"] == 7
    assert abs(pips["pitch"] - 7.0) < 0.15 and abs(pips["d"] - 5.0) < 0.4 and abs(pips["depth"] - 2.5) < 0.4
    assert len(pips["unseen"]) == 1 and pips["unseen"][0]["grid"] == [0, 0]   # opposite the six
    g = D.grade(D.build(fit), P)
    assert g["within2"] > 0.95


def test_a_dimple_off_the_dice_grid_is_noise():
    P, body, cands, fit = run(dice(extra=[(0.45, -0.5)]), DIE)                # a dent that is not on the grid
    notes = " ".join(fit["rules"][0]["notes"])
    assert "off the dice grid" in notes
    count = fit["rules"][0]["counts"]
    assert count["+x"] + count["-x"] == 7 and count["+y"] + count["-y"] == 7


def plate():
    s = cq.Workplane("XY").box(30, 14, 44).translate((0, 0, 22))
    s = s.cut(cq.Workplane("XZ").center(-7, 12).circle(3.0).extrude(40, both=True))
    s = s.cut(cq.Workplane("XZ").center(7, 32).circle(3.0).extrude(40, both=True))
    s = s.cut(cq.Workplane("XZ").center(0.6, 22).rect(5, 14).extrude(40, both=True))       # 0.6 off centre
    s = s.cut(cq.Workplane("XY").box(6, 40, 6).translate((15, 0, 30)))
    return s.cut(cq.Workplane("XY").box(6, 40, 6).translate((-15, 0, 14)))


def test_through_cuts_and_notches_on_a_standing_plate():
    P, shape = cloud(plate(), turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    on = lambda face, sort="in": [c for c in cands if c.face == face and c.sort == sort]
    front = sorted(on("+y"), key=lambda c: -c.area)
    slot, holes = front[0], sorted(front[1:3], key=lambda c: c.id)
    desc = {"object": "plate", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": "slot", "kind": "slot", "candidates": [slot.id]},
                         {"name": "holes", "kind": "hole", "candidates": [h.id for h in holes]},
                         {"name": "notches", "kind": "notch", "candidates": [on("+x")[0].id, on("-x")[0].id]}],
            "rules": [{"rule": "half_turn", "axis": "y"}], "ignore": [c.id for c in cands if c.face == "-y"]}
    fit = D.fit_description(desc, P, body, cands)
    by = {f["name"]: f["items"] for f in fit["features"]}
    assert all(abs(h["outline"]["d"] - 6.0) < 0.2 for h in by["holes"])
    assert abs(by["slot"][0]["outline"]["w"] - 14) < 0.3 and abs(by["slot"][0]["outline"]["h"] - 5) < 0.3
    assert all(abs(n["depth"] - 3.0) < 0.2 and abs(n["b"][1] - n["b"][0] - 6.0) < 0.5 for n in by["notches"])
    notes = fit["rules"][0]["notes"]
    assert len(notes) == 1 and notes[0].startswith("slot")                   # only the slot breaks the symmetry
    g = D.grade(D.build(fit), P)
    assert g["within2"] > 0.95


def test_what_the_description_does_not_name_is_reported_not_modelled():
    part = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5))
    desc = {"object": "slab", "body": {"shape": "box", "edges": {"kind": "round", "where": "top"}}, "features": []}
    P, body, cands, fit = run(part, desc, turn=0.0, move=(0.0, 0.0))
    assert [c["what"] for c in fit["unexplained"]] == ["island"]
    desc["ignore"] = [cands[0].id]
    assert D.fit_description(desc, P, body, cands)["unexplained"] == []


def test_edge_reading_tells_round_from_chamfer_and_asks_when_it_cannot():
    d = np.repeat(np.arange(0.26, 7, 0.02), 20)
    rnd = np.where(d < 2, 2 - np.sqrt(np.maximum(4 - (2 - d) ** 2, 0)), 0.0)
    chm = np.maximum(2 - d, 0)
    assert D.edge_profile(d, rnd)["kind"] == "round" and abs(D.edge_profile(d, rnd)["round"] - 2) < 0.1
    assert D.edge_profile(d, chm)["kind"] == "chamfer" and abs(D.edge_profile(d, chm)["chamfer"] - 2) < 0.1
    assert D.edge_profile(d, np.zeros_like(d))["kind"] == "sharp"
    P, body, cands, fit = run(dice(), DIE)
    assert body.edge["kind"] == "chamfer" and fit["questions"] == []
    body.edge = dict(body.edge, kind="ambiguous")                             # as a scan that blurs the edge leaves it
    fit = D.fit_description(DIE, P, body, cands)
    assert any("rounded" in q and "chamfered" in q for q in fit["questions"])
    assert fit["body"]["edges"]["kind"] in ("round", "chamfer")              # still builds, with the better reading


def test_unknown_kind_is_refused():
    P, _ = cloud(slab().union(cq.Workplane("XY").rect(6, 6).extrude(13.5)), turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    with pytest.raises(ValueError):
        D.fit_description({"features": [{"kind": "wing", "candidates": "all"}]}, P, body, cands)


# ---- a plate with things standing on it, and a freeform top

def standing():
    """A 90 x 60 x 6 plate carrying a cone, a ball cap, a half-torus ring, a ramp, an oval dome and a chamfered post."""
    base = cq.Workplane("XY").box(90, 60, 6).translate((0, 0, 3))
    s = base.union(cq.Workplane("XY").add(cq.Solid.makeCone(8, 3, 12, pnt=cq.Vector(-30, 15, 6), dir=cq.Vector(0, 0, 1))))
    ball = cq.Workplane("XY").add(cq.Solid.makeSphere(10).translate(cq.Vector(0, 15, 2)))
    s = s.union(ball.cut(cq.Workplane("XY").box(40, 40, 40).translate((0, 15, -14))))
    ring = cq.Workplane("XZ").center(8, 6).circle(3).revolve(360, (-8, 0, 0), (-8, 1, 0)).translate((30, 15, 0))
    s = s.union(ring.cut(cq.Workplane("XY").box(40, 40, 6).translate((30, 15, 3)))).union(base)
    s = s.union(cq.Workplane("XZ").polyline([(-40, 6), (-20, 6), (-20, 16)]).close().extrude(-12).translate((0, -22, 0)))
    egg = cq.Solid.makeSphere(1.0).transformGeometry(cq.Matrix([[12, 0, 0, 5], [0, 7, 0, -15], [0, 0, 8, 6]]))
    s = s.union(cq.Workplane("XY").add(egg).cut(cq.Workplane("XY").box(60, 60, 20).translate((5, -15, -4))))
    return s.union(cq.Workplane("XY").center(32, -15).rect(12, 12).extrude(18).faces(">Z").edges().chamfer(2.5))


def test_the_body_is_the_plate_and_what_stands_on_it_is_measured_by_its_form():
    P, _ = cloud(standing(), turn=15.0, move=(10.0, 5.0))
    body = D.fit_body(P)
    assert np.allclose(body.size, [90, 60, 6], atol=0.15)                     # the plate, not the tallest thing on it
    cands = D.candidates(P, body)
    at = lambda x, y: min((c for c in cands if c.sort == "out"), key=lambda c: np.hypot(sum(c.a) / 2 - x, sum(c.b) / 2 - y)).id
    forms = {"cone": (-30, 15), "dome": (0, 15), "turned": (30, 15), "ramp": (-30, -16), "ellipsoid": (5, -15), "prism": (32, -15)}
    desc = {"object": "test plate", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": k, "kind": "boss", "form": k, "candidates": [at(*xy)]} for k, xy in forms.items()]}
    fit = D.fit_description(desc, P, body, cands)
    it = {f["name"]: f["items"][0] for f in fit["features"]}
    assert abs(it["cone"]["d"] - 16) < 0.3 and abs(it["cone"]["d_top"] - 6) < 0.3 and abs(it["cone"]["height"] - 12) < 0.2
    assert abs(it["dome"]["ball_r"] - 10) < 0.2 and abs(it["dome"]["height"] - 6) < 0.15
    assert abs(it["turned"]["height"] - 3) < 0.15 and abs(it["turned"]["d"] - 22) < 0.6
    assert abs(it["ramp"]["slope_deg"] - 26.57) < 0.5 and abs(it["ramp"]["outline"]["w"] - 20) < 0.5   # run on to its foot
    assert abs(2 * it["ellipsoid"]["b"] - 24) < 0.3 and abs(2 * it["ellipsoid"]["a"] - 14) < 0.3 and abs(it["ellipsoid"]["height"] - 8) < 0.15
    assert abs(it["prism"]["height"] - 12) < 0.1 and it["prism"]["top_edge"]["kind"] == "chamfer"
    assert abs(it["prism"]["top_edge"]["size"] - 2.5) < 0.3
    solid = D.build(fit)
    g = D.grade(solid, P)
    assert solid.isValid() and g["within2"] > 0.98 and fit["unexplained"] == []


def test_an_unknown_form_is_refused():
    P, _ = cloud(slab().union(cq.Workplane("XY").rect(6, 6).extrude(13.5)), turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    with pytest.raises(ValueError, match="form"):
        D.fit_description({"features": [{"kind": "boss", "form": "blob", "candidates": "all"}]}, P, body, D.candidates(P, body))


def test_a_freeform_top_is_measured_as_one_surface():
    rng = np.random.default_rng(0)
    top = lambda x, y: 10 + 2 * np.sin(x / 6) * np.cos(y / 5)
    xy = rng.uniform([-20, -15], [20, 15], (60000, 2))
    walls = []
    for _ in range(20000):
        e = rng.integers(4)
        x, y = [(-20, rng.uniform(-15, 15)), (20, rng.uniform(-15, 15)), (rng.uniform(-20, 20), -15), (rng.uniform(-20, 20), 15)][e]
        walls.append((x, y, rng.uniform(0.1, top(x, y))))
    P = np.r_[np.c_[xy, top(xy[:, 0], xy[:, 1])], np.array(walls)] + rng.normal(0, 0.03, (80000, 3))
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    desc = {"object": "wave", "body": {"shape": "box", "top": "freeform", "edges": {"kind": "sharp", "where": "top"}}, "features": []}
    fit = D.fit_description(desc, P, body, cands)
    assert abs(fit["body"]["top"]["high"] - fit["body"]["top"]["low"] - 4.0) < 0.4          # crest to trough
    assert all(c["face"] != "top" for c in fit["unexplained"])               # the surface is the top: nothing on it is a feature
    g = D.grade(D.build(fit), P)
    assert g["within2"] > 0.95
    flat = D.grade(D.build(D.fit_description(dict(desc, body={"shape": "box", "edges": {"kind": "sharp", "where": "top"}}), P, body, [])), P)
    assert flat["within2"] < 0.7                                              # a flat top does not explain it


def test_a_feature_is_measured_from_the_surface_it_stands_on():
    """A post standing in a wide 0.6 mm sag of the plate (a bowed print): its height is from the sag, not the plane."""
    s = cq.Workplane("XY").box(80, 50, 6).translate((0, 0, 3)).cut(cq.Workplane("XY").center(-20, 0).rect(22, 22).extrude(0.6).translate((0, 0, 5.4)))
    s = s.union(cq.Workplane("XY").center(-20, 0).rect(10, 10).extrude(15.4))                 # 10 above the sag's floor
    P, _ = cloud(s, turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    post = next(c for c in cands if c.sort == "out")
    desc = {"object": "x", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": "post", "kind": "boss", "form": "prism", "candidates": [post.id]}]}
    it = D.fit_description(desc, P, body, cands)["features"][0]["items"][0]
    assert abs(it["height"] - 10.0) < 0.15 and abs(it["ground"] + 0.6) < 0.15   # 9.4 above the plate's plane


def test_a_round_thing_seen_from_one_side_is_still_centred():
    s = cq.Workplane("XY").box(60, 40, 6).translate((0, 0, 3)).union(
        cq.Workplane("XY").add(cq.Solid.makeCone(9, 3, 14, pnt=cq.Vector(5, -3, 6), dir=cq.Vector(0, 0, 1))))
    P, _ = cloud(s, turn=0.0, move=(0.0, 0.0))
    shadow = (P[:, 0] < 5) & (P[:, 2] > 6.3) & (P[:, 2] < 12) & (np.hypot(P[:, 0] - 5, P[:, 1] + 3) < 10)
    P = P[~shadow]                                                            # the lower half of one side was never seen
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    desc = {"object": "x", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": "cone", "kind": "boss", "form": "cone", "candidates": [c.id for c in cands if c.sort == "out"][:1]}]}
    it = D.fit_description(desc, P, body, cands)["features"][0]["items"][0]
    assert np.hypot(it["c"][0] - 5, it["c"][1] + 3) < 0.15 and abs(it["d"] - 18) < 0.4


def test_each_side_face_sits_where_its_own_points_are():
    """A second, misplaced layer of points 0.5 mm inside one face (a pass that did not line up) does not move it."""
    P, _ = cloud(slab(rtop=0), turn=0.0, move=(0.0, 0.0))
    face = P[(P[:, 1] > 11.9) & (P[:, 2] > 2) & (P[:, 2] < 10) & (np.abs(P[:, 0]) < 15)]
    ghost = face[::4] - [0, 0.5, 0]
    body = D.fit_body(np.r_[P, ghost])
    assert abs(body.size[1] - 24.0) < 0.06 and abs(body.c[1]) < 0.04


def ring_part():
    """A plate with half a torus standing on it: ring radius 10, tube radius 4."""
    plate = cq.Workplane("XY").box(50, 40, 6).translate((0, 0, 3))
    return plate.union(cq.Workplane("XY").add(cq.Solid.makeTorus(10.0, 4.0).translate(cq.Vector(0, 0, 6))))


def test_a_turned_profile_is_a_curve_where_it_bends_and_keeps_its_corners():
    """2026-11-28: a torus came out as a stack of cones, and no note could change that."""
    t = np.radians(np.arange(0, 181, 15))
    arch = [[10 - 4 * np.cos(a), 4 * np.sin(a)] for a in t]                     # the tube's section, a point every 15 deg
    runs = D.profile_runs([[0.1, 0.0]] + arch)
    assert max(len(r) for r in runs) == len(arch)                               # one curve through the whole arch
    assert all(len(r) == 2 for r in D.profile_runs(arch, "straight"))
    step = [[0.1, 5.0], [6.0, 5.0], [6.0, 2.0], [9.0, 2.0], [9.0, 0.0]]         # a stepped knob: nothing to smooth
    assert all(len(r) == 2 for r in D.profile_runs(step))
    cham = [[0.1, 5.0], [5.0, 5.0], [6.0, 4.0], [6.0, 0.0]]                     # a chamfer is two corners, not a curve
    assert all(len(r) == 2 for r in D.profile_runs(cham))
    assert max(len(r) for r in D.profile_runs(cham, "smooth")) > 2


def test_a_ring_is_built_smooth_unless_it_is_said_to_be_straight():
    desc = lambda **k: {"object": "plate", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
                        "features": [dict({"name": "ring", "kind": "boss", "form": "turned", "candidates": "all"}, **k)]}
    P, body, cands, fit = run(ring_part(), desc(), turn=0.0, move=(0.0, 0.0))
    it = fit["features"][0]["items"][0]
    assert it["curve"] == "auto" and abs(it["height"] - 4.0) < 0.15
    smooth = D.build(fit)
    assert "smooth where it curves" in D.summary(fit)
    fit2 = D.fit_description(desc(curve="straight"), P, body, cands)
    faceted = D.build(fit2)
    assert "from straight lines" in D.summary(fit2)
    cones = lambda s: sum(f.geomType() == "CONE" for f in s.Faces())
    assert smooth.isValid() and faceted.isValid()
    assert cones(faceted) >= 6 and cones(smooth) <= 2                           # bands of cone against one curved face
    assert D.grade(smooth, P)["within2"] > 0.95


def test_a_posts_top_edge_is_what_the_description_says_it_is():
    post = cq.Workplane("XY").rect(14, 14).extrude(16).faces(">Z").edges().chamfer(2.0).translate((0, 0, 6))
    part = cq.Workplane("XY").box(50, 40, 6).translate((0, 0, 3)).union(post)
    desc = lambda **k: {"object": "plate", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
                        "features": [dict({"name": "post", "kind": "boss", "form": "prism", "outline": "rounded_rectangle",
                                           "candidates": "all"}, **k)]}
    P, body, cands, fit = run(part, desc(), turn=0.0, move=(0.0, 0.0))
    assert fit["features"][0]["items"][0]["top_edge"]["kind"] == "chamfer"      # the scan's own reading
    sharp = D.fit_description(desc(top_edge="sharp"), P, body, cands)["features"][0]["items"][0]
    assert "top_edge" not in sharp
    said = D.fit_description(desc(top_edge="round"), P, body, cands)
    te = said["features"][0]["items"][0]["top_edge"]
    assert te["kind"] == "round" and te["size"] > 1.0 and "top edge round" in D.summary(said)
    assert D.build(said).isValid()


def test_stray_points_do_not_join_things_and_a_stair_is_one_island_a_step():
    """From a real scan (2026-12-02): speckle above the plate joined three posts into one island and two ribs into
    another, strays over a hole made it an island, and a five-step stair was one island. Each is its own again."""
    plate = cq.Workplane("XY").box(80.0, 50.0, 8.0).translate((0, 0, 4.0))
    for x, h in ((-30, 12.0), (-20, 8.0), (-10, 4.0)):                         # a stair of three steps, side by side
        plate = plate.union(cq.Workplane("XY").center(x, 12).rect(10, 16).extrude(8 + h))
    for x in (5, 20):                                                           # two posts
        plate = plate.union(cq.Workplane("XY").center(x, -10).circle(4).extrude(8 + 10.0))
    plate = plate.union(cq.Workplane("XY").center(22, 14).sphere(7).translate((0, 0, 8)))     # a dome: curved, not stepped
    plate = plate.cut(cq.Workplane("XY").center(-25, -12).circle(4).extrude(30))
    P, _ = cloud(plate, turn=0.0, move=(0.0, 0.0), spacing=0.12)              # as dense as a scan: strays are the few
    rng = np.random.default_rng(3)
    speckle = np.c_[rng.uniform(-38, 38, 4000), rng.uniform(-23, 23, 4000), 8 + rng.uniform(0.4, 2.5, 4000)]
    over_hole = np.c_[rng.normal(-25, 1.2, 60), rng.normal(-12, 1.2, 60), 8 + rng.uniform(1, 4, 60)]
    P = np.r_[P, speckle, over_hole]
    body = D.fit_body(P)
    cands = [c for c in D.candidates(P, body) if c.face == "top"]
    islands = sorted((c for c in cands if c.sort == "out"), key=lambda c: c.depth)
    assert [round(c.depth) for c in islands] == [4, 7, 8, 10, 10, 12]          # three steps, the dome, two posts
    steps = [c for c in islands if round(c.depth) in (4, 8, 12)]
    assert all(abs((c.a[1] - c.a[0]) - 10) < 1.6 and c.flat_top > 0.7 for c in steps)
    dome = next(c for c in islands if round(c.depth) == 7)
    assert abs((dome.a[1] - dome.a[0]) - 14) < 1.6                              # whole: a curve is not a stair
    hole = [c for c in cands if c.sort == "in"]
    assert len(hole) == 1 and hole[0].empty > 0.7 and abs(sum(hole[0].a) / 2 + 25) < 1     # the strays over it are no island


# ---- a body that is no box: its outline measured at each height

def twisted(H=40.0, turn=60.0):
    """A column whose three-lobed outline turns and narrows up its height, with a flat top."""
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    wires = []
    for z in np.linspace(0, H, 9):
        r = (16 - 3 * np.sin(np.pi * z / H)) * (1 + 0.18 * np.cos(3 * (th - np.radians(turn) * z / H)))
        pts = [cq.Vector(a * np.cos(u), a * np.sin(u), z) for a, u in zip(r, th)]
        wires.append(cq.Wire.assembleEdges([cq.Edge.makeSpline(pts, periodic=True)]))
    return cq.Workplane("XY").add(cq.Solid.makeLoft(wires))


def test_a_twisted_column_is_a_body_of_sections_and_not_a_box():
    """2026-12-03: a twisted three-lobed column came out as a plain cylinder (31 % of the scan within 0.3 mm): the
    description could only say "box". As sections its outline is measured at each height and a skin drawn through."""
    desc = {"object": "twisted column", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}}, "features": []}
    P, body, cands, fit = run(twisted(), desc, spacing=0.2)
    box = D.grade(D.build(fit), P)
    desc["body"]["shape"] = "sections"
    fit = D.fit_description(desc, P, body, cands)
    sec = fit["body"]["sections"]
    assert sec["measured"] >= 10 and sec["miss"] < 0.1 and sec["r"][0] > 7.0 and sec["r"][1] < 23.0   # from the body's own centre
    assert fit["unexplained"] == []                                            # what the box's faces found is its wall
    solid = D.build(fit)
    g = D.grade(solid, P)
    assert solid.isValid() and g["within2"] > 0.95 and box["within2"] < 0.6
    assert abs(solid.BoundingBox().zlen - 40.0) < 0.3
    assert "a body of %d sections" % len(sec["z"]) in D.summary(fit, g)


def test_a_hole_in_the_top_of_a_body_of_sections_is_still_a_feature():
    part = twisted().cut(cq.Workplane("XY").circle(3.0).extrude(40.0))
    desc = {"object": "twisted column", "body": {"shape": "sections"}, "features": [{"name": "bore", "kind": "hole", "candidates": "all"}]}
    P, body, cands, fit = run(part, desc, spacing=0.2)
    items = fit["features"][0]["items"]
    assert len(items) == 1 and abs(items[0]["outline"]["d"] - 6.0) < 0.5
    solid = D.build(fit)
    assert solid.isValid() and not solid.isInside(cq.Vector(*body.world([*items[0]["outline"]["c"], 0.0])))


def test_a_body_with_too_little_wall_scanned_says_so():
    P, _ = cloud(twisted(), spacing=0.2)
    P = P[(P[:, 0] > 30.0) | (P[:, 2] > 39.5)]                                 # one side and the top only
    body = D.fit_body(P)
    with pytest.raises(ValueError, match="too little of the part's sides"):
        D.fit_description({"object": "x", "body": {"shape": "sections"}, "features": []}, P, body, D.candidates(P, body))


def test_a_freeform_top_that_falls_to_the_board_is_built_on_the_parts_own_outline():
    """2026-12-03: a wavy handle lying on the board failed with "the freeform top could not be cut into the body":
    its surface falls 12 mm from crest to edge, and the cut reached only as far above the surface as the crest is
    high. Its outline is an oval, not the box's rounded rectangle, so the surface is measured over the part's own."""
    M = cq.Matrix([[40.0, 0, 0, 0], [0, 13.0, 0, 0], [0, 0, 15.0, 0]])
    half = cq.Solid.makeSphere(1.0, angleDegrees1=0, angleDegrees2=90).transformGeometry(M)
    desc = {"object": "loaf", "body": {"shape": "box", "top": "freeform", "edges": {"kind": "round", "where": "all"}}, "features": []}
    P, body, cands, fit = run(cq.Workplane("XY").add(half), desc, spacing=0.2)
    top = fit["body"]["top"]
    assert top["high"] - top["low"] > 8.0 and len(top["outline"]) > 30
    xy = np.array(top["outline"])
    assert 76.0 < np.ptp(xy[:, 0]) < 81.0 and 23.0 < np.ptp(xy[:, 1]) < 27.0     # the oval, whatever the box measured
    assert top["falls"] > 0.2 and top["arches"]["measured"] > 20             # no side walls: arches across its length
    solid = D.build(fit)
    g = D.grade(solid, P)
    assert solid.isValid() and g["within2"] > 0.93 and g["far"] < 0.01
    assert "it falls to the board all round" in D.summary(fit, g)
    low = D.surface_samples(solid, spacing=0.3)
    low = low[(low[:, 2] > 0.3) & (low[:, 2] < 1.2)]                           # under what the board hides: still the
    q = body.local(low)                                                        # oval, not a wall set in from it
    assert np.median(np.abs(np.hypot(q[:, 0] / 40.0, q[:, 1] / 13.0) - 1.0)) < 0.03
    del top["arches"]                                                          # a part with side walls keeps its outline:
    walled = D.build(fit)                                                      # the same surface on an upright wall
    assert walled.isValid() and "outline: the part's own" in D.summary(fit)


def test_a_lobed_dome_described_as_sections_is_drawn_as_a_freeform_skin():
    """2026-12-04: a cloud of rounded lobes with no flat top was described as "sections". That body ends in a flat
    top, so the part was cut off level and 24% of the scan matched. A part with no flat top that comes down to the
    board all round is one freeform skin, whatever the description called it."""
    def lobe(x, y, a, b, c):
        M = cq.Matrix([[a, 0, 0, x], [0, b, 0, y], [0, 0, c, 0]])
        return cq.Solid.makeSphere(1.0, angleDegrees1=0, angleDegrees2=90).transformGeometry(M)
    cloud = lobe(-16.0, 0.0, 18.0, 14.0, 10.0).fuse(lobe(4.0, 3.0, 20.0, 17.0, 16.0)).fuse(lobe(22.0, -2.0, 14.0, 13.0, 9.0))
    desc = {"object": "cloud", "body": {"shape": "sections", "top": "flat", "edges": {"kind": "sharp", "where": "all"}},
            "features": []}
    P, body, cands, fit = run(cq.Workplane("XY").add(cloud), desc, spacing=0.2)
    assert fit["body"]["sections"] is None and fit["body"]["top"]["arches"]["measured"] > 15
    solid = D.build(fit)
    g = D.grade(solid, P)
    assert solid.isValid() and g["within2"] > 0.9 and g["far"] < 0.01
    assert "described as a body of sections, but it has no flat top" in D.summary(fit, g)
    assert fit["unexplained"] == []                                            # the skin is the whole part


def test_the_miss_map_says_where_the_model_is_off_and_which_way():
    """A boss the description left out: the scan stands outside the model there. The grade knows the side, the face
    picture letters the place and the text names face, place and direction; the model's mesh gets it as colour."""
    part = slab(rtop=0).union(cq.Workplane("XY").circle(4.0).extrude(3.0).translate((8.0, 0, 12.0)))
    desc = {"object": "plate", "body": {"shape": "box", "top": "flat", "edges": {"kind": "sharp", "where": "all"}}, "features": []}
    P, body, cands, fit = run(part, desc)
    solid = D.build(fit)
    g = D.grade(solid, P)
    on_boss = body.local(g["S"])[:, 2] > 12.0 / 2 + 1.0
    assert np.median(g["signed"][on_boss]) > 0.8 and abs(np.median(g["signed"][~on_boss])) < 0.1
    images, lines = D.miss_images(body, g)
    assert [name for name, _ in images] == list(body.faces)
    assert lines and lines[0].startswith("A: face top") and "outside the model" in lines[0] and "too small" in lines[0]
    a = [float(v) for v in lines[0].split("a from ")[1].split(",")[0].split(" to ")]
    assert a[0] < 8.0 < a[1] and a[1] - a[0] < 14.0                            # the boss, where it stands
    from scandalous.geometry.pick import refine
    V, F = refine(*D.mesh(solid)[:2], 0.5)                                       # as the app shows it
    e, rgb = D.miss_colours(V, F, g["S"])
    top = (V[:, 2] > 11.9) & (np.hypot(*(body.local(V)[:, :2] - [8.0, 0]).T) < 2.0)
    far = (V[:, 2] > 11.9) & (np.hypot(*(body.local(V)[:, :2] - [-12.0, 0]).T) < 4.0)
    assert top.any() and far.any()
    assert (rgb[far] == D.MISS_OK).all() and not (rgb[top] == D.MISS_OK).all(1).any()

    hole = slab(rtop=0).cut(cq.Workplane("XY").circle(4.0).extrude(4.0).translate((8.0, 0, 8.0)))
    P, body, cands, fit = run(hole, desc)
    g = D.grade(D.build(fit), P)
    lines = D.miss_images(body, g)[1]
    assert lines and "inside the model" in lines[0] and "too big" in lines[0]


def test_a_skin_follows_a_lobe_that_still_widens_at_the_board():
    """2026-12-04: a lobe that is less than half a ball keeps widening down to the board. The arches all met the
    board upright, so the skin turned vertical 4 mm up and stood 1.2 mm inside the scan: "blunted"."""
    cap = cq.Workplane("XY").sphere(30.0).translate((0, 0, -14.0)).intersect(
        cq.Workplane("XY").box(200, 200, 100, centered=(True, True, False))).val()        # a cap 16 high, 53 across
    M = cq.Matrix([[1.5, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    desc = {"object": "pebble", "body": {"shape": "box", "top": "freeform", "edges": {"kind": "round", "where": "all"}},
            "features": []}
    P, body, cands, fit = run(cq.Workplane("XY").add(cap.transformGeometry(M)), desc, spacing=0.2)
    assert fit["body"]["top"]["arches"]["measured"] > 20
    solid = D.build(fit)
    low = body.local(D.surface_samples(solid, spacing=0.3))
    low = low[(low[:, 2] > -8.0 + 0.3) & (low[:, 2] < -8.0 + 1.2) & (np.abs(low[:, 0]) < 20.0)]   # what the board hides
    true = np.sqrt(30.0 ** 2 - (low[:, 2] + 8.0 + 14.0) ** 2 - (low[:, 0] / 1.5) ** 2)       # the cap's half width there
    assert np.median(np.abs(np.abs(low[:, 1]) - true)) < 0.45                 # it was 1.1 mm inside


def test_a_registered_toy_kind_and_body_shape_are_picked_up_with_no_other_edit():
    """A new feature kind and a new body shape, registered by name, are found by fit_description, build and summary
    with no edit to any of those functions."""
    from scandalous.cad.describe.features import Kind, register

    @register
    class ToyFeature(Kind):
        name = "toy"
        sort = "out"

        def measure(self, body, f, c, d, notes, cands=()):
            return {"face": c.face, "c": [sum(c.a) / 2, sum(c.b) / 2], "notes": notes, "candidate": c.id}

        def build(self, f, it, feat, size=None):
            import cadquery as cq
            return cq.Workplane("XY").center(*it["c"]).circle(1.0).extrude(-1.0)

        def lines(self, feat, it):
            return ["    face %s: toy at (%+.2f, %+.2f)" % (it["face"], *it["c"])]

    @register
    class ToyBody(Kind):
        name = "toy_body"
        sort = "in"
        body = True

        def measure(self, body, f, c, d, notes, cands=()):
            return {}

        def build(self, f, it, feat, size=None):
            import cadquery as cq
            w, h, H = size
            return cq.Workplane("XY").box(w, h, H)

        def lines(self, feat, it):
            return []

        def fit_body(self, body, desc, cands, out):
            return None, None, set(), False

        def build_body(self, fit, body):
            import cadquery as cq
            w, h, H = body.size
            return cq.Workplane("XY").box(w, h, H)

        def body_lines(self, fit):
            return ["%s: a toy body" % fit["object"]]

    # fit_description accepts the new body shape and feature kind
    part = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5).edges("|Z").fillet(2.0))
    desc = {"object": "toy part", "body": {"shape": "toy_body"},
            "features": [{"name": "toy", "kind": "toy", "candidates": "all"}]}
    P, shape = cloud(part, turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    fit = D.fit_description(desc, P, body, cands)
    assert fit["body"]["size"] is not None
    assert fit["features"][0]["kind"] == "toy"
    assert fit["features"][0]["items"][0]["face"] == "top"

    # build picks up the new body shape and kind
    solid = D.build(fit)
    assert solid.isValid()

    # summary picks up the new body shape's lines and the new kind's lines
    text = D.summary(fit)
    assert "toy" in text
    assert "face top: toy at" in text
    assert "a toy body" in text
