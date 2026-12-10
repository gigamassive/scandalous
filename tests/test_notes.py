# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Notes on a scan (scandalous/files/notes.py): where a pinned note is on the body, what the recogniser is told, saving."""
import cadquery as cq
import numpy as np

from scandalous.cad import describe as D
from scandalous.files import notes as N
from test_describe import cloud, slab


def body_of(turn=0.0):
    P, _ = cloud(slab(), turn=turn, move=(0.0, 0.0))
    body = D.fit_body(P)
    return P, body, D.candidates(P, body)


FRAME = (np.array([40.0, -20.0, 300.0]), np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]))      # scan -> board


def test_a_point_on_the_body_is_named_by_its_face_and_place_and_back():
    _, body, _ = body_of(turn=20.0)
    for face in ("top", "+x", "-y"):
        p = N.spot(body, face, 3.0, -2.0)
        got = N.place(body, p)
        assert got[0] == face and abs(got[1] - 3.0) < 1e-6 and abs(got[2] + 2.0) < 1e-6


def test_the_recogniser_is_told_each_note_with_its_place():
    _, body, _ = body_of()
    at = tuple(D.from_board(N.spot(body, "top", 5.0, 4.0), FRAME))
    notes = [N.Note(1, "a countersunk hole", at=at), N.Note(2, "the edges are chamfered"),
             N.Note(3, "Is this a button?", at=at, kind="question", answer="yes"),
             N.Note(4, "What is it for?", kind="question"),                      # not answered: nothing to say
             N.Note(5, "already taken", used=True)]
    text = N.words(notes, body, FRAME)
    assert "Note 1, pinned on face top at a = 5, b = 4 mm: a countersunk hole" in text
    assert "Note 2, about the whole part: the edges are chamfered" in text
    assert 'You asked "Is this a button?" The user answers: yes' in text
    assert "Note 4" not in text and "Note 5" not in text
    assert "Note 5" in N.words(notes, body, FRAME, everything=True)             # a first model is told everything
    assert N.words([notes[3]], body, FRAME) is None


def test_a_question_about_a_candidate_is_pinned_on_it_and_the_rest_are_about_the_whole_part():
    P, body, cands = body_of()
    k = D.Candidate(7, "top", "in", (4.0, 8.0), (-3.0, -1.0), 8.0, 1.0, 1.0, 0.0, False)
    r = {"body": body, "candidates": cands + [k],
         "description": {"_asked": [{"ask": "Is 7 a pip?", "candidates": [7]},
                                    {"ask": "Where is the lug?", "candidates": [], "at": ("+x", 2.0, 1.0)}]},
         "fit": {"questions": ["Round or chamfered?", "Is 7 a pip?", "Where is the lug?"]}}
    got = dict(N.questions(r, FRAME))
    assert got["Round or chamfered?"] is None
    # a pinned point is read in the board frame the describe pair defines: scan frame -> board frame -> the body
    to = lambda p: (np.asarray(p, float) - FRAME[0]) @ FRAME[1]
    assert N.place(body, to(got["Is 7 a pip?"]))[0] == "top"
    f, a, b = N.place(body, to(got["Is 7 a pip?"]))
    assert abs(a - 6.0) < 1e-6 and abs(b + 2.0) < 1e-6
    assert N.place(body, to(got["Where is the lug?"]))[0] == "+x"


def test_notes_are_saved_and_read_back(tmp_path):
    notes = [N.Note(1, "a hole", at=(1.0, 2.0, 3.0), used=True), N.Note(2, "Flat?", kind="question", answer="yes")]
    N.save(str(tmp_path / "n.json"), notes)
    assert N.load(str(tmp_path / "n.json")) == notes and N.next_id(notes) == 3


def countersunk():
    """A slab with a countersink in its top and a 4 mm hole through the countersink's floor."""
    cone = cq.Solid.makeCone(6.0, 2.0, 4.0, pnt=cq.Vector(8, 2, 12), dir=cq.Vector(0, 0, -1))
    part = slab(rtop=0).cut(cq.Workplane("XY").add(cone)).cut(cq.Workplane("XY").center(8, 2).circle(2.0).extrude(12))
    P, _ = cloud(part, turn=0.0, move=(0.0, 0.0), spacing=0.15)
    body = D.fit_body(P)
    return P, body, D.candidates(P, body)


def brushed(body, a, b, rad, depth=0.0):
    """What a brush leaves: points on the top face around (a, b), `depth` mm below it, in the scan's frame."""
    f = body.faces["top"]
    t = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    q = [f.n * (f.half - depth) + f.a * (a + r * np.cos(u)) + f.b * (b + r * np.sin(u)) for r in (0.0, rad) for u in t]
    return [tuple(p) for p in D.from_board(body.world(np.array(q)), FRAME)]


def test_a_hole_painted_in_the_floor_of_a_countersink_can_be_named_and_is_measured():
    """2026-11-28: the search takes a countersink and the hole in its floor as one dent, so the hole had no number,
    and a place given for it was refused as flat. Painted, it is a candidate of its own inside the countersink."""
    P, body, cands = countersunk()
    assert len(cands) == 1 and cands[0].sort == "in"
    assert D.candidate_at(body, cands, "top", 8.0, 2.0, claimed=[1]) is None    # pointing at it finds nothing new
    n = N.Note(4, "a hole right through", region=brushed(body, 8.0, 2.0, 1.5, depth=4.0), r=1.0)
    text, pictures = N.brief([n], body, cands, FRAME)
    hole = cands[-1]
    assert len(cands) == 2 and hole.note == 4 and hole.inside == cands[0].id and hole.sort == "in"
    assert "Note 4, painted on face top, a from 5 to 11, b from 0 to 5 mm" in text
    assert "it lies on candidate 1 (dent)" in text and "the painted region is candidate 2: a hole right through" in text
    assert len(pictures) == 1 and "note 4" in pictures[0][0] and pictures[0][1].ndim == 3
    assert hole.row()["note"] == 4 and "painted by the user for note 4 inside candidate 1" in hole.row()["what"]
    N.brief([n], body, cands, FRAME)                                            # told again: not made twice
    assert len(cands) == 2
    desc = {"object": "slab", "body": {"shape": "box", "edges": {"kind": "sharp", "where": "top"}},
            "features": [{"name": "countersink", "kind": "dimple", "profile": "cone", "candidates": [1]},
                         {"name": "hole", "kind": "hole", "candidates": [2]}]}
    fit = D.fit_description(desc, P, body, cands)
    o = fit["features"][1]["items"][0]["outline"]
    assert abs(o["d"] - 4.0) < 0.8 and np.hypot(o["c"][0] - 8, o["c"][1] - 2) < 0.5
    solid = D.build(fit)
    assert solid.isValid() and not solid.isInside(cq.Vector(*body.world([8.0, 2.0, -3.0])))     # it goes through


def test_paint_on_a_level_place_makes_no_candidate_and_says_what_it_lies_on():
    P, body, cands = countersunk()
    flat = N.Note(1, "a label goes here", region=brushed(body, -10.0, -4.0, 1.5), r=1.0)
    wall = N.Note(2, "this countersink is 90 degrees", region=brushed(body, 4.0, 2.0, 0.5, depth=2.0), r=0.6)
    text, pictures = N.brief([flat, wall], body, cands, FRAME)
    assert "Note 1, painted on face top" in text and "the surface is 0.0 to 0.0 mm below the face" in text.replace("-0.0", "0.0")
    assert "Note 2" in text and "it lies on candidate 1 (dent)" in text.split("Note 2")[1]
    assert not any(c.note == 1 for c in cands) and len(pictures) == 2
    assert N.painted(N.Note(3, "x", at=(1.0, 2.0, 3.0)), body, FRAME) is None       # a pin has no region


def test_a_painted_region_is_thinned_and_kept_with_the_note(tmp_path):
    pts = [(0.01 * i, 0.0, 0.0) for i in range(1000)]                           # a 10 mm stroke, a point every 0.01 mm
    region = N.thin(pts, 1.0)
    assert 15 <= len(region) <= 25
    n = N.Note(1, "a slot", at=region[0], region=region, r=1.0)
    N.save(str(tmp_path / "n.json"), [n])
    assert N.load(str(tmp_path / "n.json")) == [n]


def test_a_region_painted_as_noise_is_left_out_of_the_bodys_skin():
    """2026-12-03: "this is noise, smooth it out", painted on a bump on a handle's side, changed nothing."""
    import cadquery as cq
    M = cq.Matrix([[40.0, 0, 0, 0], [0, 13.0, 0, 0], [0, 0, 15.0, 0]])
    loaf = cq.Workplane("XY").add(cq.Solid.makeSphere(1.0, angleDegrees1=0, angleDegrees2=90).transformGeometry(M))
    P, _ = cloud(loaf, turn=0.0, move=(0.0, 0.0), spacing=0.2)
    rng = np.random.default_rng(1)
    bump = np.c_[rng.uniform(8, 12, 1500), rng.uniform(-1, 1, 1500), np.full(1500, 17.5)]      # 2.5 mm over the crest
    P = np.vstack([P, bump])
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    desc = {"object": "loaf", "body": {"shape": "box", "top": "freeform"}, "features": [], "ignore": [c.id for c in cands]}
    crest = lambda solid: solid.BoundingBox().zmax
    with_bump = D.build(D.fit_description(desc, P, body, cands))
    assert crest(with_bump) > 16.0                                             # the skin follows the bump
    q = np.array([[x, y, 15.0] for x in np.arange(6.5, 13.6, 0.5) for y in np.arange(-2.5, 2.6, 0.5)])
    region = [tuple(p) for p in D.from_board(q, FRAME)]
    n = N.Note(3, "this bump is noise, smooth it out", region=region, r=1.0)
    text, _ = N.brief([n], body, cands, FRAME)
    assert body.painted[3][0] == "top" and "Note 3, painted on face top" in text
    fit = D.fit_description(dict(desc, noise=[3, 9], ignore=[c.id for c in cands]), P, body, cands)
    lines = D.summary(fit)
    assert "the region painted for note 3 is left out as noise" in lines and "note 9 was called noise but has no painted region" in lines
    assert crest(D.build(fit)) < 15.5                                          # and runs past it without
    smooth = D.fit_description(dict(desc, body=dict(desc["body"], surface="smooth")), P, body, cands)
    assert smooth["body"]["smooth"] and "evened out along the body" in D.summary(smooth)
