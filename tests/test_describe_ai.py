# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.cad.describe_ai: Claude writes the description. A fake client stands in for the API: no network, no key."""
import json
from types import SimpleNamespace

import cadquery as cq
import numpy as np
import pytest

from scandalous.cad import describe as D
from scandalous.cad import describe_ai as A
from test_describe import cloud, slab


def reply(answer, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=json.dumps(answer))],
                           usage=SimpleNamespace(input_tokens=1, output_tokens=1), _request_id="req-test")


class Client:
    """Returns the queued answers in turn and keeps what it was sent."""
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        a = self.answers.pop(0)
        return a if isinstance(a, SimpleNamespace) else reply(a)


def answer(features, ignore=(), rules=(), edges="round", where="top", questions=()):
    return {"seen": "a slab with a raised island", "object": "slab", "edges": edges, "edges_where": where, "top": "flat",
            "features": [dict({"form": "prism", "outline": "rounded_rectangle", "profile": "cone", "curve": "auto",
                               "top_edge": "measure", "all": False, "candidates": [], "at": []}, **f)
                         for f in features], "rules": list(rules), "ignore": list(ignore), "questions": list(questions)}


@pytest.fixture(scope="module")
def part():
    solid = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5).edges("|Z").fillet(2.0))
    P, _ = cloud(solid, turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    return P, body, D.candidates(P, body)


def test_request_carries_pictures_candidates_and_the_users_words(part):
    P, body, cands = part
    c = Client(answer([{"name": "island", "kind": "boss", "candidates": [1]}]))
    A.write_description(body, cands, hint="it is a lid", client=c)
    sent = c.sent[0]
    blocks = sent["messages"][0]["content"]
    assert sum(b["type"] == "image" for b in blocks) == 1 + len(body.faces)   # projections, then one per face
    text = blocks[-1]["text"]
    assert "The user says: it is a lid" in text and '"id": 1' in text
    assert sent["output_config"]["format"]["schema"] is A.SCHEMA and sent["system"] == A.GUIDE
    assert "/" not in text.replace("mm/", "")                                 # no paths leave the machine


def test_answer_becomes_a_description_the_fit_takes(part):
    P, body, cands = part
    desc = A.write_description(body, cands, client=Client(answer([{"name": "island", "kind": "boss", "candidates": [1]}])))
    assert desc["features"] == [{"name": "island", "kind": "boss", "candidates": [1], "form": "prism",
                                 "outline": "rounded_rectangle"}]
    assert desc["body"] == {"shape": "box", "surface": "as_scanned", "top": "flat", "edges": {"kind": "round", "where": "top"}}
    assert desc["_request_id"] == "req-test"
    fit = D.fit_description({k: v for k, v in desc.items() if not k.startswith("_")}, P, body, cands)
    assert abs(fit["features"][0]["items"][0]["height"] - 1.5) < 0.1


def test_a_candidate_that_does_not_suit_is_left_out_and_asked_about_and_the_rest_is_kept(part):
    P, body, cands = part
    desc = A.write_description(body, cands, client=Client(answer(
        [{"name": "island", "kind": "boss", "candidates": [99]}, {"name": "bore", "kind": "hole", "candidates": [1]}],
        rules=[{"rule": "dice_pips", "of": "bore", "axis": "x"}])))
    assert desc["features"] == [] and desc["object"] == "slab"       # the body is still described and built
    assert desc["rules"] == [] and desc["ignore"] == [1]
    asks = desc["_asked"]
    assert any("99" in q["ask"] and q["candidates"] == [] for q in asks)
    assert any("number 1 for a hole" in q["ask"] and "standing above" in q["ask"] and q["candidates"] == [1] for q in asks)
    D.fit_description({k: v for k, v in desc.items() if not k.startswith("_")}, P, body, cands)


def test_a_rule_about_something_that_is_not_a_feature_is_refused(part):
    P, body, cands = part
    with pytest.raises(ValueError, match="not a feature"):
        A.write_description(body, cands, client=Client(answer(
            [{"name": "island", "kind": "boss", "candidates": [1]}], rules=[{"rule": "dice_pips", "of": "pips", "axis": "x"}])))


def test_an_unfinished_answer_is_an_error(part):
    P, body, cands = part
    with pytest.raises(RuntimeError, match="did not finish"):
        A.write_description(body, cands, client=Client(reply({}, stop="refusal")))


def test_model_scan_looks_again_when_something_was_left_unnamed(part):
    P, body, cands = part
    first = answer([])                                                        # names nothing: the island is left over
    second = answer([{"name": "island", "kind": "boss", "candidates": [1]}])
    c = Client(first, second)
    r = A.model_scan(P, client=c, rounds=2)
    assert len(c.sent) == 2
    again = c.sent[1]["messages"][0]["content"][-1]["text"]
    assert "Your earlier description" in again and "not named by the description" in again
    assert r["description"]["features"][0]["name"] == "island" and r["grade"]["within2"] > 0.97
    assert r["solid"].isValid()


def test_model_scan_stops_when_everything_is_named(part):
    P, body, cands = part
    c = Client(answer([{"name": "island", "kind": "boss", "candidates": [1]}]))
    A.model_scan(P, client=c, rounds=2)
    assert len(c.sent) == 1


def test_edges_all_keeps_the_corners_own_radius():
    """A slab whose corners are r 3 and whose top edge is r 2, described as rounded all round: the corners stay r 3."""
    P, _ = cloud(slab(), turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    fit = D.fit_description({"object": "slab", "body": {"shape": "box", "edges": {"kind": "round", "where": "all"}},
                             "features": []}, P, body, [])
    top = P[P[:, 2] > 11]
    assert D.grade(D.build(fit), top)["within2"] > 0.98
    corner = P[(P[:, 0] > 17) & (P[:, 1] > 9) & (P[:, 2] > 3) & (P[:, 2] < 8)]
    d = D.grade(D.build(fit), corner)
    assert d["median"] < 0.1
    assert np.isfinite(d["median"])


def test_a_place_with_no_number_is_searched_and_becomes_a_candidate():
    """A 3 mm dimple is too small for the search. Pointed at, it is found, measured and built; pointed at a flat
    place, the answer is a question."""
    part = slab(rtop=0).cut(cq.Workplane("XY").add(cq.Solid.makeCone(1.5, 0, 1.5, pnt=cq.Vector(10, -5, 12), dir=cq.Vector(0, 0, -1))))
    P, _ = cloud(part, turn=0.0, move=(0.0, 0.0), spacing=0.15)
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    assert cands == []
    ask = lambda a, b: answer([{"name": "dimple", "kind": "dimple", "at": [{"face": "top", "a": a, "b": b}]}], edges="sharp")
    desc = A.write_description(body, cands, client=Client(ask(11.0, -4.0)))  # a millimetre or so off: still found
    assert len(cands) == 1 and desc["features"][0]["candidates"] == [cands[0].id] and desc["questions"] == []
    fit = D.fit_description({k: v for k, v in desc.items() if not k.startswith("_")}, P, body, cands)
    it = fit["features"][0]["items"][0]
    assert np.hypot(it["c"][0] - 10, it["c"][1] + 5) < 0.6 and D.build(fit).isValid()
    cands2 = []
    desc = A.write_description(body, cands2, client=Client(ask(-12.0, 6.0)))
    assert cands2 == [] and "flat face there" in desc["questions"][0]


def test_a_question_keeps_what_it_is_about_and_the_notes_acted_on_are_kept(part):
    """The app pins a question on the candidate it is about and marks the notes the agent used."""
    P, body, cands = part
    a = answer([{"name": "island", "kind": "boss", "candidates": [1]}],
               questions=[{"ask": "Is the island a button?", "candidates": [1, 99]}, {"ask": "What is it for?", "candidates": []}])
    a["notes_used"] = [2]
    desc = A.write_description(body, cands, client=Client(a))
    assert desc["questions"] == ["Is the island a button?", "What is it for?"]         # the fit still gets plain words
    assert desc["_asked"][0]["candidates"] == [1] and desc["_asked"][1]["candidates"] == []
    assert desc["_notes_used"] == [2]
    assert "notes_used" in A.SCHEMA["required"] and "note" in A.GUIDE.lower()


def test_model_scan_takes_the_users_words_from_the_body_when_given_a_function(part):
    """Notes pinned on the part can only say where they are once the body is known."""
    P, body, cands = part
    c = Client(answer([{"name": "island", "kind": "boss", "candidates": [1]}]))
    A.model_scan(P, hint=lambda b, cands: "the body is %.0f mm long" % b.size.max(), client=c)
    assert "The user says: the body is %.0f mm long" % body.size.max() in c.sent[0]["messages"][0]["content"][-1]["text"]


def test_painted_notes_and_colour_reach_claude_as_pictures_and_stay_for_a_revision(part):
    P, body, cands = part
    ok = answer([{"name": "island", "kind": "boss", "candidates": [1]}])
    close = [("Close view of the scan where note 3 was painted", np.zeros((40, 40, 3), np.uint8))]
    rgb = np.tile(np.array([200, 30, 30], np.uint8), (len(P), 1))               # a red part, every point seen in colour
    c = Client(ok, ok)
    r = A.model_scan(P, hint=lambda b, k: ("Note 3, painted on face top: a label", close), client=c,
                     colours=(rgb, np.ones(len(P), bool)))
    blocks = c.sent[0]["messages"][0]["content"]
    texts = [b["text"] for b in blocks if b["type"] == "text"]
    assert "Close view of the scan where note 3 was painted" in texts
    assert "Face top in the part's own colours:" in texts and len(r["colour"]) >= 1
    assert sum(b["type"] == "image" for b in blocks) == 1 + len(body.faces) + 1 + len(r["colour"])
    assert "The user says: Note 3, painted on face top: a label" in texts[-1]
    top = dict(r["colour"])["top"]
    mid = top[top.shape[0] // 2, top.shape[1] // 2]
    assert mid[2] > 150 and mid[0] < 80                                         # red, as BGR
    A.revise(r, P, "the island is a button", client=c)
    again = [b["text"] for b in c.sent[1]["messages"][0]["content"] if b["type"] == "text"]
    assert "Face top in the part's own colours:" in again                      # the colour is shown again


def test_a_scan_with_no_colour_sends_no_colour_pictures(part):
    P, body, cands = part
    assert D.colour_images(body, P, np.zeros((len(P), 3), np.uint8), np.zeros(len(P), bool)) == []


def test_how_a_ring_is_drawn_and_a_posts_top_edge_are_passed_on_only_when_said(part):
    P, body, cands = part
    said = A.to_description(answer([{"name": "ring", "kind": "boss", "form": "turned", "curve": "smooth", "candidates": [1]}]), cands)
    assert said["features"][0]["curve"] == "smooth" and "top_edge" not in said["features"][0]
    said = A.to_description(answer([{"name": "post", "kind": "boss", "top_edge": "chamfer", "candidates": [1]}]), cands)
    assert said["features"][0]["top_edge"] == "chamfer"
    plain = A.to_description(answer([{"name": "post", "kind": "boss", "candidates": [1]}]), cands)
    assert "top_edge" not in plain["features"][0] and "curve" not in plain["features"][0]
    feature = A.SCHEMA["properties"]["features"]["items"]
    assert {"curve", "top_edge"} <= set(feature["required"]) and "Painted notes" in A.GUIDE


def test_a_record_keeps_what_was_sent_and_what_came_back_as_files_to_read(part):
    """A poor model is looked into afterwards: every picture and the text sent, the answer, what measuring gave."""
    P, body, cands = part
    record = []
    good = answer([{"name": "island", "kind": "boss", "candidates": [1]}], questions=[{"ask": "Is it a button?", "candidates": [1]}])
    r = A.model_scan(P, hint="it is a lid", client=Client(good, good), record=record)
    assert r["grade"]["within2"] > 0.9 and len(record) >= 1
    files = A.log_files(record, {"scan": "hx_test"})
    sent = files["call_01/sent.txt"].decode()
    pictures = sorted(n for n in files if n.startswith("call_01/") and n.endswith(".png"))
    assert "The user says: it is a lid" in sent and "Candidates:" in sent
    assert len(pictures) >= 2 and all(files[n][:8] == b"\x89PNG\r\n\x1a\n" for n in pictures)
    assert all(n.split("/")[1] in sent for n in pictures)                      # the text says where each picture went
    assert json.loads(files["call_01/answer.json"])["object"] == "slab"
    assert json.loads(files["call_01/description.json"])["features"][0]["name"] == "island"
    assert b"island" in files["call_01/measured.txt"]
    session = json.loads(files["session.json"])
    assert session["scan"] == "hx_test" and session["calls"][0]["request_id"] == "req-test"
    assert session["calls"][0]["questions"] == 1 and session["calls"][0]["usage"] == {"input_tokens": 1, "output_tokens": 1}


def test_a_record_keeps_the_answer_that_could_not_be_used(part):
    P, body, cands = part
    record = []
    with pytest.raises(ValueError):
        A.model_scan(P, client=Client(SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="not json")], usage=None, _request_id="r")),
            record=record)
    files = A.log_files(record)
    assert files["call_01/answer.json"] == b"not json" and b"not JSON" in files["call_01/error.txt"]
    assert "not JSON" in json.loads(files["session.json"])["calls"][0]["error"]


def test_a_place_named_on_a_thing_already_found_means_that_thing(part):
    """From a real run (2026-12-02): Claude gave the place of each post and step, each place was on an island the
    search had found, and the answer was 'the scan shows a flat face there'."""
    P, body, cands = part
    at = [{"face": "top", "a": -9.0, "b": 3.0}, {"face": "top", "a": -8.0, "b": 2.5}]           # both on the island
    desc = A.write_description(body, cands, client=Client(answer([{"name": "pad", "kind": "boss", "candidates": [], "at": at}])))
    assert desc["features"][0]["candidates"] == [1] and desc["questions"] == []
    assert len(cands) == 1                                                       # nothing new was made of it


def test_a_body_that_is_no_box_is_passed_on_as_sections(part):
    P, body, cands = part
    a = dict(answer([], ignore=[c.id for c in cands]), body="sections")
    assert A.to_description(a, cands)["body"]["shape"] == "sections"
    assert A.to_description(answer([], ignore=[c.id for c in cands]), cands)["body"]["shape"] == "box"
    assert "sections" in A.SCHEMA["properties"]["body"]["enum"] and "body" in A.SCHEMA["required"]
    assert 'Body "sections"' in A.GUIDE


def test_noise_the_user_painted_and_a_smooth_surface_are_passed_on(part):
    """2026-12-03: four notes saying "this is noise, smooth it out" changed nothing: Claude agreed in words and had
    no way to say it to the fit."""
    P, body, cands = part
    a = dict(answer([], ignore=[c.id for c in cands]), surface="smooth", noise_notes=[4, 6])
    desc = A.to_description(a, cands)
    assert desc["body"]["surface"] == "smooth" and desc["noise"] == [4, 6]
    assert A.to_description(answer([], ignore=[c.id for c in cands]), cands)["noise"] == []
    assert {"surface", "noise_notes"} <= set(A.SCHEMA["required"]) and "noise_notes" in A.GUIDE


def test_a_revision_is_sent_the_miss_maps_of_the_model_it_revises():
    """The second look gets the earlier model against the scan as pictures and as words; the first look has none."""
    import numpy as np
    from scandalous.cad import describe as D
    rng = np.random.default_rng(0)
    xy = rng.uniform([-20, -12], [20, 12], (40000, 2))
    top = np.c_[xy, np.full(len(xy), 12.0)]
    side = np.c_[rng.uniform(-20, 20, 20000), np.full(20000, 12.0), rng.uniform(0, 12, 20000)]
    P = np.vstack([top, side, side * [1, -1, 1], np.c_[np.full(8000, 20.0), rng.uniform(-12, 12, 8000), rng.uniform(0, 12, 8000)],
                   np.c_[np.full(8000, -20.0), rng.uniform(-12, 12, 8000), rng.uniform(0, 12, 8000)]])
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    miss = ([("top", np.zeros((20, 30, 3), np.uint8))], ["A: face top, a from 4 to 12, b from -4 to 4 mm: the scan is 3.0 mm outside the model there (the model is too small, flat or blunt)"])
    first = A.request_content(body, cands, miss=miss)
    assert not any("Miss map" in b.get("text", "") for b in first)
    again = A.request_content(body, cands, previous={"object": "plate"}, report="r", miss=miss)
    texts = [b["text"] for b in again if b["type"] == "text"]
    assert "Miss map of face top (your earlier model against the scan):" in texts
    assert "A: face top, a from 4 to 12" in texts[-1] and "lettered on the miss maps" in texts[-1]
    assert "Miss maps." in A.GUIDE
