# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The recogniser: the model looks at pictures of the scan and writes the description scandalous.cad.describe measures.

    result = model_scan(P, hint=None)        # the whole loop: describe, fit, build, grade, look again once
    result = revise(result, P, "there is a small dimple near the corner")       # the user's correction, in words

The model names; it does not measure. Its JSON answer is checked here before use: a candidate number that does not
exist, or a kind that does not suit the candidate, is refused. Its provider (scandalous.interfaces.provider) is sent
only pictures rendered from the scan, the candidates' sizes and the user's hint: no paths, no names, no key."""
import base64
import json

import numpy as np

from scandalous.cad import describe as D
from scandalous.interfaces import provider as MP
from scandalous.interfaces.provider import Provider, default_provider

# The body shapes and feature kinds come from the registry: adding one there adds it here with no edit.
BODY_SHAPES = tuple(k.name for k in D.kinds() if k.body)
KINDS = tuple(k.name for k in D.kinds() if not k.body)
SORT_OF = {k.name: k.sort for k in D.kinds() if not k.body}

SCHEMA = {
    "type": "object",
    "properties": {
        "seen": {"type": "string", "description": "Two or three sentences: what the object is and what its parts are"},
        "object": {"type": "string", "description": "A short name for the object, e.g. 'die' or 'phone, back up'"},
        "body": {"type": "string", "enum": list(BODY_SHAPES),
                 "description": "sections = the body is no box but stands up and ends in a flat top: a vase, a twisted or "
                                "sculpted column. Its outline is measured at each height. Not for a dome, a pebble "
                                "or lobes with no flat top: that is box with top freeform"},
        "surface": {"type": "string", "enum": ["as_scanned", "smooth"],
                    "description": "smooth = the user says the model's surface is rougher than the part's"},
        "noise_notes": {"type": "array", "items": {"type": "integer"},
                        "description": "Numbers of the user's painted notes whose region is scan noise to leave out"},
        "edges": {"type": "string", "enum": ["sharp", "round", "chamfer", "broken"],
                  "description": "The body's edges. 'broken' = not sharp, but round or chamfer cannot be told"},
        "edges_where": {"type": "string", "enum": ["top", "all"]},
        "top": {"type": "string", "enum": ["flat", "freeform"],
                "description": "freeform = the whole top is one smooth surface (a wave, a saddle, a dome, a cloud of "
                               "lobes), not a flat face"},
        "features": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "kind": {"type": "string", "enum": list(KINDS)},
                "form": {"type": "string", "enum": list(D.forms_of("boss")),
                         "description": "For boss: what it is; ignored for the others"},
                "outline": {"type": "string", "enum": ["circle", "rounded_rectangle"],
                            "description": "For a prism boss, pocket and slot; ignored for the others"},
                "profile": {"type": "string", "enum": ["cone", "ball"], "description": "For dimple; ignored otherwise"},
                "curve": {"type": "string", "enum": ["auto", "smooth", "straight"],
                          "description": "For a turned boss: how its profile is drawn; 'auto' unless you or the user know"},
                "top_edge": {"type": "string", "enum": ["measure", "sharp", "round", "chamfer"],
                             "description": "For a prism boss: its top edge; 'measure' unless you or the user know"},
                "all": {"type": "boolean", "description": "true = every candidate of the right sort not named elsewhere"},
                "candidates": {"type": "array", "items": {"type": "integer"},
                               "description": "Candidate numbers; empty when 'all' is true"},
                "at": {"type": "array", "description": "Places with no candidate number where this feature is; usually empty",
                       "items": {"type": "object", "properties": {
                           "face": {"type": "string", "enum": ["top", "+x", "-x", "+y", "-y"]},
                           "a": {"type": "number", "description": "mm from the face's centre along its picture's x"},
                           "b": {"type": "number", "description": "mm from the face's centre along its picture's y (up)"}},
                           "required": ["face", "a", "b"], "additionalProperties": False}},
            },
            "required": ["name", "kind", "form", "outline", "profile", "curve", "top_edge", "all", "candidates", "at"],
            "additionalProperties": False}},
        "rules": {"type": "array", "items": {
            "type": "object",
            "properties": {"rule": {"type": "string", "enum": ["dice_pips", "half_turn"]},
                           "of": {"type": "string", "description": "dice_pips: the name of the feature that is the pips"},
                           "axis": {"type": "string", "enum": ["x", "y"],
                                    "description": "half_turn: the horizontal axis the part turns about"}},
            "required": ["rule", "of", "axis"], "additionalProperties": False}},
        "ignore": {"type": "array", "items": {"type": "integer"},
                   "description": "Candidates that are noise, stickers, unseen areas or the part's condition"},
        "questions": {"type": "array", "description": "What you could not tell and the user should be asked", "items": {
            "type": "object",
            "properties": {"ask": {"type": "string", "description": "The question, short and in plain words"},
                           "candidates": {"type": "array", "items": {"type": "integer"},
                                          "description": "The candidates it is about; empty = the whole part"}},
            "required": ["ask", "candidates"], "additionalProperties": False}},
        "notes_used": {"type": "array", "items": {"type": "integer"},
                       "description": "Numbers of the user's notes this description acts on; empty when there are none"},
    },
    "required": ["seen", "object", "body", "surface", "noise_notes", "edges", "edges_where", "top", "features", "rules", "ignore", "questions", "notes_used"],
    "additionalProperties": False,
}

GUIDE = """You are the recogniser in a scan-to-CAD pipeline. A 3D scanner scanned a part lying on a board. Your job is
to say what the part IS and what each of its features IS, the way a person modelling it would before measuring
anything. Geometry code then measures what you name; you never give sizes.

What you are shown
- Three projections of the scan (from the front, the side and above), brighter where more points line up. Read them
  like a drawing: outlines, holes and slots that go through show clearly.
- One depth map per face of the part's bounding box (top, +x, -x, +y, -y; the bottom was on the board and never
  scanned). Grey: flat face. Dark grey band: the face's edges, not searched. Black: nothing was seen there.
  Blue: below the face, darker = deeper than 2 mm. Orange to yellow: standing out of the face, brighter = higher.
  Green numbers are candidates.
- Sometimes, one colour picture per face: the part's own colours as the scanner's colour camera saw them, laid out
  exactly like that face's depth map (same axes, same size), dark grey where no colour was seen. Use them to
  recognise what the object is and what its parts are (a label, a button, a lens, a change of material). Something
  that shows in colour and not in the depth map is print or a sticker: it is not a feature, and it can explain a
  candidate that is only noise. Shape comes from the depth maps; colour never gives a size.
- A table of the candidates: face, the code's guess at what it is, size and centre in mm (in that face's own axes,
  from its centre), depth or height, flat_top (islands: 1 = flat-topped), how much of it was seen, roundness
  (1 = a disc), whether it reaches the edge.

How to describe
- Body: a box. It is the block under everything: its top is the largest flat level seen from above (the code has
  already found it; the bounding box in the text is the body's). A thin plate with things standing on it is a body
  too, and every thing standing on it is a boss. Say what the body's edges are; say "broken" if they are not sharp but you cannot tell round from chamfer.
  "all" = every edge alike (a die); "top" = only the edges of the top face were treated.
- Body "sections": when the part is no box with things on it, and no plain round thing either: a vase, a twisted
  column, a sculpted handle, anything whose outline seen from above changes up its height (the projection from above
  then shows several outlines over each other, and the front and side views show walls that lean or curve). The code
  then measures the outline at one height after another and draws a smooth skin through them, with a flat top. The
  side faces' depth maps mean nothing for such a body, and candidates on them or at the top's rim are its wall, not
  features: put them in ignore and do not ask about them. Features on the flat top can still be named. Give edges
  "sharp" and top "flat". Use "box" for everything else, including a plain cylinder or a block with rounded corners.
  A sections body always ends in a flat top. A part with no flat top at all, whose surface comes down to the board
  all round (a dome, a pebble, a cloud or blob of rounded lobes, a handle lying on its side), is NOT sections though
  its outline changes with height: give body "box" and top "freeform". The code then draws one smooth skin over the
  whole part, sides included, down to the board.
- Noise the user points out. When a painted note says its region is noise, a bump, a nub or roughness that is not on
  the real part, put the note's number in noise_notes: the scan points under the paint are then left out and the
  surface runs past the place on what is around it. Saying so in `seen` changes nothing. This works for any painted
  note, whether or not its region became a candidate (if it did, the candidate also goes in ignore). When the user
  says the surface as a whole is too rough or uneven, set surface to "smooth": the body's skin is then evened out
  along its length. Both stay in force in later revisions: keep earlier noise_notes and "smooth" unless the user
  takes them back. A note about a real thing on the part is not noise.
- Miss maps. When you revise, you are shown your earlier model against the scan, face by face: grey where the model
  is within 0.15 mm of the scan, red where the scan stands outside the model (the model is too small, too flat or
  blunt there), blue where the scan is inside the model (the model is too big there, or something that should be cut
  was not), full colour at 1 mm, black where nothing was scanned. The largest such places are lettered and listed
  in the text. Use them: a red or blue patch where a candidate sits usually means that candidate was named wrongly
  or left out; colour spread over the whole body means the body's shape or top is the wrong kind; a patch the
  user's note points at is what the note is about. A thin coloured line along an edge is only the edge's rounding.
- Top: "flat" for almost everything. "freeform" only when the whole top of the body is one smooth continuous surface
  (an egg-crate wave, a saddle, a lens, a dome, several rounded lobes run together): it is then measured as a
  surface, and you list no features on the top face. When that surface also comes down to the board all round, it is
  the part's sides too, and it is drawn smooth all the way to the base: the board hides the last 1.5 mm of every
  scan, so a ragged or missing strip along the bottom edge is the scan's, not the part's.
  A flat plate with a dome on it is NOT freeform: that is a flat top with a dome boss.
- Features, one entry per kind of thing, listing the candidates that are instances of it:
    boss    something standing on a face. Say its form:
              prism      straight walls and a flat top (post, block, rib, pin, button)   outline: circle | rounded_rectangle
              cone       round, narrowing to a flat top or a point
              dome       a ball cap: hemisphere, button, lens
              turned     any other round shape, e.g. a ring or a knob: its profile is measured. `curve` says how
                         it is drawn: "auto" (a curve where it bends gently, a corner where it turns sharply),
                         "smooth" (one curve: a torus, a rounded knob) or "straight" (straight lines and corners
                         only: steps, chamfers). When the user says it should be smooth, or faceted, set this.
              ramp       a rectangular block whose top is a slope (a wedge)
              ellipsoid  an oval dome
              plate      a slab of one thickness standing on the face, whose shape is its outline seen from the side:
                         a web, a gusset, a blade, a bracket's upright, an anvil or hook shape cut from flat stock.
                         Say it when the thing is thin with two flat parallel sides and its outline is no circle or
                         rounded rectangle (it curves, tapers, overhangs the body, or has openings right through, as
                         the projections show). Its outline, openings, thickness, angle and edges are measured.
            A prism's `top_edge`: "measure" lets the scan decide; say "sharp", "round" or "chamfer" when you can
            tell or the user says (the scan then only gives the size). Things alike in form but not in top edge
            need separate entries.
            In the depth maps a boss is orange to yellow, brighter = higher: a flat-topped prism is one even colour
            (flat_top near 1 in the table), a cone or dome brightens towards its middle, a ramp brightens to one side.
            Things of the same form go in one entry; different forms need separate entries.
    pocket  a flat-bottomed recess                                          outline: circle | rounded_rectangle
    dimple  a round dent (a pip, a countersink)                             profile: cone | ball
    hole    a round cut straight through the part
    slot    a non-round cut straight through                                outline: rounded_rectangle
    notch   a rectangular cut in from an edge of the part
  A cut that goes through shows on two opposite faces: name the candidate on ONE of them and put the other in ignore.
  The same holds for one notch seen on two faces: name it on the face it is cut INTO (where it shows as a recess with
  a depth), ignore the other.
- A feature with no number. The search misses things that are small or faint. When the user tells you something is
  there, or you can see it in a picture, and it has no candidate number, give its place in the feature's `at`: the
  face, and how far from that face's centre it is in mm (a across the picture, b up it; the table's centres use the
  same axes, and each picture's title gives the face's size). The code looks within a few mm of that place. Leave
  `at` empty otherwise.
- Rules, only when you are confident the object follows them:
    dice_pips   the named dimples are dice pips: on a 3 x 3 grid per face, opposite faces add to 7, and the unseen
                bottom face is filled in. Dimples off the grid are dropped as noise.
    half_turn   the part looks the same turned half a turn about a horizontal axis (x or y). It is checked, not forced.
- Ignore: candidates that are not features of the object. Scanners leave these: small islands and dents of noise,
  round blank patches where marker stickers sat, areas the laser could not reach (often the foot of a side face, or
  the floor of a deep dent), broad shallow steps (under 1 mm, large, reaching an edge) that are the part's bow or a
  misaligned pass and not a feature. Judge by what the object is: a die has no islands; a phone has no dents.
- Every candidate must end up either in a feature or in ignore. If you cannot decide, ignore it and ask a question.
- Questions: anything a person would ask the user before modelling. Keep them short and concrete. Give the
  candidates a question is about, so it can be shown at that place on the part; none when it is about the whole part.
- The user's notes. The user can pin a note on the part or write one about the whole part; each has a number. A
  pinned note comes with its face and place in mm (a, b: the table's axes). The user knows the object: take a note
  as true. Find the candidate at that place; when there is none, give the place in the feature's `at`. A note may
  answer one of your questions: then drop the question. List in notes_used the number of every note you acted on.
- Painted notes. The user can also paint the region a note is about. You are then told the region's extent on its
  face, what the scan shows inside it and around it, and which candidates it lies on, and you get a close view of
  the scan there with the region outlined in magenta. Read the note against that view: the note says what the thing
  IS, the scan and the outline say WHERE and how big. Where the scan in the region is not level with what is around
  it, the region is itself a candidate (in the table: "painted by the user for note N", outlined in magenta on the
  face's map). Use that candidate for a feature the note says is there and that has no candidate of its own, e.g. a
  hole in the floor of a countersink or pocket: the search takes those as part of the dent they are in ("inside":
  the dent's number), and the hole is then a second feature at the same place, with the dent kept. The scanner often
  sees the table through such a hole, so a flat floor in the view may be what the user calls a hole: the user is
  right. When the note is about the thing the region was painted ON (this ring is smooth, this post's top is
  chamfered), act on that candidate and put the painted candidate in ignore."""


def _image(img):
    return MP.image_block(img)


def request_content(body, cands, hint=None, previous=None, report=None, pictures=(), colour=(), miss=None):
    """What is sent: pictures and text, as Messages API content blocks. `pictures` are close views of the regions the
    user painted for their notes, [(caption, BGR image)]; `colour` the faces in the part's own colours, [(face, BGR
    image)] from scandalous.cad.describe.colour_images. `miss` = (pictures, lines) from scandalous.cad.describe.miss_images for the model
    built from `previous`: where it is off the scan and which way."""
    content = [{"type": "text", "text": "Projections of the scan:"}, _image(D.projections(body))]
    for name, img in D.face_images(body, cands):
        content += [{"type": "text", "text": "Depth map of face %s:" % name}, _image(img)]
    for name, img in colour:
        content += [{"type": "text", "text": "Face %s in the part's own colours:" % name}, _image(img)]
    for caption, img in pictures:
        content += [{"type": "text", "text": caption}, _image(img)]
    if previous is not None and miss:
        for name, img in miss[0]:
            content += [{"type": "text", "text": "Miss map of face %s (your earlier model against the scan):" % name}, _image(img)]
    e = body.edge
    text = ["The part's bounding box is %.1f x %.1f x %.1f mm (x, y, z up)." % tuple(body.size),
            "Edge reading from the scan: %s (as a round r %.1f mm, as a chamfer %.1f mm)." % (e["kind"], e["round"], e["chamfer"]),
            "Candidates:", json.dumps([c.row() for c in cands])]
    if hint and previous is None:
        text.append("The user says: " + hint)
    if previous is not None:
        text += ["Your earlier description:", json.dumps(previous),
                 "What measuring it gave (notes, rule results, what was left unnamed, and how well the solid matches "
                 "the scan):", report or ""]
        if miss:
            text += ["Where that model is furthest off the scan (lettered on the miss maps):"] + (miss[1] or ["nowhere by more than 0.3 mm over an area worth naming"])
        if hint:
            text += ["The user has read this and corrects or adds to it, in their own words. They know the object: "
                     "take what they say as true, find the candidates it is about, and change only what it calls for. "
                     "If it answers one of your questions, drop that question.", "The user says: " + hint]
        else:
            text.append("Revise the description where this shows it was wrong or incomplete; keep what worked.")
    content.append({"type": "text", "text": "\n".join(text)})
    return content


def to_description(answer, cands, body=None):
    """Claude's answer -> the description scandalous.cad.describe takes. A candidate that does not exist, or one of a kind
    that does not suit it (an island named as a pocket), is left out of its feature and ignored, and a question says
    so: the rest of the model is still built. A place given in `at` is searched (needs `body`) and, if something is there, becomes a
    new candidate appended to `cands`; if nothing is, a question says so. "_asked" keeps what each question is about
    (candidates, or a place) and "_notes_used" which of the user's notes were acted on: for the app, not for the fit."""
    by_id = {c.id: c for c in cands}
    left, dropped = [], set()           # candidates taken out of a feature they do not suit; features left with none
    feats, asked = [], [{"ask": q, "candidates": []} if isinstance(q, str) else
                        {"ask": q["ask"], "candidates": [i for i in q["candidates"] if i in by_id]} for q in answer["questions"]]
    claimed = {i for f in answer["features"] for i in f["candidates"]}      # named by number: not also meant by a place
    for f in answer["features"]:
        kind = f["kind"]
        f = dict(f, candidates=list(f["candidates"]))
        for p in f.get("at", []) if body is not None else []:
            c = D.candidate_at(body, cands, p["face"], p["a"], p["b"], SORT_OF[kind], claimed=claimed)
            if c is None:
                asked.append({"ask": "I looked for the %s on face %s at (%.0f, %.0f) mm and the scan shows a flat face "
                                     "there. Where is it?" % (f["name"], p["face"], p["a"], p["b"]),
                              "candidates": [], "at": (p["face"], p["a"], p["b"])})
            else:
                by_id[c.id] = c
                if c.id not in f["candidates"]:
                    f["candidates"].append(c.id)
        for i in list(f["candidates"]):                    # one wrong number must not cost the whole model
            if i not in by_id:
                f["candidates"].remove(i)
                asked.append({"ask": "I counted a candidate %d in the %s, and the scan has none with that number. "
                                     "Is something missing from the model?" % (i, f["name"]), "candidates": []})
            elif by_id[i].sort != SORT_OF[kind]:
                f["candidates"].remove(i); left.append(i)
                asked.append({"ask": "I took number %d for a %s (%s), but the scan shows it %s the face. I left it "
                                     "out. What is it?" % (i, kind, f["name"], "standing above" if by_id[i].sort == "out"
                                                           else "going into"), "candidates": [i]})
        if not f["candidates"] and not f["all"]:
            dropped.add(f["name"])
            continue
        d = {"name": f["name"], "kind": kind, "candidates": "all" if f["all"] else list(f["candidates"])}
        if kind == "boss":
            d["form"] = f["form"]
            if f["form"] == "turned" and f.get("curve", "auto") != "auto":
                d["curve"] = f["curve"]
            if f["form"] == "prism" and f.get("top_edge", "measure") != "measure":
                d["top_edge"] = f["top_edge"]
        if kind in ("pocket", "slot") or (kind == "boss" and f["form"] == "prism"):
            d["outline"] = f["outline"]
        if kind == "dimple":
            d["profile"] = f["profile"]
        feats.append(d)
    rules = []
    for r in answer["rules"]:
        if r["rule"] == "dice_pips":
            if r["of"] in dropped:
                continue
            if r["of"] not in [f["name"] for f in feats]:
                raise ValueError("the dice_pips rule names %r, which is not a feature" % r["of"])
            rules.append({"rule": "dice_pips", "of": r["of"]})
        else:
            rules.append({"rule": "half_turn", "axis": r["axis"]})
    used = {i for f in feats if f["candidates"] != "all" for i in f["candidates"]}
    return {"object": answer["object"], "seen": answer["seen"],
            "body": {"shape": answer.get("body", "box"), "surface": answer.get("surface", "as_scanned"), "top": answer.get("top", "flat"),
                     "edges": {"kind": answer["edges"], "where": answer["edges_where"]}},
            "features": feats, "rules": rules, "noise": [int(n) for n in answer.get("noise_notes", [])],
            "ignore": [i for i in answer["ignore"] if i in by_id] + [i for i in left if i not in answer["ignore"] and i not in used],
            "questions": [q["ask"] for q in asked], "_asked": asked,
            "_notes_used": list(answer.get("notes_used", []))}


def write_description(body, cands, hint=None, previous=None, report=None, client=None, pictures=(), colour=(),
                      record=None, miss=None):
    """Ask the model for the description. -> the description dict, with "_usage", "_request_id" and "_provider"
    added. Raises RuntimeError when the model cannot be reached or refuses, ValueError when the answer cannot be
    used. `client` is a model provider (scandalous.interfaces.provider.Provider); None is the default one (Anthropic).
    `record`, a list, gets one entry for this call: what was sent, the answer as it came, and the error if it failed
    (see log_files)."""
    if client is None:
        client = default_provider()
    elif not isinstance(client, Provider):
        # a raw vendor client (anthropic.Anthropic or a test fake with .beta.messages): the default provider wraps it
        client = default_provider(client)

    if not client.capabilities.get("pictures", False):
        raise RuntimeError("the CAD model needs a model provider that takes pictures; '%s' does not" % client.name)
    if not client.capabilities.get("structured_output", False):
        raise RuntimeError("the CAD model needs a model provider with structured output; '%s' does not" % client.name)

    content = request_content(body, cands, hint, previous, report, pictures, colour, miss)
    entry = {"sent": content, "provider": client.name, "model": client.settings.get("model"),
             "candidates": [c.row() for c in cands]}
    if record is not None:
        record.append(entry)
    try:
        return _ask(client, content, cands, body, entry)
    except Exception as exc:
        entry["error"] = "%s: %s" % (type(exc).__name__, exc)
        raise


def _ask(provider, content, cands, body, entry):
    try:
        ans = provider.answer(content, schema=SCHEMA, system=GUIDE)
    except RuntimeError as exc:
        # could not reach the model, or it was refused: say so, the way the app already handles it
        raise RuntimeError("%s: %s" % (provider.name, exc)) from exc
    entry.update(request_id=ans.request_id, stop_reason=ans.stop_reason, served_by=ans.served_by,
                 usage=ans.usage, thinking=ans.thinking)
    if ans.stop_reason not in ("end_turn", None):
        raise RuntimeError("did not finish the description (stop_reason=%r, request %s)" % (ans.stop_reason, ans.request_id))
    if ans.text is None:
        raise RuntimeError("No text in the model's answer (request %s)" % ans.request_id)
    entry["answer"] = ans.text
    try:
        answer = json.loads(ans.text)
    except json.JSONDecodeError as exc:
        raise ValueError("the model's answer is not JSON: %s (request %s)" % (exc, ans.request_id)) from exc
    desc = to_description(answer, cands, body)
    entry["description"] = _clean(desc)
    desc["_usage"], desc["_request_id"], desc["_provider"] = ans.usage, ans.request_id, provider.name
    return desc


def log_files(record, info=None):
    """A record filled by write_description -> {file name: bytes}: for each call to Claude a folder with every picture
    sent (PNG), the text sent with the pictures' places marked, the answer as it came, the description made of it,
    what measuring it gave, and the error if there was one. `info` (a dict) goes in session.json with the totals."""
    out, calls = {}, []
    for n, e in enumerate(record, 1):
        d, lines, k = "call_%02d/" % n, [], 0
        for block in e["sent"]:
            if block["type"] == "text":
                lines.append(block["text"])
            else:
                k += 1
                caption = lines[-1] if lines else ""
                name = "%02d_%s.png" % (k, "".join(ch if ch.isalnum() else "_" for ch in caption[:40].replace("+", "plus ").replace("-", "minus "))
                                         .strip("_") or "picture")
                out[d + name] = base64.standard_b64decode(block["source"]["data"])
                lines.append("    [picture: %s]" % name)
        out[d + "sent.txt"] = "\n".join(lines).encode()
        for key, name in (("answer", "answer.json"), ("measured", "measured.txt"), ("error", "error.txt")):
            if e.get(key):
                out[d + name] = e[key].encode()
        if e.get("thinking"):
            out[d + "thinking.txt"] = "\n\n".join(e["thinking"]).encode()
        if e.get("description") is not None:
            out[d + "description.json"] = json.dumps(e["description"], indent=1).encode()
        out[d + "candidates.json"] = json.dumps(e["candidates"], indent=1).encode()
        calls.append({k: e.get(k) for k in ("provider", "model", "served_by", "request_id", "stop_reason", "usage", "error", "grade")}
                     | {"pictures": k, "questions": len((e.get("description") or {}).get("questions", []))})
    out["session.json"] = json.dumps(dict(info or {}, calls=calls), indent=1, default=str).encode()
    return out


def _clean(desc):
    return {k: v for k, v in desc.items() if not k.startswith("_")}


def _measure(desc, P, body, cands, record=None):
    """Fit, build and grade one description. -> the result dict model_scan and revise return."""
    try:
        fit = D.fit_description(_clean(desc), P, body, cands)
        solid = D.build(fit)
        g = D.grade(solid, P)
    except Exception as exc:
        if record:
            record[-1]["error"] = "measuring the description failed: %s: %s" % (type(exc).__name__, exc)
        raise
    if record:
        record[-1].update(measured=D.summary(fit, g), grade={k: v for k, v in g.items() if np.isscalar(v)})
    return {"description": desc, "fit": fit, "solid": solid, "grade": g, "summary": D.summary(fit, g), "body": body,
            "candidates": cands, "miss": D.miss_images(body, g)}


def model_scan(P, hint=None, client=None, rounds=2, log=lambda m: None, colours=None, record=None):
    """Scan points (board frame) -> description, fit, solid and grade. After the first fit Claude is shown what
    measuring gave and may revise once (rounds=2); the better-matching result is kept. `hint` is what the user says:
    words, or a function of the body and the candidates that gives them, alone or with pictures as (words, [(caption,
    image)]): notes pinned or painted on the part need the body to say where they are, and may add candidates.
    `colours` = (rgb, seen) for the points of P when the scan had a colour pass: the faces are then also shown in
    colour, and the result keeps those pictures ("colour") for revise. `record`: see write_description."""
    body = D.fit_body(P)
    cands = D.candidates(P, body)
    colour = D.colour_images(body, P, *colours) if colours is not None else []
    if callable(hint):
        hint = hint(body, cands)
    hint, pictures = hint if isinstance(hint, tuple) else (hint, ())
    best, desc, report, miss = None, None, None, None
    for n in range(rounds):
        desc = write_description(body, cands, hint, previous=_clean(desc) if desc else None, report=report, client=client,
                                 pictures=pictures, colour=colour, record=record, miss=miss)
        r = _measure(desc, P, body, cands, record)
        r["colour"] = colour
        report, miss = r["summary"], r["miss"]
        log("round %d: %s\n%s" % (n + 1, desc["seen"], report))
        if best is None or r["grade"]["within2"] > best["grade"]["within2"]:
            best = r
        if not r["fit"]["unexplained"] and not any(f["items"] == [] for f in r["fit"]["features"]):
            break                                                             # nothing left to look at again
    return best


def revise(result, P, words, client=None, pictures=(), record=None):
    """The user corrects or adds to the description in their own words; Claude rewrites it and it is measured again.
    The user's word stands: the new result is returned even if it matches the scan less well than the old one.
    `pictures`: close views of the regions the user painted, [(caption, image)]."""
    body, cands = result["body"], result["candidates"]
    desc = write_description(body, cands, hint=words, previous=_clean(result["description"]), report=result["summary"],
                             client=client, pictures=pictures, colour=result.get("colour", ()), record=record,
                             miss=result.get("miss"))
    return dict(_measure(desc, P, body, cands, record), colour=result.get("colour", ()))
