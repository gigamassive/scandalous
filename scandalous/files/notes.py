# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Notes on a scan: what the user says about the part, pinned where it is about, and what the agent asks.

    n = Note(1, "all the edges are chamfered")                        # about the whole part
    n = Note(2, "a countersunk hole", at=(x, y, z))                   # pinned: a point in the scan's own frame, mm
    n = Note(3, "a hole", at=(x, y, z), region=[(x, y, z), ...], r=1.5)   # painted: the brush's points and radius
    q = Note(4, "Is this a button?", at=(x, y, z), kind="question")   # the agent asks; q.answer is the reply
    text, pictures = brief(notes, body, cands, frame)                 # what the recogniser is told; words(): the text
"""
import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Note:
    id: int
    text: str = ""              # the user's words; for a question, what the agent asks
    at: tuple = None            # a point on the scan (scan frame, mm); None = about the whole part
    kind: str = "note"          # "note" | "question"
    answer: str = ""            # the user's answer to a question
    used: bool = False          # the agent has taken it into the model
    region: list = None         # painted: points on the scan the brush touched (scan frame, mm); None = a pin only
    r: float = 0.0              # the brush's radius, mm

    def said(self):
        """What the user said here, if anything yet."""
        return (self.answer if self.kind == "question" else self.text).strip()

    def open(self):
        """Said, and not yet in the model: it goes to the agent with the next model."""
        return bool(self.said()) and not self.used


def thin(points, r, most=1500):
    """A painted region's points, one per cell of half the brush's radius: the same region with far fewer points."""
    P = np.asarray(points, float).reshape(-1, 3)
    _, first = np.unique(np.floor(P / max(0.5 * r, 0.05)).astype(np.int64), axis=0, return_index=True)
    P = P[np.sort(first)]
    return [tuple(round(float(v), 3) for v in p) for p in P[:: max(len(P) // most, 1)]]


def next_id(notes):
    return max([n.id for n in notes], default=0) + 1


def place(body, p):
    """A point in the board frame -> (face, a, b): the body's face it lies on and mm from that face's centre."""
    q = body.local(p)
    f = max(body.faces.values(), key=lambda f: float(q @ f.n) - f.half)
    return f.name, float(q @ f.a), float(q @ f.b)


def spot(body, face, a, b, out=0.0):
    """(face, a, b) -> the point in the board frame; `out` mm above the face."""
    f = body.faces[face]
    return body.world(f.n * (f.half + out) + f.a * a + f.b * b)


def painted(n, body, frame):
    """A painted note's region on the body -> (face, cells of that face's map), or None when it has no region. The
    face is the one most of the brush touched."""
    if not n.region:
        return None
    from scandalous.cad import describe as D
    c, B = frame
    q = body.local((np.asarray(n.region, float).reshape(-1, 3) - c) @ B)
    names = list(body.faces)
    out = np.stack([q @ body.faces[k].n - body.faces[k].half for k in names], axis=1)
    k = np.bincount(out.argmax(1), minlength=len(names)).argmax()
    f, on = body.faces[names[k]], out.argmax(1) == k
    m = D.painted_cells(f, q[on] @ f.a, q[on] @ f.b, n.r)
    return (f.name, m) if m.any() else None


def words(notes, body, frame, everything=False, cands=None, pictures=None):
    """The notes as the recogniser reads them, or None when there is nothing to say. Only notes not yet in the model,
    unless `everything` (a first model, which has no earlier description to stand on). With `cands`, each painted
    region is looked up in the scan: a candidate is made of it where the scan is not level (added to `cands`), and a
    close picture of it is appended to `pictures` as (caption, image)."""
    lines = []
    for n in notes:
        if not n.said() or (n.used and not everything):
            continue
        where = "about the whole part"
        reg = painted(n, body, frame) if cands is not None else None
        if reg is not None:
            where = _painted_words(n, body, cands, *reg, pictures)
        elif n.at is not None:
            c, B = frame
            where = "pinned on face %s at a = %.0f, b = %.0f mm" % place(body, (np.asarray(n.at, float) - c) @ B)
        if n.kind == "question":
            lines.append('Note %d, %s. You asked "%s" The user answers: %s' % (n.id, where, n.text, n.said()))
        else:
            lines.append("Note %d, %s: %s" % (n.id, where, n.said()))
    return "\n".join(["The user's notes:"] + lines) if lines else None


def _painted_words(n, body, cands, face, mask, pictures):
    from scandalous.cad import describe as D
    body.painted[n.id] = (face, mask)                                      # kept: a note may call its region noise
    c = D.candidate_in(body, cands, face, mask, n.id)
    g = D.region_reading(body, [k for k in cands if not k.note], face, mask)
    by_id = {k.id: k for k in cands}
    where = "painted on face %s, a from %.0f to %.0f, b from %.0f to %.0f mm" % (
        face, *(round(v) + 0.0 for v in g["a"] + g["b"]))
    level = lambda lo, hi: ("%.1f to %.1f mm below the face" % (lo, hi) if lo > -0.2 else
                            "%.1f to %.1f mm above the face" % (-hi, -lo) if hi < 0.2 else
                            "from %.1f mm above the face to %.1f mm below it" % (-lo, hi))
    seen = "nothing was seen" if g["depth"] is None else "the surface is " + level(*g["depth"])
    if g["depth"] is not None and g["unseen"] > 0.1:
        seen += ", %.0f%% of it not seen" % (100 * g["unseen"])
    where += ". In the scan there %s (just around it: %s)" % (
        seen, "level with the face" if abs(g["ground"]) < 0.2 else "%.1f mm %s the face" % (
            abs(g["ground"]), "below" if g["ground"] > 0 else "above"))
    if g["on"]:
        where += "; it lies on " + ", ".join("candidate %d (%s)" % (i, by_id[i].hint()) for i, _ in g["on"][:3])
    if c is not None:
        where += "; the painted region is candidate %d" % c.id
    if pictures is not None:
        img, lo, hi = D.note_image(body, cands, face, mask, "note %d, face %s" % (n.id, face))
        pictures.append(("Close view of the scan where note %d was painted (magenta outline). Colour is the level "
                         "below the face on this picture's own scale: yellow = %.1f mm, dark purple = %.1f mm, black "
                         "= nothing seen." % (n.id, lo, hi), img))
    return where


def brief(notes, body, cands, frame, everything=False):
    """What the recogniser is given about the notes: (text | None, [(caption, picture)]). Painted regions that are
    not level in the scan are added to `cands`."""
    pictures = []
    return words(notes, body, frame, everything, cands, pictures), pictures


def questions(result, frame):
    """What the agent asks after a model, each with the point it is about: [(text, point in the scan frame | None)].
    A question about a candidate sits on that candidate; one with no place is about the whole part."""
    body, c, B = result["body"], *frame
    by_id = {k.id: k for k in result["candidates"]}
    asked = {q["ask"]: q for q in result["description"].get("_asked", [])}
    out = []
    for text in result["fit"]["questions"]:
        q, p = asked.get(text, {}), None
        k = next((by_id[i] for i in q.get("candidates", []) if i in by_id), None)
        if k is not None and k.face in body.faces:
            p = spot(body, k.face, sum(k.a) / 2, sum(k.b) / 2, k.depth if k.sort == "out" and k.depth == k.depth else 0.0)
        elif q.get("at") and q["at"][0] in body.faces:
            p = spot(body, *q["at"])
        out.append((text, None if p is None else tuple(float(v) for v in p @ B.T + c)))
    return out


def rows(notes):
    """The notes as plain rows (what a file holds)."""
    return [asdict(n) for n in notes]


def from_rows(rows_):
    return [Note(**dict(d, at=None if d.get("at") is None else tuple(d["at"]),
                        region=[tuple(p) for p in d["region"]] if d.get("region") else None)) for d in rows_]


def save(path, notes):
    with open(path, "w") as f:
        json.dump(rows(notes), f, indent=1)


def load(path):
    with open(path) as f:
        return from_rows(json.load(f))
