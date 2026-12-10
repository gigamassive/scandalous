# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fit: the description's words against the scan, measured. fit_description loops the registry over the body's
shape and its features, so a new kind or body shape is picked up with no edit here."""
import numpy as np

from scandalous.cad.describe.body import REACH, _cells
from scandalous.cad.describe.features import REGISTRY, kind, kinds, _pick
from scandalous.cad.describe.report import _apply_rule


def fit_description(desc, P, body, cands):
    """Measure every feature the description names. -> dict: body, features (each with its measurements and notes),
    rules (what each rule did or found), questions for the user, unexplained candidates."""
    ignore = set(desc.get("ignore", []))
    used, feats, questions = set(), [], list(desc.get("questions", []))
    edges = dict(desc.get("body", {}).get("edges", {"kind": "broken", "where": "top"}))
    e = body.edge
    if edges.get("kind", "broken") == "broken":
        edges["kind"] = e["kind"]
        if e["kind"] == "ambiguous":
            edges["kind"] = "round" if e["miss_round"] <= e["miss_chamfer"] else "chamfer"
            questions = [q for q in questions if not ("round" in q.lower() and "chamfer" in q.lower())]
            questions.insert(0, "Are the edges rounded (about r %.1f mm) or chamfered (about %.1f mm)? The scan fits both."
                             % (e["round"], e["chamfer"]))
    edges["size"] = e["round"] if edges["kind"] == "round" else e["chamfer"] if edges["kind"] == "chamfer" else 0.0
    top = sections = None
    smooth = desc.get("body", {}).get("surface", "as_scanned") == "smooth"
    whole, out, noise = body.Q, np.zeros(len(body.Q), bool), []
    for n in desc.get("noise", []):                                            # what the user painted as noise: its
        if n not in body.painted:                                              # points are not the part's
            noise.append("note %d was called noise but has no painted region: nothing was noise out for it" % n)
            continue
        f = body.faces[body.painted[n][0]]
        m = body.painted[n][1]
        ia, ib = _cells(f, whole @ f.a, whole @ f.b)
        ok = (ia >= 0) & (ia < m.shape[1]) & (ib >= 0) & (ib < m.shape[0])
        dep = f.half - whole @ f.n
        hit = np.zeros(len(whole), bool)
        hit[ok] = m[ib[ok], ia[ok]]
        hit &= (dep > -8.0) & (dep < REACH)
        out |= hit
        noise.append("the region painted for note %d is left out as noise: %d points" % (n, hit.sum()))
    shape = desc.get("body", {}).get("shape", "box")
    if shape not in [k.name for k in kinds() if k.body]:
        raise ValueError("unknown shape of body: %r" % shape)
    k = kind(shape)
    top, sections, taken, sharp = k.fit_body(body, desc.get("body", {}), cands, out)
    ignore |= taken                                                            # with what the description ignores
    shape = k.drawn_as(top, sections)
    if sections or sharp:
        edges.update(kind="sharp", size=0.0)                                   # the box's edge reading is not this body's
    for d in desc.get("features", []):
        k = kind(d["kind"]) if d["kind"] in REGISTRY else None
        if k is None or k.body:
            raise ValueError("unknown kind of feature: %r" % d["kind"])
        picked = [c for c in _pick(d, cands, (k.sort,)) if c.id not in ignore]
        if d.get("candidates", "all") == "all":
            picked = [c for c in picked if c.id not in used and not (set(c.same_as) & used)]
        items = []
        for c in picked:
            f, notes = body.faces[c.face], []
            items.append(k.measure(body, f, c, d, notes, cands))
            used.add(c.id)
        feat = {"name": d.get("name", d["kind"]), "kind": d["kind"], "items": items}
        if k.post and items:
            feat.update(k.post(feat, d))
        feats.append(feat)
    rules = [_apply_rule(r, feats, body) for r in desc.get("rules", [])]
    for f in feats:
        for it in f["items"]:
            it.pop("_prof", None)
    named = {it.get("candidate") for f in feats for it in f["items"]} | ignore
    covered = named | {s for c in cands if c.id in named for s in c.same_as}
    left = [c.row() for c in cands if c.id not in covered]
    return {"object": desc.get("object", ""), "body": {"shape": shape, "size": [float(v) for v in body.size], "rc": body.rc,
            "tilt": body.tilt, "edges": edges, "top": top, "sections": sections, "noise": noise,
            "smooth": smooth and bool(sections or (top or {}).get("arches"))}, "features": feats, "rules": rules, "questions": questions,
            "unexplained": left, "_body": body}
