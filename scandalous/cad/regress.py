# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every saved scan through to its CAD model again, against a baseline: does a change make any of them worse?

    rows = {name: replay(path) for each scan file}       # how well each model matches its scan now
    problems, notes = compare(baseline, rows)            # what got worse since the baseline was saved

A scan file (scandalous.files.scanfile) keeps the description the model gave for it; replaying it through the code as it
is (fit, build, grade) needs no API call, so the whole collection can be run after every change. The scans stay outside
git: tools/cad_regress.py runs this over the scans folder (scandalous.paths.SCANS)."""
import glob
import json
import os
import time

import numpy as np

from scandalous.files import scanfile

DROP = 0.02             # of the scan within 0.3 mm (and within 0.15 mm): a fall of more than this is a regression
FAR = 0.01              # of the scan more than 1 mm off: a rise of more than this is a regression


def scans(corpus):
    """The scans of a folder, by name -> path: every scan file (.scandalous, or .hxscan from an older version),
    and every scan an older version saved as loose files with a description beside it (NAME_scan.npz +
    NAME_description.json), given as NAME's path."""
    corpus = os.path.expanduser(corpus)
    found = {os.path.basename(p)[:-len(ext)]: p for ext in scanfile.EXTS
             for p in glob.glob(os.path.join(corpus, "*" + ext))}
    for p in glob.glob(os.path.join(corpus, "*_description.json")):
        base = p[:-len("_description.json")]
        if os.path.basename(base) not in found and os.path.exists(base + "_scan.npz"):
            found[os.path.basename(base)] = base
    return dict(sorted(found.items()))


def replay(path):
    """One scan file -> row: how its stored description measures with the code as it is. No API call.
    {"within", "within2", "median", "far", "points", "body", "seconds"} or {"error"}; {"skipped"} when the file has
    no description."""
    from scandalous.cad import describe as D
    from scandalous.files import notes as N
    from scandalous.files import scanfile as SF
    t0 = time.time()
    try:
        doc = SF.load(path) if path.endswith(scanfile.EXTS) else SF.from_loose(path)
        desc = (doc.get("cad") or {}).get("description")
        if not desc or not doc.get("scan"):
            return {"skipped": "no description in the file"}
        desc = desc.get("description", desc)                                  # as saved beside the STEP, or bare
        scan = doc["scan"]
        if doc.get("placement") is not None:
            scan = SF.placed(scan, doc.get("board"), doc["placement"])
        plane = next((scan[k] for k in ("board", "level") if np.size(scan.get(k, ())) == 6), ())    # in place: its level
        P, frame = D.to_board(scan["points"], plane)
        body = D.fit_body(P)
        cands = D.candidates(P, body)
        places = _places(cands)
        if doc.get("notes"):                                                  # painted notes: their regions and candidates
            N.brief(N.from_rows(doc["notes"]), body, cands, frame, everything=True)
        fit = D.fit_description({k: v for k, v in desc.items() if not k.startswith("_")}, P, body, cands)
        g = D.grade(D.build(fit), P)
        return {"within": round(g["within"], 4), "within2": round(g["within2"], 4), "median": round(g["median"], 4),
                "far": round(g["far"], 4), "points": int(g["points"]), "body": D.summary(fit).splitlines()[0][:160],
                "places": places,
                "seconds": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"error": "%s: %s" % (type(exc).__name__, exc), "seconds": round(time.time() - t0, 1)}


def _places(cands):
    """The candidates a description's numbers point at, as one short word: when the code finds other places on the
    part, a stored description no longer names what it named, and its replay says nothing about the model."""
    import hashlib
    rows = [(c.id, c.face, c.sort, round(sum(c.a) / 2), round(sum(c.b) / 2)) for c in cands]
    return "%d:%s" % (len(rows), hashlib.sha1(repr(rows).encode()).hexdigest()[:8])


def compare(base, now, drop=DROP, far=FAR):
    """Baseline rows against rows now -> (problems, notes): lists of lines. A problem is a scan that modelled before
    and fails now, or matches its scan less well by more than `drop`; a note is anything else worth reading (better,
    new, gone, still failing)."""
    problems, notes = [], []
    for name in sorted(set(base) | set(now)):
        b, n = base.get(name), now.get(name)
        if n is None:
            notes.append("%s: in the baseline, not run now" % name)
        elif b is None:
            notes.append("%s: new, not in the baseline (%s)" % (name, _one(n)))
        elif "skipped" in n or "skipped" in b:
            continue
        elif "error" in n and "error" not in b:
            problems.append("%s: modelled before (%s), fails now: %s" % (name, _one(b), n["error"]))
        elif "error" in n:
            notes.append("%s: still fails: %s" % (name, n["error"]))
        elif "error" in b:
            notes.append("%s: failed before, models now (%s)" % (name, _one(n)))
        else:
            if b.get("places") and n.get("places") and b["places"] != n["places"]:
                notes.append("%s: the places found on the part changed (%s -> %s candidates): its stored description may "
                             "name other places now, so model it again before trusting this row"
                             % (name, b["places"].split(":")[0], n["places"].split(":")[0]))
            worse = [k for k in ("within", "within2") if n[k] < b[k] - drop] + (["far"] if n["far"] > b["far"] + far else [])
            if worse:
                problems.append("%s: worse (%s): %s -> %s" % (name, ", ".join(worse), _one(b), _one(n)))
            elif any(n[k] > b[k] + drop for k in ("within", "within2")):
                notes.append("%s: better: %s -> %s" % (name, _one(b), _one(n)))
    return problems, notes


def _one(r):
    if "error" in r:
        return "error: %s" % r["error"]
    if "skipped" in r:
        return r["skipped"]
    return "%.0f%% within 0.15, %.0f%% within 0.3, %.1f%% beyond 1 mm" % (100 * r["within"], 100 * r["within2"], 100 * r["far"])


def table(rows):
    lines = ["%-24s %8s %8s %8s %8s  %s" % ("scan", "<0.15", "<0.3", "median", ">1 mm", "body")]
    for name, r in sorted(rows.items()):
        if "skipped" in r:
            lines.append("%-24s %s" % (name, r["skipped"]))
        elif "error" in r:
            lines.append("%-24s FAILED: %s" % (name, r["error"]))
        else:
            lines.append("%-24s %7.0f%% %7.0f%% %8.3f %7.1f%%  %s" % (name, 100 * r["within"], 100 * r["within2"], r["median"],
                                                                 100 * r["far"], r["body"]))
    return "\n".join(lines)


def load(path):
    with open(path) as f:
        return json.load(f)["scans"]


def save(path, rows, commit=""):
    with open(path, "w") as f:
        json.dump({"saved": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "commit": commit, "scans": rows}, f, indent=1,
                  default=lambda v: float(v) if isinstance(v, np.floating) else str(v))
