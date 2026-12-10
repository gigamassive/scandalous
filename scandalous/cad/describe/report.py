# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The report: the fit as lines of plain text. summary loops the registry: the body's shape and each feature kind
supply their own lines, and the shared parts (the body head, the rules, the questions, the grade) are the rest. The
per-kind line functions the registry calls are at the bottom."""
import numpy as np

from scandalous.cad.describe.body import DICE, FACES, OPPOSITE
from scandalous.cad.describe.features import kind


def summary(fit, g=None):
    """The fit as lines of plain text."""
    b = fit["body"]
    shape = b.get("shape", "box")
    k = kind(shape)
    out = k.body_lines(fit)
    for f in fit["features"]:
        head = "%s (%s) x %d" % (f["name"], f["kind"], len(f["items"]) + len(f.get("unseen", [])))
        k = kind(f["kind"])
        if k.head:
            head += k.head(f)
        out.append("  " + head)
        for it in f["items"]:
            out += k.lines(f, it)
    for r in fit["rules"]:
        out += ["  rule %s: %s" % (r["rule"], n) for n in r["notes"]]
    out += ["  NOT BUILT: " + q for q in fit.get("skipped", [])]
    out += ["  QUESTION: " + q for q in fit["questions"]]
    if fit["unexplained"]:
        out.append("  not named by the description: " + ", ".join("%d (%s, face %s, %s x %s mm)" % (
            c["id"], c["what"], c["face"], *c["size"]) for c in fit["unexplained"][:12]))
    if g:
        out.append("  scan against the solid: %.0f%% within 0.15 mm, %.0f%% within 0.3 mm, median %.3f mm, %.2f%% beyond 1 mm"
                   % (100 * g["within"], 100 * g["within2"], g["median"], 100 * g["far"]))
    return "\n".join(out)


def _apply_rule(rule, feats, body):
    name = rule["rule"]
    out = {"rule": name, "notes": []}
    feat = next((f for f in feats if f["name"] == rule.get("of")), None)
    if name == "dice_pips" and feat:
        its = feat["items"]
        g = float(np.median([abs(x) for it in its for x in it["c"] if abs(x) > 0.1 * min(body.size)]))
        keep = []
        for it in its:
            i, j = (int(round(x / g)) for x in it["c"])
            off = float(np.hypot(it["c"][0] - i * g, it["c"][1] - j * g))
            if off > 0.17 * g or max(abs(i), abs(j)) > 1:
                out["notes"].append("candidate %d on face %s is %.1f mm off the dice grid: noise, ignored"
                                    % (it["candidate"], it["face"], off))
                continue
            it["grid"], it["off_grid"] = [i, j], off
            it["c"] = [i * g, j * g]
            twin = next((o for o in keep if o["face"] == it["face"] and o["grid"] == [i, j]), None)
            if twin is None:
                keep.append(it)
            elif off < twin["off_grid"]:                                        # two pieces of one pip: one pip
                keep[keep.index(twin)] = it
        feat["items"], feat["pitch"] = keep, g
        count = {k: sum(it["face"] == k for it in keep) for k in FACES}
        for p, q in (("+x", "-x"), ("+y", "-y")):
            s = count[p] + count[q]
            out["notes"].append("faces %s and %s: %d + %d = %d%s" % (p, q, count[p], count[q], s,
                                                                     "" if s == 7 else " (a die has 7: check)"))
        n = 7 - count["top"]
        if 1 <= n <= 6:
            feat["unseen"] = [{"face": "bottom", "grid": list(ij), "c": [ij[0] * g, ij[1] * g]} for ij in DICE[n]]
            out["notes"].append("the bottom was never scanned: opposite the %d it has %d pip(s), added" % (count["top"], n))
        out["counts"] = count
    elif name == "half_turn":                                                   # about the axis through a pair of side faces
        axis = rule.get("axis", "y")
        centre = lambda it: it["outline"]["c"] if "outline" in it else it.get("c") or [sum(it["a"]) / 2, sum(it["b"]) / 2]
        for f in feats:
            for it in f["items"]:
                if it["face"] == "top":
                    continue
                partner = it["face"] if it["face"][1] == axis else OPPOSITE[it["face"]]
                others = [centre(o) for o in f["items"] if o["face"] == partner and o is not it]
                c = centre(it)
                gap = min([float(np.hypot(o[0] + c[0], o[1] + c[1])) for o in others] or
                          [float(np.hypot(2 * c[0], 2 * c[1])) if partner == it["face"] else np.inf])
                if gap > 0.5:
                    out["notes"].append("%s (candidate %d) is %.2f mm from where a half turn would put it"
                                        % (f["name"], it["candidate"], gap))
        if not out["notes"]:
            out["notes"].append("every feature is within 0.5 mm of its half-turn partner")
    return out


# ---------------------------------------------------------------- the per-kind lines the registry calls


def _what(feat, it):
    """The words for a feature item's shape, by its form or its outline."""
    if it.get("form") in ("cone", "dome", "turned", "ellipsoid"):
        what = {"cone": "cone d %.2f to %.2f, half angle %.1f deg" % (it.get("d", 0), it.get("d_top", 0), it.get("half_angle", 0)),
                "dome": "dome of ball r %.2f, d %.2f at the face" % (it.get("ball_r", 0), it.get("d", 0)),
                "turned": "turned, d %.2f, profile of %d points, built %s" % (
                    it.get("d", 0), len(it.get("profile", [])),
                    {"straight": "from straight lines", "smooth": "as one smooth curve"}.get(
                        it.get("curve"), "smooth where it curves, with corners where it turns sharply")),
                "ellipsoid": "oval dome %.2f x %.2f" % (2 * it.get("a", 0), 2 * it.get("b", 0))}[it["form"]]
        return ["    face %s: %s at (%+.2f, %+.2f) height %.2f%s" % (
            it["face"], what, *it["c"], it["height"], "  [miss %.3f]" % it["miss"] if "miss" in it else "")]
    if it.get("form") == "plate":
        p = it["plate"]
        return ["    face %s: plate %.2f thick, %.2f long, height %.2f, turned %.1f deg, leaning %.1f deg, outline of %d "
                "points%s  [miss %.3f]" % (it["face"], p["thickness"], p["length"], it["height"], p["turn"], p["lean"],
                                           len(p["outline"]), (", %d through" % len(p["openings"]) if p["openings"] else "")
                                           + (", edges %s %.2f" % (p["edge"]["kind"], p["edge"]["size"]) if p.get("edge") else ", edges sharp"),
                                           it["miss"])]
    if "outline" in it:
        o = it["outline"]
        dim = "d %.2f" % o["d"] if o["shape"] == "circle" else "%.2f x %.2f r %.2f" % (o["w"], o["h"], o["r"])
        extra = " height %.2f" % it["height"] if "height" in it else " depth %.2f" % it["depth"] if "depth" in it else ""
        if it.get("top_edge"):
            extra += ", top edge %s %.2f" % (it["top_edge"]["kind"], it["top_edge"]["size"])
        elif feat["kind"] == "boss" and it.get("form") == "prism":
            extra += ", top edge sharp"
        if it.get("form") == "ramp":
            extra += ", top sloping %.1f deg" % it["slope_deg"]
        return ["    face %s: %s at (%+.2f, %+.2f)%s  [miss %.3f]" % (it["face"], dim, *o["c"], extra, o["miss"])]
    if feat["kind"] == "notch":
        return ["    face %s: %.2f x %.2f, %.2f deep" % (it["face"], min(it["a"][1] - it["a"][0], 99),
                                                         it["b"][1] - it["b"][0], it["depth"])]
    return []


def boss_lines(feat, it):
    return _what(feat, it) + ["      note: " + n for n in it["notes"]]


def pocket_lines(feat, it):
    return _what(feat, it) + ["      note: " + n for n in it["notes"]]


def hole_lines(feat, it):
    return _what(feat, it) + ["      note: " + n for n in it["notes"]]


def slot_lines(feat, it):
    return _what(feat, it) + ["      note: " + n for n in it["notes"]]


def notch_lines(feat, it):
    return _what(feat, it) + ["      note: " + n for n in it["notes"]]


def dimple_lines(feat, it):
    return ["      note: " + n for n in it["notes"]]


def dimple_head(feat):
    """The feature-level words of a dimple's wall, from its measured shape."""
    if not feat.get("items"):
        return ""
    head = ": %s %.2f across, %.2f deep" % (feat["profile"], feat["d"], feat["depth"])
    if feat["profile"] != feat["described"]:
        head += " (described as a %s; the walls fit a %s better)" % (feat["described"], feat["profile"])
    if "pitch" in feat:
        head += ", on a %.2f mm grid" % feat["pitch"]
    return head
