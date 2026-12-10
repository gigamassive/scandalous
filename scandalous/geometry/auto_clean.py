# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic cleanup: which points are the object, which are stray. No instruction, no editing tools.

    new_scan, report = auto_clean(scan)

The points above the marker board (all points for an in-place scan) are split into connected groups. Geometry settles
the clear cases (the main object, tiny or rarely seen strays, groups right against the main one); the model looks at
renders of the rest (scandalous.ai.cleanup.cleanup_plan). Without a key, or if the call fails, a size rule decides and
the report says so. The marker board is never removed here: meshing cuts it and uses it to find the floor."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

BOARD_CUT = 1.5         # mm above the board where the object starts (as in mesh_scan)
CELL = 2.0              # mm, grouping distance
TINY = 50               # points: always stray
STRAY_SHARE = 0.005     # of the main group's points, with...
STRAY_FRAMES = 0.05     # ...this share of the frames or less: stray
JOIN_GAP = 3.0          # mm from the main group, with...
JOIN_FRAMES = 0.3       # ...this share of the frames or more: part of the object
FALLBACK_SHARE = 0.02   # without the model, an ambiguous group this small goes
MAX_ASK = 12            # ambiguous groups shown to the model, largest first; smaller ones fall back to the size rule

INSTRUCTION = (
    "This is a 3D scan of one object, made by sweeping a handheld scanner around it. Region {main} is the main "
    "object. The other numbered regions are groups of points that are not connected to it. Decide for each one "
    "whether it is part of the scanned object (keep) or something else: a stand or support, a hand, a cable, another "
    "item nearby, the background, or noise from reflections (remove). Grey points are the surface the object stands "
    "on; ignore them. Use the pictures and these facts per region (frames = share of the scanner's frames that saw "
    "it; gap = distance to the main object):\n{facts}\n"
    "Put region {main} in keep. Set clip to null. In the explanation, say in one short sentence what the object "
    "looks like and what you removed."
)


def _board_frame(scan):
    """(points in a frame with z up from the board, True) for a board scan, else (points as they are, False)."""
    P = np.asarray(scan["points"], float)
    board = np.asarray(scan.get("board", np.zeros(0)), float)
    if len(board) != 6:
        return P, False
    from scandalous.scanning.scan import board_frame
    c, n = board_frame(board)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return (P - c) @ np.stack([e1, np.cross(n, e1), n]).T, True


def groups(scan, cell=CELL, board_cut=BOARD_CUT):
    """-> (labels per point: 0 = board or below, 1.. = groups by falling size; points in the board frame;
    list of group dicts: label, point_count, frames, centroid, bbox_size, height)."""
    X, has_board = _board_frame(scan)
    labels = np.zeros(len(X), np.int32)
    above = X[:, 2] > board_cut if has_board else np.ones(len(X), bool)
    if not above.any():
        return labels, X, []
    Q = X[above]
    ijk = np.floor((Q - Q.min(0)) / cell).astype(np.int64)
    grid = np.zeros(tuple(ijk.max(0) + 1), bool)
    grid[tuple(ijk.T)] = True
    lab = ndimage.label(grid, np.ones((3, 3, 3), int))[0][tuple(ijk.T)]
    counts = np.bincount(lab)
    order = np.argsort(-counts)
    order = order[counts[order] > 0]
    rank = np.zeros(len(counts), np.int32)
    rank[order] = np.arange(1, len(order) + 1)
    labels[above] = rank[lab]
    fr = np.asarray(scan["frames"])[above] if "frames" in scan and len(scan["frames"]) == len(X) else None
    n_frames = len(np.unique(fr)) if fr is not None else 0
    out = []
    for k in range(1, len(order) + 1):
        m = rank[lab] == k
        G = Q[m]
        out.append({"label": k, "kind": "group", "point_count": int(m.sum()),
                    "frames": float(len(np.unique(fr[m])) / n_frames) if n_frames else 1.0,
                    "centroid": G.mean(0).tolist(), "bbox_size": np.ptp(G, axis=0).tolist(),
                    "height": [float(G[:, 2].min()), float(G[:, 2].max())]})
    return labels, X, out


def classify(labels, X, regions):
    """Geometry's verdict per group -> (main label, {label: "object" | "stray" | "unsure"}); adds 'gap' (mm to the
    main group) to each region."""
    if not regions:
        return None, {}
    main = max(regions, key=lambda r: r["point_count"] * r["frames"])
    M = X[labels == main["label"]]
    tree = cKDTree(M[:: max(1, len(M) // 100_000)])
    verdict = {main["label"]: "object"}
    main["gap"] = 0.0
    for r in regions:
        if r is main:
            continue
        G = X[labels == r["label"]]
        r["gap"] = float(tree.query(G[:: max(1, len(G) // 2000)])[0].min())
        share = r["point_count"] / main["point_count"]
        if r["point_count"] < TINY or (share < STRAY_SHARE and r["frames"] <= STRAY_FRAMES):
            verdict[r["label"]] = "stray"
        elif r["gap"] <= JOIN_GAP and r["frames"] >= JOIN_FRAMES:
            verdict[r["label"]] = "object"
        else:
            verdict[r["label"]] = "unsure"
    return main["label"], verdict


def _ask(X, labels, regions, main, ask, client):
    """Claude's verdict on the ambiguous groups -> ({label: "object" | "stray"}, explanation)."""
    from scandalous.ai.cleanup import cleanup_plan
    shown = np.isin(labels, [main] + ask) | (labels == 0)
    step = max(1, int(shown.sum()) // 400_000)
    idx = np.nonzero(shown)[0][::step]
    by = {r["label"]: r for r in regions}
    facts = "\n".join(
        f"- region {k}: {by[k]['point_count']:,} points, frames {by[k]['frames']:.0%}, "
        f"size {' x '.join(f'{v:.0f}' for v in by[k]['bbox_size'])} mm, gap {by[k]['gap']:.0f} mm, "
        f"height {by[k]['height'][0]:.0f} to {by[k]['height'][1]:.0f} mm above the surface" for k in [main] + ask)
    plan = cleanup_plan({"points": X[idx]}, labels[idx], [by[k] for k in [main] + ask],
                        INSTRUCTION.format(main=main, facts=facts), client=client)
    removed = set(plan.get("remove", [])) - {main}
    return {k: ("stray" if k in removed else "object") for k in ask}, plan.get("explanation", "")


def auto_clean(scan, client=None, use_model=True, log=print):
    """-> (scan without its stray groups, report).

    report: main, kept, removed (group labels), decided_by ({label: "geometry" | "model" | "size rule"}),
    asked_model, model_error, explanation (the model's words, or ""), removed_points, summary (one line for the user).
    client: an anthropic client, or None to make one from the environment when a key is set."""
    import os
    labels, X, regions = groups(scan)
    main, verdict = classify(labels, X, regions)
    report = {"main": main, "kept": [], "removed": [], "decided_by": {}, "asked_model": False, "model_error": None,
              "explanation": "", "removed_points": 0, "summary": "Nothing to clean up"}
    if main is None:
        return scan, report
    by = {r["label"]: r for r in regions}
    unsure = sorted((k for k, v in verdict.items() if v == "unsure"), key=lambda k: -by[k]["point_count"])
    decided = {k: "geometry" for k, v in verdict.items() if v != "unsure"}
    ask = unsure[:MAX_ASK]
    if ask and use_model and (client is not None or os.environ.get("ANTHROPIC_API_KEY")):
        log(f"asking the AI model about {len(ask)} group(s) that could be part of the object…")
        try:
            answers, report["explanation"] = _ask(X, labels, regions, main, ask, client)
            verdict.update(answers)
            decided.update({k: "model" for k in answers})
            report["asked_model"] = True
        except Exception as e:                      # the scan must never be lost to a failed call
            report["model_error"] = f"{type(e).__name__}: {e}"
            log(f"The AI model could not be asked ({report['model_error']}): using the size rule")
    for k in unsure:
        if verdict[k] == "unsure":
            small = by[k]["point_count"] < FALLBACK_SHARE * by[main]["point_count"]
            verdict[k], decided[k] = ("stray" if small else "object"), "size rule"
    report["kept"] = sorted(k for k, v in verdict.items() if v == "object")
    report["removed"] = sorted(k for k, v in verdict.items() if v == "stray")
    report["decided_by"] = decided
    drop = np.isin(labels, report["removed"])
    report["removed_points"] = int(drop.sum())
    n_model = sum(1 for k in report["removed"] if decided[k] == "model")
    kept_extra = len(report["kept"]) - 1
    bits = [f"removed {len(report['removed'])} stray group(s), {report['removed_points']:,} points"
            if report["removed"] else "no stray groups"]
    if kept_extra:
        bits.append(f"kept {kept_extra} separate part(s) with the object")
    if report["asked_model"]:
        bits.append(f"the AI model judged {len(ask)}" + (f", removing {n_model}" if n_model else ", keeping all"))
    elif unsure:
        bits.append(f"{len(unsure)} unclear group(s) decided by size" + (" (AI model unavailable)" if report["model_error"]
                                                                        else " (no API key)" if use_model else ""))
    report["summary"] = "Cleanup: " + "; ".join(bits) + (f". {report['explanation']}" if report["explanation"] else "")
    if not drop.any():
        return scan, report
    N = len(labels)
    out = {}
    for k, v in scan.items():
        a = np.asarray(v)
        out[k] = a[~drop] if (k not in ("board", "level", "markers") and a.ndim >= 1 and len(a) == N) else v
    return out, report
