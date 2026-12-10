# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""AI-guided scan cleanup through a model provider (scandalous.interfaces.provider).

    plan = cleanup_plan(scan, labels, regions, "keep only the dashboard")     # which regions to keep, remove or clip
    new_scan = apply_plan(scan, labels, regions, plan)                        # the scan with only the kept points

The plan's schema and the checks on the answer stay here, not in the provider. Privacy: only region renders (PNGs),
region summaries (JSON) and the user's instruction are sent; no file path, hostname or email leaves this machine.
"""
import json

import numpy as np

from scandalous.agent.render import render_regions
from scandalous.interfaces.provider import Provider, default_provider, image_block

_RENDER_VIEWS = ["top", "front", "side", "iso"]
_RENDER_SIZE = 768

# ---------------------------------------------------------------------------
# Output JSON schema
# ---------------------------------------------------------------------------

_CLIP_BY_REGION = {
    "type": "object",
    "properties": {
        "from_region": {"type": "integer",
                        "description": "Label of a plane region whose plane is used as the clip plane"},
        "keep": {"type": "string", "enum": ["above", "below"],
                 "description": "Which side to keep (above = in the direction of the plane normal)"},
    },
    "required": ["from_region"],
    "additionalProperties": False,
}

_CLIP_BY_POINTS = {
    "type": "object",
    "properties": {
        "points": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "number"},
            },
            "description": "Exactly three [x,y,z] points (mm) that define the clip plane",
        },
        "keep": {"type": "string", "enum": ["above", "below"],
                 "description": "Which side to keep"},
    },
    "required": ["points"],
    "additionalProperties": False,
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "keep": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Region labels to keep unchanged",
        },
        "remove": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Region labels to remove entirely",
        },
        "clip": {
            "anyOf": [                      # the API's structured outputs take anyOf, not oneOf (HTTP 400)
                {"type": "null"},
                _CLIP_BY_REGION,
                _CLIP_BY_POINTS,
            ],
            "description": "Optional clip plane: null means no clipping",
        },
        "explanation": {
            "type": "string",
            "description": "Brief human-readable explanation of the cleanup plan",
        },
    },
    "required": ["keep", "remove", "clip", "explanation"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _region_summaries(regions):
    """Return a compact, JSON-serialisable list of region summaries (no file paths)."""
    out = []
    for r in regions:
        s = {
            "label": r["label"],
            "kind": r["kind"],
            "point_count": r["point_count"],
            "centroid_mm": [round(x, 1) for x in r["centroid"]],
            "bbox_size_mm": [round(x, 1) for x in r["bbox_size"]],
        }
        if "plane_normal" in r:
            s["plane_normal"] = [round(x, 4) for x in r["plane_normal"]]
            s["plane_rms_mm"] = round(r["plane_rms"], 3)
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def cleanup_plan(scan, labels, regions, instruction, client=None):
    """Ask the model for a cleanup plan for a segmented scan.

    `scan` is a dict with 'points' (N,3) or the array itself; `labels` (N,) int32, 0 = unlabelled; `regions` the region
    dicts from scandalous.geometry.segment.segment(); `client` a Provider, or None for the default one. Returns
    {"keep": [labels], "remove": [labels], "clip": None | {"from_region": label, "keep": side} | {"points": three
    [x, y, z] in mm, "keep": side}, "explanation", "_request_id", "_usage", "_provider"}. Raises RuntimeError when the
    provider takes no pictures, the model cannot be reached or refuses, the answer is not JSON or has an unknown label.
    """
    # ---- the provider -----------------------------------------------------
    if client is None:
        client = default_provider()
    elif not isinstance(client, Provider):
        # a raw vendor client (anthropic.Anthropic or a test fake with .beta.messages): the default provider
        # wraps it, so its error mapping and the provider's name and model are used
        client = default_provider(client)

    if not client.capabilities.get("pictures", False):
        raise RuntimeError("AI-guided cleanup needs a model provider that takes pictures; '%s' does not" % client.name)

    valid_labels = {r["label"] for r in regions}

    # ---- render region images -------------------------------------------
    pngs = render_regions(scan, labels, views=_RENDER_VIEWS, size=_RENDER_SIZE)

    # ---- build message content ------------------------------------------
    content = []
    for view in _RENDER_VIEWS:
        if view in pngs:
            content.append(image_block(pngs[view]))

    summaries = _region_summaries(regions)
    text = (
        f"Instruction: {instruction}\n\n"
        f"Region summaries (all coordinates in mm):\n"
        f"{json.dumps(summaries, indent=2)}\n\n"
        "Return a cleanup plan.  'keep' and 'remove' are lists of integer region labels "
        "from the summaries above.  'clip' is null (no clipping), "
        '{"from_region": <label>} to clip at a plane region\'s plane, '
        'or {"points": [[x,y,z],[x,y,z],[x,y,z]]} for a plane defined by three mm coordinates.  '
        "Add a \"keep\" field (\"above\" or \"below\") to any clip object to specify which side to keep.  "
        "'explanation' is a short human-readable description of what you are doing and why."
    )
    content.append({"type": "text", "text": text})

    # ---- ask the model ----------------------------------------------------
    answer = client.answer(content, schema=OUTPUT_SCHEMA)
    request_id = answer.request_id
    usage = answer.usage

    # ---- the answer must have finished and have a text block ------------
    if answer.stop_reason not in ("end_turn", None):
        raise RuntimeError(
            f"refused the request (stop_reason={answer.stop_reason!r}).  {answer.explanation or ''}"
            f"Request ID: {request_id}"
        )
    if answer.text is None:
        raise RuntimeError(f"No text block in the model's response.  Request ID: {request_id}")

    # ---- parse JSON -----------------------------------------------------
    try:
        plan = json.loads(answer.text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Could not parse the model's response as JSON: {exc}.  "
            f"Request ID: {request_id}"
        ) from exc

    # ---- validate labels ------------------------------------------------
    for lbl in list(plan.get("keep", [])) + list(plan.get("remove", [])):
        if lbl not in valid_labels:
            raise RuntimeError(
                f"the model returned unknown region label {lbl}.  "
                f"Valid labels: {sorted(valid_labels)}.  Request ID: {request_id}"
            )
    clip = plan.get("clip")
    if isinstance(clip, dict) and "from_region" in clip:
        lbl = clip["from_region"]
        if lbl not in valid_labels:
            raise RuntimeError(
                f"the model returned unknown clip region label {lbl}.  "
                f"Valid labels: {sorted(valid_labels)}.  Request ID: {request_id}"
            )

    return {
        "keep": plan.get("keep", []),
        "remove": plan.get("remove", []),
        "clip": plan.get("clip"),
        "explanation": plan.get("explanation", ""),
        "_request_id": request_id,
        "_usage": usage,
        "_provider": client.name,
    }


# ---------------------------------------------------------------------------
# Apply a plan to a scan dict
# ---------------------------------------------------------------------------

def apply_plan(scan, labels, regions, plan):
    """The scan with a cleanup_plan result applied: a filtered copy.

    The regions in plan["remove"] go, and with plan["clip"] so do the points on the other side of its plane (`regions`
    gives the plane of a clip by region). `labels` is the (N,) segmentation of `scan`. Every per-point array of the
    scan (points, origins, frames, colours, ...) is trimmed alike; 'board' and 'level' are kept whole.
    """
    P = np.asarray(scan["points"])
    N = len(P)
    keep_mask = np.ones(N, bool)

    # remove listed regions
    remove_set = set(plan.get("remove", []))
    if remove_set:
        rl = np.asarray(labels, np.int32)
        keep_mask &= ~np.isin(rl, sorted(remove_set))

    # apply clip plane
    clip = plan.get("clip")
    if isinstance(clip, dict):
        keep_side = clip.get("keep", "above")
        if "from_region" in clip:
            reg_map = {r["label"]: r for r in regions}
            reg = reg_map.get(clip["from_region"])
            if reg is not None and "plane_point" in reg:
                point = np.asarray(reg["plane_point"], float)
                normal = np.asarray(reg["plane_normal"], float)
                dist = (P - point) @ normal
                keep_mask &= (dist >= 0) if keep_side == "above" else (dist <= 0)
        elif "points" in clip:
            pts3 = np.asarray(clip["points"], float)
            c = pts3.mean(0)
            normal = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0]).astype(float)
            nlen = float(np.linalg.norm(normal))
            if nlen > 1e-12:
                normal /= nlen
                dist = (P - c) @ normal
                keep_mask &= (dist >= 0) if keep_side == "above" else (dist <= 0)

    # filter all per-point arrays (same rule as scandalous.agent.tools._filter_scan)
    _plane_keys = {"board", "level"}
    new_scan = {}
    for k, v in scan.items():
        arr = np.asarray(v) if hasattr(v, "__len__") else v
        if (k not in _plane_keys
                and isinstance(arr, np.ndarray)
                and arr.ndim >= 1
                and len(arr) == N):
            new_scan[k] = arr[keep_mask]
        else:
            new_scan[k] = scan[k]
    return new_scan
