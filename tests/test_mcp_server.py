# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import base64
import json
import subprocess
import sys

import anyio
import numpy as np
from mcp import Client

from scandalous.agent import REGISTRY
from scandalous.agent.mcp_server import build_server

BOX = np.array([40.0, 20.0, 10.0])


def box_server(tmp_path):
    server = build_server(str(tmp_path))
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * BOX
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                  [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    server.workspace.put("box", {"V": V, "F": F}, "test box")
    return server


def session(server, steps):
    """Run `steps(client)` against the server in-process, over the SDK's in-memory transport."""
    async def go():
        async with Client(server) as client:
            return await steps(client)
    return anyio.run(go)


def as_json(result):
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def test_tool_list_is_generated_from_the_registry(tmp_path):
    tools = session(build_server(str(tmp_path)), lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == set(REGISTRY)
    for t in tools:
        assert t.description == REGISTRY[t.name]["description"]
        assert t.input_schema["properties"] == REGISTRY[t.name]["input_schema"]["properties"]
        assert t.input_schema["required"] == REGISTRY[t.name]["input_schema"]["required"]


def test_object_info_and_measure_on_a_box(tmp_path):
    async def steps(c):
        return (await c.call_tool("object_info", {"name": "box"}),
                await c.call_tool("measure", {"name": "box", "mode": "extent", "axis": "x"}),
                await c.call_tool("measure", {"name": "box", "mode": "section", "point": [0, 0, 5], "normal": [0, 0, 1],
                                              "along": "y"}))
    info, extent, section = (as_json(r) for r in session(box_server(tmp_path), steps))
    assert np.allclose(info["size_mm"], BOX, atol=0.01) and info["closed"] is True
    assert abs(extent["length_mm"] - 40) < 0.01 and abs(section["width_mm"] - 20) < 0.01


def test_render_views_returns_image_content(tmp_path):
    res = session(box_server(tmp_path), lambda c: c.call_tool("render_views", {"name": "box", "views": ["top", "iso"],
                                                                               "size": 96}))
    assert not res.is_error
    assert json.loads(res.content[0].text)["views"] == ["top", "iso"]
    images = [b for b in res.content if b.type == "image"]
    assert len(images) == 2
    for img in images:
        assert img.mime_type == "image/png" and base64.b64decode(img.data)[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_failing_tool_is_an_error_result_and_the_server_keeps_working(tmp_path):
    async def steps(c):
        bad = await c.call_tool("measure", {"name": "no_such_object", "mode": "extent"})
        unknown = await c.call_tool("no_such_tool", {})
        after = await c.call_tool("list_objects", {})
        return bad, unknown, after
    bad, unknown, after = session(box_server(tmp_path), steps)
    assert bad.is_error and "no object named" in bad.content[0].text
    assert unknown.is_error
    assert [o["name"] for o in as_json(after)["objects"]] == ["box"]


def test_writes_stay_inside_the_workdir(tmp_path):
    work = tmp_path / "work"

    async def steps(c):
        return (await c.call_tool("save_stl", {"name": "box", "path": "../outside.stl"}),
                await c.call_tool("save_stl", {"name": "box", "path": str(tmp_path / "abs.stl")}),
                await c.call_tool("save_stl", {"name": "box", "path": "inside.stl"}))
    outside, absolute, inside = session(box_server(work), steps)
    assert outside.is_error and absolute.is_error and "outside" in outside.content[0].text
    assert not (tmp_path / "outside.stl").exists() and not (tmp_path / "abs.stl").exists()
    assert as_json(inside)["saved"] == str(work / "inside.stl") and (work / "inside.stl").exists()


def box_on_plane_scan():
    rng = np.random.default_rng(42)
    uv = rng.uniform(-100, 100, (8000, 2))
    nz = rng.normal(0, 0.05, 8000)
    ground = np.c_[uv[:, 0], uv[:, 1], nz].astype(np.float32)
    lo, hi = np.array([-20.0, -20.0, 10.0]), np.array([20.0, 20.0, 50.0])
    box_pts = []
    for axis in range(3):
        for val in (lo[axis], hi[axis]):
            n_face = 1200
            axes_other = [a for a in range(3) if a != axis]
            u = rng.uniform(lo[axes_other[0]], hi[axes_other[0]], n_face)
            v = rng.uniform(lo[axes_other[1]], hi[axes_other[1]], n_face)
            p = np.empty((n_face, 3))
            p[:, axis] = val
            p[:, axes_other[0]] = u
            p[:, axes_other[1]] = v
            box_pts.append(p)
    box_arr = np.vstack(box_pts).astype(np.float32)
    P = np.vstack([ground, box_arr])
    N = len(P)
    return {"points": P,
            "origins": (P + np.array([0, 0, 300], float)).astype(np.float32),
            "frames": np.arange(N, dtype=np.int32) // 100,
            "board": np.zeros(0)}


def bop_server(tmp_path):
    server = build_server(str(tmp_path))
    server.workspace.put("bop", box_on_plane_scan(), "test box-on-plane")
    return server


def test_segment_regions_returns_images_over_mcp(tmp_path):
    async def steps(c):
        return await c.call_tool("segment_regions", {"name": "bop", "views": ["top", "front"], "size": 96})
    res = session(bop_server(tmp_path), steps)
    assert not res.is_error, res.content[0].text
    meta = json.loads(res.content[0].text)
    assert meta["views"] == ["top", "front"]
    assert len(meta["regions"]) >= 2
    images = [b for b in res.content if b.type == "image"]
    assert len(images) == 2
    for img in images:
        assert img.mime_type == "image/png" and base64.b64decode(img.data)[:8] == b"\x89PNG\r\n\x1a\n"


def test_remove_then_keep_regions_and_undo_over_mcp(tmp_path):
    srv = bop_server(tmp_path)

    async def steps(c):
        seg = await c.call_tool("segment_regions", {"name": "bop", "views": ["top"], "size": 64})
        meta = json.loads(seg.content[0].text)
        plane_labels = [r["label"] for r in meta["regions"] if r["kind"] == "plane"]
        assert plane_labels, "no plane region found"
        # remove plane
        rm = await c.call_tool("remove_regions", {"name": "bop", "labels": [plane_labels[0]]})
        # undo
        ud = await c.call_tool("undo", {})
        # keep just the first region
        seg2 = await c.call_tool("segment_regions", {"name": "bop", "views": ["top"], "size": 64})
        meta2 = json.loads(seg2.content[0].text)
        first = meta2["regions"][0]["label"]
        kp = await c.call_tool("keep_regions", {"name": "bop", "labels": [first]})
        return seg, rm, ud, kp

    seg_r, rm_r, ud_r, kp_r = session(srv, steps)
    assert not seg_r.is_error
    assert not rm_r.is_error
    rm_meta = json.loads(rm_r.content[0].text)
    assert rm_meta["removed_points"] > 0
    assert not ud_r.is_error
    assert not kp_r.is_error


def test_clip_plane_from_points_over_mcp(tmp_path):
    srv = bop_server(tmp_path)

    async def steps(c):
        return await c.call_tool("clip_plane",
                                 {"name": "bop",
                                  "from": [[0, 0, 5], [10, 0, 5], [0, 10, 5]],
                                  "keep": "above"})

    res = session(srv, steps)
    assert not res.is_error, res.content[0].text
    meta = json.loads(res.content[0].text)
    assert meta["removed_points"] > 0


def test_region_tools_reject_meshes_over_mcp(tmp_path):
    async def steps(c):
        sr = await c.call_tool("segment_regions", {"name": "box"})
        kr = await c.call_tool("keep_regions", {"name": "box", "labels": [1]})
        rr = await c.call_tool("remove_regions", {"name": "box", "labels": [1]})
        cp = await c.call_tool("clip_plane", {"name": "box", "from": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]})
        return sr, kr, rr, cp

    sr, kr, rr, cp = session(box_server(tmp_path), steps)
    assert sr.is_error and "mesh" in sr.content[0].text
    assert kr.is_error and "mesh" in kr.content[0].text
    assert rr.is_error and "mesh" in rr.content[0].text
    assert cp.is_error and "mesh" in cp.content[0].text


def test_the_server_never_imports_the_scanner_drivers():
    code = ("import sys, scandalous.agent.mcp_server as S\n"
            "S.build_server(sys.argv[1])\n"
            "print(sorted(m for m in sys.modules if m.startswith('scandalous_plugins.drivers.einscan_hx')))\n")
    out = subprocess.run([sys.executable, "-c", code, "/tmp"], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
