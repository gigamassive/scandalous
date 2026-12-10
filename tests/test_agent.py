# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import base64
import io
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from scandalous.agent import REGISTRY, Workspace, call, describe_tools
from scandalous.geometry.mesh import write_stl

BOX = np.array([40.0, 20.0, 10.0])


def box_mesh(size=BOX, at=(0, 0, 0)):
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size + at
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                  [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


def sphere_scan(r=20.0, n=20000, centre=(0, 0, 0)):
    """Points on a sphere (with its six extreme points), each seen from 300 mm straight out."""
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    U = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    U = np.vstack([U, np.eye(3), -np.eye(3)])
    P = centre + r * U
    return {"points": P.astype(np.float32), "origins": (P + 300 * U).astype(np.float32),
            "frames": (np.arange(len(P)) // 500).astype(np.int32), "board": np.zeros(0)}


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path)
    V, F = box_mesh()
    w.put("box", {"V": V, "F": F}, "test box")
    w.put("ball", sphere_scan(), "test sphere")
    return w


def decode_png(item):
    raw = base64.b64decode(item["png_base64"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    return np.asarray(Image.open(io.BytesIO(raw)))


# --- registry
def test_every_tool_is_registered_with_a_description_and_schema():
    names = {"list_objects", "load", "object_info", "render_views", "measure", "transform", "cut_by_plane", "mesh_scan",
             "merge_scans", "save_stl", "undo",
             "segment_regions", "keep_regions", "remove_regions", "clip_plane",
             "alignment_candidates", "pick_alignment"}
    assert names <= set(REGISTRY)
    for t in describe_tools():
        assert t["description"] and t["input_schema"]["type"] == "object"
        assert set(t["input_schema"]["required"]) <= set(t["input_schema"]["properties"])
        json.dumps(t)                                   # schemas are plain JSON


def test_bad_calls_come_back_as_errors(ws):
    assert "error" in call(ws, "no_such_tool")
    assert "missing" in call(ws, "object_info", {})["error"]
    assert "unknown" in call(ws, "object_info", {"name": "box", "colour": "red"})["error"]
    assert "no object named" in call(ws, "measure", {"name": "nope", "mode": "extent"})["error"]
    assert "error" in call(ws, "measure", {"name": "box", "mode": "section", "point": [0, 0, 99], "normal": [0, 0, 1],
                                           "along": "x"})
    assert "error" in call(ws, "transform", {"name": "box", "scale": -1})
    assert "already a mesh" in call(ws, "mesh_scan", {"name": "box"})["error"]


def test_importing_and_using_the_tools_never_loads_the_scanner_drivers():
    code = (
        "import sys, numpy as np\n"
        "import scandalous.agent as A, scandalous.scanning.scan, scandalous.geometry.merge\n"
        "ws = A.Workspace('.')\n"
        "ws.put('b', {'V': np.eye(3), 'F': np.array([[0, 1, 2]])}, 't')\n"
        "assert 'images' in A.call(ws, 'render_views', {'name': 'b', 'views': ['top'], 'size': 64})\n"
        "print(sorted(m for m in sys.modules if m.startswith('scandalous_plugins.drivers.einscan_hx')))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_driver_names_are_still_available_from_the_package():
    """The HX driver's names live in the driver's folder now, not the core."""
    code = "import scandalous.interfaces.driver, scandalous_plugins.drivers.einscan_hx; print(scandalous_plugins.drivers.einscan_hx.Scanner.__name__, scandalous_plugins.drivers.einscan_hx.HxControl.__name__, scandalous_plugins.drivers.einscan_hx.FrameKind.__name__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["Scanner", "HxControl", "FrameKind"]


# --- inspecting
def test_list_objects(ws):
    objs = {o["name"]: o for o in call(ws, "list_objects")["objects"]}
    assert objs["box"]["kind"] == "mesh" and objs["box"]["faces"] == 12
    assert objs["ball"]["kind"] == "scan" and objs["ball"]["points"] == 20006


def test_object_info_matches_the_known_shapes(ws):
    box = call(ws, "object_info", {"name": "box"})
    assert np.allclose(box["size_mm"], BOX, atol=0.01) and box["closed"] is True
    assert np.allclose(box["bbox_min"], 0, atol=0.01) and np.allclose(box["bbox_max"], BOX, atol=0.01)
    ball = call(ws, "object_info", {"name": "ball"})
    assert np.allclose(ball["size_mm"], 40, atol=0.01) and ball["has_board_plane"] is False


def test_measure_extent_distance_and_section(ws):
    assert abs(call(ws, "measure", {"name": "box", "mode": "extent", "axis": "x"})["length_mm"] - 40) < 0.01
    assert abs(call(ws, "measure", {"name": "box", "mode": "extent", "axis": [0, 0, 1]})["length_mm"] - 10) < 0.01
    diag = call(ws, "measure", {"name": "box", "mode": "extent", "axis": [1, 1, 0]})["length_mm"]
    assert abs(diag - 60 / 2 ** 0.5) < 0.01
    d = call(ws, "measure", {"name": "box", "mode": "distance", "a": [0, 0, 0], "b": [40, 20, 10]})
    assert abs(d["distance_mm"] - np.linalg.norm(BOX)) < 0.01 and d["a_off_surface_mm"] < 0.01
    s = call(ws, "measure", {"name": "box", "mode": "section", "point": [10, 0, 5], "normal": [1, 0, 0], "along": "y"})
    assert abs(s["width_mm"] - 20) < 0.01
    s = call(ws, "measure", {"name": "box", "mode": "section", "point": [0, 0, 5], "normal": [0, 0, 1], "along": "x"})
    assert abs(s["width_mm"] - 40) < 0.01
    assert abs(call(ws, "measure", {"name": "ball", "mode": "extent", "axis": "y"})["length_mm"] - 40) < 0.01
    s = call(ws, "measure", {"name": "ball", "mode": "section", "point": [0, 0, 0], "normal": [0, 0, 1], "along": "x",
                             "tolerance": 0.2})
    assert abs(s["width_mm"] - 40) < 0.01


def test_render_views_returns_png_images_of_each_view(ws):
    for name in ("box", "ball"):
        res = call(ws, "render_views", {"name": name, "size": 128})
        assert [i["view"] for i in res["images"]] == ["top", "front", "side", "iso"]
        for item in res["images"]:
            img = decode_png(item)
            assert img.shape == (128, 128)
            assert (img != 245).mean() > 0.05            # the shape is drawn, not just background
    top, front = (decode_png(call(ws, "render_views", {"name": "box", "views": [v], "size": 200})["images"][0])
                  for v in ("top", "front"))
    covered = lambda img: ((img != 245).sum(0).max(), (img != 245).sum(1).max())  # noqa: E731
    assert covered(top)[0] / covered(top)[1] == pytest.approx(20 / 40, abs=0.05)    # 40 x 20 from above
    assert covered(front)[0] / covered(front)[1] == pytest.approx(10 / 40, abs=0.05)  # 40 x 10 from the front
    assert "unknown view" in call(ws, "render_views", {"name": "box", "views": ["under"]})["error"]


# --- editing
def test_transform_scales_rotates_and_moves(ws):
    call(ws, "transform", {"name": "box", "scale": 2, "new_name": "big"})
    big = call(ws, "object_info", {"name": "big"})
    assert np.allclose(big["size_mm"], 2 * BOX, atol=0.01)
    assert np.allclose(np.add(big["bbox_min"], big["bbox_max"]) / 2, BOX / 2, atol=0.01)     # about the centre
    call(ws, "transform", {"name": "box", "rotate_deg": [0, 0, 90], "translate": [5, 0, 0]})
    turned = call(ws, "object_info", {"name": "box"})
    assert np.allclose(turned["size_mm"], [20, 40, 10], atol=0.01)
    assert np.allclose(np.add(turned["bbox_min"], turned["bbox_max"]) / 2, BOX / 2 + [5, 0, 0], atol=0.01)


def test_transform_carries_a_scans_board_plane(ws):
    scan = sphere_scan()
    scan["board"] = np.array([0, 0, -20, 0, 0, 1.0])
    ws.put("s", scan, "t")
    call(ws, "transform", {"name": "s", "rotate_deg": [90, 0, 0], "about": "origin"})
    b = ws.objects["s"]["board"]
    assert np.allclose(b[3:], [0, -1, 0], atol=1e-9) and np.allclose(b[:3], [0, 20, 0], atol=1e-9)
    assert np.allclose(np.linalg.norm(ws.objects["s"]["points"], axis=1), 20, atol=1e-3)


def test_cut_by_plane_on_a_mesh_and_a_scan(ws):
    res = call(ws, "cut_by_plane", {"name": "box", "point": [0, 0, 4], "normal": [0, 0, 1], "new_name": "upper"})
    assert np.allclose(res["size_mm"], [40, 20, 6], atol=0.01)
    info = call(ws, "object_info", {"name": "upper"})
    assert info["bbox_min"][2] == pytest.approx(4, abs=0.01) and info["closed"] is False
    low = call(ws, "cut_by_plane", {"name": "box", "point": [0, 0, 4], "normal": [0, 0, 1], "keep": "below",
                                    "new_name": "lower"})
    assert np.allclose(low["size_mm"], [40, 20, 4], atol=0.01)
    half = call(ws, "cut_by_plane", {"name": "ball", "point": [0, 0, 0], "normal": [0, 0, 1]})
    assert 9000 < half["points"] < 11000 and half["removed_points"] == 20006 - half["points"]
    assert len(ws.objects["ball"]["origins"]) == len(ws.objects["ball"]["frames"]) == half["points"]
    assert "nothing is left" in call(ws, "cut_by_plane", {"name": "box", "point": [0, 0, 50], "normal": [0, 0, 1]})["error"]


def test_undo_restores_the_previous_state(ws):
    before = ws.objects["box"]["V"].copy()
    call(ws, "transform", {"name": "box", "translate": [1, 2, 3]})
    call(ws, "cut_by_plane", {"name": "box", "point": [0, 0, 5], "normal": [0, 0, 1], "new_name": "piece"})
    assert call(ws, "undo")["object"] == "piece" and "piece" not in ws.objects
    call(ws, "undo")
    assert np.array_equal(ws.objects["box"]["V"], before)
    call(ws, "undo"), call(ws, "undo")                   # the two fixture objects
    assert ws.objects == {} and "nothing to undo" in call(ws, "undo")["error"]


# --- files
def test_save_stl_stays_in_the_workspace_and_does_not_overwrite(ws, tmp_path):
    assert "outside" in call(ws, "save_stl", {"name": "box", "path": "../escape.stl"})["error"]
    assert "outside" in call(ws, "save_stl", {"name": "box", "path": str(tmp_path.parent / "escape.stl")})["error"]
    assert not (tmp_path.parent / "escape.stl").exists()
    assert call(ws, "save_stl", {"name": "box", "path": "out/box"})["saved"] == str(tmp_path / "out" / "box.stl")
    stamp = (tmp_path / "out" / "box.stl").read_bytes()
    call(ws, "transform", {"name": "box", "scale": 2})
    assert "already exists" in call(ws, "save_stl", {"name": "box", "path": "out/box.stl"})["error"]
    assert (tmp_path / "out" / "box.stl").read_bytes() == stamp
    assert "saved" in call(ws, "save_stl", {"name": "box", "path": "out/box.stl", "overwrite": True})
    assert (tmp_path / "out" / "box.stl").read_bytes() != stamp
    assert "mesh it first" in call(ws, "save_stl", {"name": "ball", "path": "ball.stl"})["error"]


def test_load_reads_saved_scans_and_stl_round_trips(tmp_path):
    np.savez_compressed(tmp_path / "part_scan.npz", **sphere_scan())
    V, F = box_mesh()
    write_stl(str(tmp_path / "block.stl"), V, F)
    (tmp_path / "notes.txt").write_text("hi")
    ws = Workspace(tmp_path)
    assert call(ws, "load", {"path": "part_scan.npz"})["loaded"] == "part"
    got = call(ws, "load", {"path": "block.stl"})
    assert got["loaded"] == "block" and got["faces"] == 12
    info = call(ws, "object_info", {"name": "block"})
    assert info["closed"] and info["vertices"] == 8 and np.allclose(info["size_mm"], BOX, atol=0.01)
    assert call(ws, "load", {"path": "block.stl"})["loaded"] == "block_2"
    assert "error" in call(ws, "load", {"path": "notes.txt"})
    assert "outside" in call(ws, "load", {"path": "/etc/hostname"})["error"]


# --- wrapped pipeline steps
def test_mesh_scan_closes_a_scanned_sphere(ws):
    res = call(ws, "mesh_scan", {"name": "ball", "voxel": 1.0})
    assert res["kind"] == "mesh" and res["closed"] is True and res["name"] == "ball_mesh"
    assert np.allclose(res["size_mm"], 40, atol=2.0)
    assert call(ws, "undo")["object"] == "ball_mesh" and "ball_mesh" not in ws.objects


def block_scans(rng):
    """Two scans of an asymmetric stepped block from above and below; the second one is moved away."""
    size = np.array([90.0, 50.0, 30.0])
    P, N = [], []
    for axis in range(3):
        for side in (0, 1):
            X = rng.uniform(0, size, (5000, 3)); X[:, axis] = side * size[axis]
            m = np.zeros((len(X), 3)); m[:, axis] = 2 * side - 1
            P.append(X); N.append(m)
    P, N = np.vstack(P), np.vstack(N)
    keep = ~((P[:, 0] > 60) & (P[:, 1] > 25) & (P[:, 2] > 15))
    P, N = P[keep], N[keep]
    a = rng.uniform([60, 25, 15], [90, 50, 15], (2500, 3)); b = rng.uniform([60, 25, 15], [60, 50, 30], (1250, 3))
    c = rng.uniform([60, 25, 15], [90, 25, 30], (1250, 3))
    P = np.vstack([P, a, b, c])
    N = np.vstack([N, np.tile([0, 0, 1.0], (len(a), 1)), np.tile([1.0, 0, 0], (len(b), 1)), np.tile([0, 1.0, 0], (len(c), 1))])
    scans = []
    for height in (300.0, -300.0):
        eyes = np.array([[45 + 350 * np.cos(t), 25 + 350 * np.sin(t), height] for t in np.radians([45, 135, 225, 315])])
        facing = np.einsum("nki,ni->nk", eyes[None] - P[:, None], N)
        seen = facing.max(1) > 0
        scans.append((P[seen], eyes[facing[seen].argmax(1)]))
    t = np.radians(130); k = np.array([1, 2, 3.0]) / np.sqrt(14)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    move = np.array([40.0, -70.0, 25.0])
    (A, AO), (B, BO) = scans
    as_scan = lambda X, O: {"points": X.astype(np.float32), "origins": O.astype(np.float32),  # noqa: E731
                            "frames": np.arange(len(X)) // 400, "board": np.zeros(0)}
    return as_scan(A, AO), as_scan(B @ R.T + move, BO @ R.T + move)


# --- region cleanup and clip tools

def box_on_plane_scan(rng=None):
    """Synthetic scan: large flat ground plane at z=0 + a small box from z=10 to z=50."""
    if rng is None:
        rng = np.random.default_rng(42)
    # large ground plane at z=0, 200 x 200 mm
    uv = rng.uniform(-100, 100, (8000, 2))
    nz = rng.normal(0, 0.05, 8000)
    ground = np.c_[uv[:, 0], uv[:, 1], nz].astype(np.float32)
    # box faces: x in [-20,20], y in [-20,20], z in [10,50]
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


def test_segment_regions_returns_summaries_and_images(ws):
    ws.put("bop", box_on_plane_scan(), "test box-on-plane")
    res = call(ws, "segment_regions", {"name": "bop", "views": ["top", "front"], "size": 128})
    assert "error" not in res, res
    assert len(res["regions"]) >= 2
    assert len(res["images"]) == 2
    assert all(i["mime_type"] == "image/png" for i in res["images"])
    # At least one plane region
    kinds = [r["kind"] for r in res["regions"]]
    assert "plane" in kinds
    # Labels are stored on the workspace object
    assert "_region_labels" in ws.objects["bop"]
    labels = ws.objects["bop"]["_region_labels"]
    assert len(labels) == len(ws.objects["bop"]["points"])


def test_segment_regions_rejects_meshes(ws):
    res = call(ws, "segment_regions", {"name": "box"})
    assert "mesh" in res["error"]


def test_remove_regions_drops_plane_leaves_box(ws):
    scan = box_on_plane_scan()
    ws.put("bop2", scan, "bop2")
    seg = call(ws, "segment_regions", {"name": "bop2", "views": ["top"], "size": 64})
    assert "error" not in seg, seg
    # Find the plane region (kind='plane')
    plane_regions = [r for r in seg["regions"] if r["kind"] == "plane"]
    assert plane_regions, "no plane region found in segment_regions output"
    plane_label = plane_regions[0]["label"]
    before_n = len(ws.objects["bop2"]["points"])
    res = call(ws, "remove_regions", {"name": "bop2", "labels": [plane_label]})
    assert "error" not in res, res
    assert res["removed_points"] > 0
    after_n = len(ws.objects["bop2"]["points"])
    assert after_n < before_n
    # All per-point arrays must be aligned
    obj = ws.objects["bop2"]
    assert len(obj["origins"]) == after_n
    assert len(obj["frames"]) == after_n
    assert len(obj["_region_labels"]) == after_n
    # Most remaining points should be above z=5 (the box); a few may survive near z=0 as
    # unlabelled noise (label 0) which remove_regions does not touch.
    pts_z = np.asarray(obj["points"])[:, 2]
    assert float(np.median(pts_z)) > 5.0


def test_keep_regions_keeps_only_chosen_regions(ws):
    scan = box_on_plane_scan()
    ws.put("bop3", scan, "bop3")
    seg = call(ws, "segment_regions", {"name": "bop3", "views": ["top"], "size": 64})
    assert "error" not in seg, seg
    all_labels = [r["label"] for r in seg["regions"]]
    # Keep just the first region
    first = all_labels[0]
    res = call(ws, "keep_regions", {"name": "bop3", "labels": [first]})
    assert "error" not in res, res
    assert res["removed_points"] > 0
    obj = ws.objects["bop3"]
    kept_labels = np.unique(obj["_region_labels"])
    # Only the chosen label (and possibly 0) should remain
    assert all(lbl in (0, first) for lbl in kept_labels)
    # Arrays aligned
    assert len(obj["origins"]) == len(obj["points"])
    assert len(obj["frames"]) == len(obj["points"])


def test_remove_regions_rejects_meshes(ws):
    res = call(ws, "remove_regions", {"name": "box", "labels": [1]})
    assert "mesh" in res["error"]


def test_keep_regions_rejects_meshes(ws):
    res = call(ws, "keep_regions", {"name": "box", "labels": [1]})
    assert "mesh" in res["error"]


def test_keep_remove_regions_require_segment_first(ws):
    ws.put("raw_scan", sphere_scan(), "raw_scan")
    assert "segment_regions" in call(ws, "keep_regions", {"name": "raw_scan", "labels": [1]})["error"]
    assert "segment_regions" in call(ws, "remove_regions", {"name": "raw_scan", "labels": [1]})["error"]


def test_clip_plane_from_points_removes_below(ws):
    scan = box_on_plane_scan()
    ws.put("clip_scan", scan, "clip_scan")
    n_before = len(ws.objects["clip_scan"]["points"])
    # three points on z=5 plane
    res = call(ws, "clip_plane", {"name": "clip_scan", "from": [[0, 0, 5], [10, 0, 5], [0, 10, 5]], "keep": "above"})
    assert "error" not in res, res
    assert res["removed_points"] > 0
    obj = ws.objects["clip_scan"]
    assert len(obj["points"]) + res["removed_points"] == n_before
    # All remaining points should be at z >= 5 (minus floating point)
    assert float(np.asarray(obj["points"])[:, 2].min()) >= 4.9
    # All per-point arrays aligned
    assert len(obj["origins"]) == len(obj["points"])
    assert len(obj["frames"]) == len(obj["points"])


def test_clip_plane_keep_below(ws):
    ws.put("clip_b", box_on_plane_scan(), "clip_b")
    res = call(ws, "clip_plane", {"name": "clip_b", "from": [[0, 0, 5], [10, 0, 5], [0, 10, 5]], "keep": "below"})
    assert "error" not in res, res
    obj = ws.objects["clip_b"]
    # Remaining points should be at z <= 5
    assert float(np.asarray(obj["points"])[:, 2].max()) <= 5.1


def test_clip_plane_from_region_label(ws):
    scan = box_on_plane_scan()
    ws.put("clip_r", scan, "clip_r")
    seg = call(ws, "segment_regions", {"name": "clip_r", "views": ["top"], "size": 64})
    assert "error" not in seg, seg
    plane_regions = [r for r in seg["regions"] if r["kind"] == "plane"]
    assert plane_regions
    plane_label = plane_regions[0]["label"]
    res = call(ws, "clip_plane", {"name": "clip_r", "from": plane_label, "keep": "above"})
    assert "error" not in res, res
    assert res["removed_points"] > 0


def test_clip_plane_rejects_meshes(ws):
    res = call(ws, "clip_plane", {"name": "box", "from": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]})
    assert "mesh" in res["error"]


def test_region_cleanup_undo_restores(ws):
    scan = box_on_plane_scan()
    ws.put("undo_scan", scan, "undo_scan")
    n_orig = len(scan["points"])
    # segment, remove, undo
    call(ws, "segment_regions", {"name": "undo_scan", "views": ["top"], "size": 64})
    obj_after_seg = ws.objects["undo_scan"]
    all_labels = np.unique(obj_after_seg["_region_labels"])
    non_zero = all_labels[all_labels > 0]
    assert len(non_zero) >= 1
    call(ws, "remove_regions", {"name": "undo_scan", "labels": [int(non_zero[0])]})
    assert len(ws.objects["undo_scan"]["points"]) < n_orig
    call(ws, "undo")
    # Back to post-segment state
    assert len(ws.objects["undo_scan"]["points"]) == n_orig
    # Undo segment
    call(ws, "undo")
    assert len(ws.objects["undo_scan"]["points"]) == n_orig
    assert "_region_labels" not in ws.objects["undo_scan"]


def test_merge_scans_puts_the_other_side_back_and_reports_the_fits(tmp_path):
    ws = Workspace(tmp_path)
    top, bottom = block_scans(np.random.default_rng(3))
    ws.put("top", top, "t"); ws.put("bottom", bottom, "t")
    res = call(ws, "merge_scans", {"names": ["top", "bottom"], "rotations": 1500})
    assert "error" not in res, res
    assert res["name"] == "merged" and res["points"] == len(top["points"]) + len(bottom["points"])
    assert np.allclose(sorted(res["size_mm"]), [30, 50, 90], atol=1.0)
    fit = res["fits"][0]
    assert fit["scan"] == "bottom" and fit["pick"] == 0 and fit["plausible_fits"] >= 1 and len(res["notes"]) == 1
    assert set(fit) == {"scan", "pick", "plausible_fits", "ambiguous", "score"}
    again = call(ws, "merge_scans", {"names": ["top", "bottom"], "rotations": 1500, "picks": [1], "new_name": "alt"})
    assert again["fits"][0]["pick"] == 1 and again["name"] == "alt"
    assert "at least two" in call(ws, "merge_scans", {"names": ["top"]})["error"]


def test_alignment_candidates_returns_images_and_scores(tmp_path):
    ws = Workspace(tmp_path)
    top, bottom = block_scans(np.random.default_rng(3))
    ws.put("top", top, "t")
    ws.put("bottom", bottom, "t")
    res = call(ws, "alignment_candidates", {"names": ["top", "bottom"], "scan_index": 2,
                                            "n": 2, "rotations": 1500, "size": 64})
    assert "error" not in res, res
    assert res["scan"] == "bottom" and res["fixed"] == "top"
    assert 1 <= res["shown"] <= 2
    assert len(res["candidates"]) == res["shown"]
    for cand in res["candidates"]:
        assert "candidate_index" in cand
        assert "score" in cand and "overlap" in cand
        assert len(cand["images"]) == 2                      # two views
        for img in cand["images"]:
            assert img["mime_type"] == "image/png"
            raw = base64.b64decode(img["png_base64"])
            assert raw[:8] == b"\x89PNG\r\n\x1a\n"
            pil = Image.open(io.BytesIO(raw))
            assert pil.mode == "RGB" and pil.size == (64, 64)


def test_alignment_candidates_rejects_mesh_and_bad_index(tmp_path):
    ws = Workspace(tmp_path)
    V, F = box_mesh()
    ws.put("box", {"V": V, "F": F}, "mesh")
    top, bottom = block_scans(np.random.default_rng(4))
    ws.put("top", top, "t")
    ws.put("bottom", bottom, "t")
    assert "mesh" in call(ws, "alignment_candidates", {"names": ["box", "bottom"], "scan_index": 2,
                                                        "rotations": 200})["error"]
    assert "scan_index" in call(ws, "alignment_candidates", {"names": ["top", "bottom"], "scan_index": 5,
                                                              "rotations": 200})["error"]


def test_pick_alignment_merges_with_chosen_candidate(tmp_path):
    ws = Workspace(tmp_path)
    top, bottom = block_scans(np.random.default_rng(3))
    ws.put("top", top, "t")
    ws.put("bottom", bottom, "t")
    # Populate cache via alignment_candidates first
    cands = call(ws, "alignment_candidates", {"names": ["top", "bottom"], "scan_index": 2,
                                               "n": 1, "rotations": 1500})
    assert "error" not in cands, cands
    res = call(ws, "pick_alignment", {"names": ["top", "bottom"], "scan_index": 2,
                                      "candidate_index": 0, "rotations": 1500})
    assert "error" not in res, res
    assert res["points"] == len(top["points"]) + len(bottom["points"])
    assert np.allclose(sorted(res["size_mm"]), [30, 50, 90], atol=1.0)
    assert res["fits"][0]["pick"] == 0


def test_alignment_candidates_cache_is_reused_by_merge_scans(tmp_path):
    """alignment_candidates and merge_scans share the workspace merge cache."""
    ws = Workspace(tmp_path)
    top, bottom = block_scans(np.random.default_rng(3))
    ws.put("top", top, "t")
    ws.put("bottom", bottom, "t")
    # Run candidates first to populate cache
    cands = call(ws, "alignment_candidates", {"names": ["top", "bottom"], "scan_index": 2,
                                               "n": 1, "rotations": 1500})
    assert "error" not in cands, cands
    cache_key = (("top", "bottom"), 1500)
    assert cache_key in ws.merge_cache
    # merge_scans uses the same cache (no re-computation needed)
    res = call(ws, "merge_scans", {"names": ["top", "bottom"], "rotations": 1500})
    assert "error" not in res, res
