# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scan file (scandalous.files.scanfile): one .scandalous holds the scans, the model, the notes and the CAD description; the
.hxscan files older versions wrote keep opening."""
import json
import zipfile

import numpy as np
import pytest

from scandalous.files import scanfile as SF
from scandalous.geometry.mesh import write_ply_mesh
from scandalous.scanning.scan import level_on_board


def a_scan(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return {"points": rng.normal(size=(n, 3)).astype(np.float32), "origins": rng.normal(size=(n, 3)).astype(np.float32),
            "frames": np.arange(n, dtype=np.int32), "board": np.array([0, 0, 0, 0, 0, 1.0]),
            "markers": np.zeros((0, 3), np.float32), "setup": np.array("board")}


def a_mesh():
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return V, F, np.arange(12, dtype=np.uint8).reshape(4, 3)


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert np.asarray(b[k]).dtype == np.asarray(a[k]).dtype and np.array_equal(a[k], b[k]), k


def test_new_saves_use_the_new_name_and_the_old_files_keep_opening(tmp_path):
    """A new save writes format 'scandalous' with the .scandalous extension; a file an older version wrote as
    format 'hxscan' with .hxscan opens the same way."""
    parts, merged, mesh = a_scan(seed=1), a_scan(300, seed=2), a_mesh()
    new = str(tmp_path / "part.scandalous")
    SF.save(new, parts=[parts], scan=merged, mesh=mesh)
    doc = SF.load(new)
    assert doc["manifest"]["format"] == "scandalous" and doc["manifest"]["version"] == 1
    same(merged, doc["scan"])
    old = str(tmp_path / "part.hxscan")
    with zipfile.ZipFile(old, "w") as z:
        z.writestr("manifest.json", json.dumps({"format": "hxscan", "version": 1, "units": "mm", "parts": 1}))
    doc = SF.load(old)
    assert doc["manifest"]["format"] == "hxscan" and doc["scan"] is None and doc["parts"] == []
    assert SF.EXT == ".scandalous" and SF.OLD_EXT == ".hxscan" and SF.EXTS == (".scandalous", ".hxscan")


def test_everything_comes_back_from_the_one_file(tmp_path):
    parts, merged, mesh = [a_scan(seed=1), a_scan(300, seed=2)], a_scan(800, seed=3), a_mesh()
    T = np.eye(4); T[:3, 3] = (1, 2, 3)
    notes = [{"id": 1, "text": "a hole", "at": [1.0, 2.0, 3.0], "kind": "note", "answer": "", "used": False,
              "region": None, "r": 0.0}]
    path = SF.save(str(tmp_path / "part.hxscan"), parts=parts, scan=merged, mesh=mesh, placement=T,
                   board=merged["board"], notes=notes, cad={"description": {"seen": "a block"}, "step": b"ISO-10303"},
                   info={"title": "bracket"})
    assert not (tmp_path / "part.hxscan.part").exists()
    doc = SF.load(path)
    assert doc["manifest"]["format"] == "scandalous" and doc["manifest"]["version"] == 1 and doc["manifest"]["parts"] == 2
    assert doc["manifest"]["title"] == "bracket"
    for a, b in zip(parts, doc["parts"]):
        same(a, b)
    same(merged, doc["scan"])
    V, F, C = doc["mesh"]
    assert np.allclose(V, mesh[0]) and np.array_equal(F, mesh[1]) and np.array_equal(C, mesh[2])
    assert np.allclose(doc["placement"], T) and np.allclose(doc["board"], merged["board"])
    assert doc["notes"] == notes
    assert doc["cad"] == {"description": {"seen": "a block"}, "step": b"ISO-10303"}


def test_it_is_a_plain_zip_of_npy_and_json(tmp_path):
    path = SF.save(str(tmp_path / "p.hxscan"), parts=[a_scan()], scan=a_scan(), mesh=a_mesh())
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        assert json.loads(z.read("manifest.json"))["units"] == "mm"
    assert {"manifest.json", "parts/01/points.npy", "scan/points.npy", "mesh/vertices.npy", "mesh/faces.npy"} <= names


def test_update_changes_the_notes_and_leaves_the_rest(tmp_path):
    scan = a_scan()
    path = SF.save(str(tmp_path / "p.hxscan"), parts=[scan], scan=scan, mesh=a_mesh(), notes=[{"id": 1, "text": "one"}])
    SF.update(path, notes=[{"id": 1, "text": "one"}, {"id": 2, "text": "two"}])
    SF.update(path, notes=[{"id": 2, "text": "two"}], cad={"description": {"seen": "x"}, "step": b"S"})
    doc = SF.load(path)
    assert doc["notes"] == [{"id": 2, "text": "two"}]                 # the newest copy is the one read
    assert doc["cad"]["step"] == b"S"
    same(scan, doc["scan"])
    assert np.allclose(doc["mesh"][0], a_mesh()[0])
    assert not (tmp_path / "p.hxscan.part").exists()


def test_a_failed_update_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = SF.save(str(tmp_path / "p.hxscan"), parts=[a_scan()], notes=[{"id": 1, "text": "kept"}])
    before = open(path, "rb").read()

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(SF, "_put_small", fail)
    with pytest.raises(OSError):
        SF.update(path, notes=[])
    assert open(path, "rb").read() == before and not (tmp_path / "p.hxscan.part").exists()


def test_other_files_and_newer_versions_are_refused_in_words(tmp_path):
    junk = tmp_path / "junk.hxscan"; junk.write_bytes(b"not a zip at all")
    with pytest.raises(ValueError, match="not a scan file"):
        SF.load(str(junk))
    other = tmp_path / "other.hxscan"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(ValueError, match="not a scan file"):
        SF.load(str(other))
    newer = tmp_path / "newer.scandalous"
    with zipfile.ZipFile(newer, "w") as z:
        z.writestr("manifest.json", json.dumps({"format": "scandalous", "version": SF.VERSION + 1}))
    with pytest.raises(ValueError, match="newer Scandalous"):
        SF.load(str(newer))


def test_the_placement_puts_the_scan_where_the_model_was_saved():
    rng = np.random.default_rng(4)
    world = rng.normal(size=(400, 3)) * (30, 12, 5) + (5, -3, 200)
    board = np.array([5, -3, 203, 0.1, -0.2, -0.97])
    level = level_on_board(world, board)
    T = SF.placement(world, level)
    scan = {"points": world.astype(np.float32), "colors": np.zeros((400, 3), np.uint8), "colored": np.ones(400, bool)}
    out = SF.placed(scan, board, T)
    assert np.allclose(out["points"], level, atol=1e-3)
    assert np.allclose(np.abs(out["board"][3:] / np.linalg.norm(out["board"][3:])), (0, 0, 1), atol=1e-6)
    assert "colors" in out
    assert SF.placed(scan, np.zeros(0), T) is None and SF.placed(scan, board, None) is None


def test_the_placement_of_an_older_scan_is_found_from_its_model():
    """Scans saved before the file kept the placement: it is found again from the plane and the model's shape."""
    x, y = np.meshgrid(np.arange(-30, 30.5, 0.5), np.arange(-20, 20.5, 0.5))
    z = 6 + 4 * np.exp(-((x - 12) ** 2 + (y + 5) ** 2) / 40) + 2 * np.exp(-((x + 18) ** 2 + (y - 9) ** 2) / 15)
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    i = np.arange(x.size).reshape(x.shape)
    q = np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()]
    F = np.r_[q[:, [0, 1, 2]], q[:, [1, 3, 2]]]
    a, b = 0.7, -0.4                                            # the model as the scanner saw it: turned and moved
    R = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
         @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))
    t = np.array([15.0, -40, 310])
    rng = np.random.default_rng(2)
    pts = V[rng.choice(len(V), 6000)] + rng.normal(0, 0.03, (6000, 3))
    scan = {"points": (pts @ R.T + t).astype(np.float32), "board": np.zeros(0), "level": np.r_[t, R[:, 2]]}
    T, board = SF.found_placement(scan, V, F)
    back = SF.placed(scan, board, T)
    assert np.abs(back["points"] - pts).max() < 0.05            # the scan lies on its model again
    assert np.allclose(back["board"][3:], (0, 0, 1), atol=1e-3) and abs(back["board"][2]) < 0.05
    assert SF.found_placement({"points": scan["points"], "board": np.zeros(0)}, V, F) == (None, None)    # no plane kept


def test_scans_saved_as_loose_files_by_older_versions_open_too(tmp_path):
    base = str(tmp_path / "hx_20261201_194353")
    p1, p2, merged = a_scan(seed=1), a_scan(300, seed=2), a_scan(800, seed=3)
    np.savez_compressed(base + "_part01_scan.npz", **p1); np.savez_compressed(base + "_part02_scan.npz", **p2)
    np.savez_compressed(base + "_scan.npz", **merged)
    V, F, C = a_mesh()
    write_ply_mesh(base + "_mesh.ply", V, F, C)
    with open(base + "_notes.json", "w") as f:
        json.dump([{"id": 1, "text": "there is a hole here"}], f)
    for given in (base + "_scan.npz", base + "_part02_scan.npz"):
        doc = SF.from_loose(given)
        assert len(doc["parts"]) == 2 and doc["placement"] is None
        same(p2, doc["parts"][1]); same(merged, doc["scan"])
        assert np.allclose(doc["mesh"][0], V) and np.array_equal(doc["mesh"][1], F) and np.array_equal(doc["mesh"][2], C)
        assert doc["notes"] == [{"id": 1, "text": "there is a hole here"}]
    again = SF.load(SF.write(base + ".hxscan", doc))               # and become one file
    same(merged, again["scan"]); assert again["notes"] == doc["notes"] and again["manifest"]["from"] == "loose files"
    plain = str(tmp_path / "plain_mesh.ply"); write_ply_mesh(plain, V, F)
    assert SF.read_ply_mesh(plain)[2] is None
    with pytest.raises(ValueError, match="No scan found"):
        SF.from_loose(str(tmp_path / "nothing_scan.npz"))


def test_a_scan_file_is_known_by_either_extension_and_its_stem_drops_either():
    assert SF.is_scan_file("a/b.scandalous") and SF.is_scan_file("a/b.hxscan")
    assert not SF.is_scan_file("a/b_scan.npz") and not SF.is_scan_file("a/b.stl")
    assert SF.stem("a/b.scandalous") == "a/b" and SF.stem("a/b.hxscan") == "a/b" and SF.stem("a/b.stl") == "a/b.stl"
