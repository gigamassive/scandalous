# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The repo is ready for outside readers and contributors: a licence, the newcomer docs, the driver guide, real
metadata, and no personal path, private tracker reference or owner-only instruction left in the tree. A sample scan
file opens with no scanner and no API key."""
import pathlib
import tomllib

import pytest

from scandalous.files import scanfile as SF

REPO = pathlib.Path(__file__).resolve().parent.parent


def test_the_licence_is_present_and_named():
    """A LICENSE is present and names a licence (the owner chose one)."""
    lic = REPO / "LICENSE"
    assert lic.is_file(), "LICENSE is missing"
    text = lic.read_text(errors="replace")
    assert "GNU GENERAL PUBLIC LICENSE" in text and "Version 3" in text
    assert "GPL-3.0-or-later" in (REPO / "pyproject.toml").read_text()
    assert "General Public License" in (REPO / "README.md").read_text()


def test_the_newcomer_docs_are_present():
    """README, CONTRIBUTING, SECURITY and the driver guide are all there."""
    for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md", "docs/driver-guide.md"):
        assert (REPO / name).is_file(), f"{name} is missing"


def test_the_driver_guide_states_the_emitter_safety_contract_first():
    """The driver guide opens on the safety contract (emitters locked, safe_idle, forbidden commands)."""
    text = (REPO / "docs" / "driver-guide.md").read_text()
    low = text.lower()
    for phrase in ("emitter", "safe_idle", "forbidden"):
        assert phrase in low, f"driver guide does not mention {phrase}"


def test_pyproject_has_real_metadata():
    """pyproject.toml carries the metadata a package needs: description, licence, authors."""
    import tomllib
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    proj = data["project"]
    for key in ("name", "version", "description", "license", "authors"):
        assert proj.get(key), f"pyproject [project] is missing {key}"


def test_the_docs_and_the_metadata_give_the_public_address():
    """Someone following the README can clone: the install steps name the repository, with no placeholder left."""
    home = "https://github.com/gigamassive/scandalous"
    for doc in ("README.md", "CONTRIBUTING.md"):
        text = (REPO / doc).read_text()
        assert f"git clone {home}.git" in text, doc
        assert "<this repo>" not in text, doc
    urls = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["urls"]
    assert urls["Repository"] == home and urls["Issues"] == home + "/issues"


def _tree():
    """Every text file git tracks, as (relative path, text)."""
    import subprocess
    names = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    for name in filter(None, names):
        f = REPO / name
        if f.suffix in (".py", ".md", ".toml", ".sh", ".txt", ".yml", ".yaml", ".json", ".desktop", ".cfg", ".rules") \
                or f.name in ("Makefile", "scandalous", "scandalous-mcp"):
            yield name, f.read_text(errors="replace")


def test_no_personal_path_or_private_tracker_reference_remains():
    """No developer's own folder and no private tracker's task id is left in the tree. The needles are built from
    parts so this file does not hold what it hunts for."""
    import re
    path, task = "port" + "-target", re.compile("task" + r"-[0-9a-z]{8}\b")
    bad = [(name, what) for name, text in _tree()
           for what, found in ((path, path in text), ("a task id", bool(task.search(text)))) if found]
    assert not bad, bad


def test_no_working_notes_and_no_mention_of_the_vendors_software_remain():
    """The tree holds no notes folder, and nothing in it names the vendor's own scanning program. The needle is built
    from parts so this file does not hold what it hunts for."""
    assert not (REPO / "notes").exists()
    assert not (REPO / "plugins" / "drivers" / "einscan_hx" / "notes").exists()
    needle = "ex" + "scan"
    bad = [name for name, text in _tree() if needle in text.lower()]
    assert not bad, bad


def test_the_docs_name_only_extension_points_that_exist():
    """Every entry-point group CLAUDE.md and the extension points table name is a point the code declares."""
    import re

    import scandalous.interfaces.driver, scandalous.interfaces.exporter, scandalous.interfaces.modeller, scandalous.interfaces.mode, scandalous.interfaces.provider, scandalous.interfaces.stage  # noqa: F401, E401  (they declare the points)
    from scandalous import ext
    table = (REPO / "docs" / "extension-points.md").read_text().split("## How it works")[0]
    named = set(re.findall(r"scandalous\.([a-z_-]+)", (REPO / "CLAUDE.md").read_text() + table)) - {"point"}
    named -= {f.stem for f in (REPO / "scandalous").iterdir()}         # the core's own modules are not groups
    assert named == {"driver", "scan_mode", "modeller", "exporter", "provider", "fusion", "merge", "clean", "mesh"}
    for point in named:
        assert ext.list_implementations(point), point


def test_no_owner_only_instruction_remains_in_the_docs():
    """The public docs do not carry instructions written only for the owner or the builders."""
    bad = []
    for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md", "CLAUDE.md", "docs/driver-guide.md"):
        text = (REPO / name).read_text(errors="replace").lower()
        for needle in ("builder", "the owner", "owner's", "owner's machine"):
            if needle in text:
                bad.append((name, needle))
    assert not bad, bad


def _is_the_block(doc):
    """The sample is the block its generator describes: 60 x 40 x 20 mm, standing on z = 0, closed, with points."""
    import numpy as np
    assert doc["manifest"]["format"] == "scandalous"
    assert doc["scan"] is not None and len(doc["scan"]["points"]) > 10000
    V, F, _ = doc["mesh"]
    V, F = np.asarray(V, float), np.asarray(F)
    assert np.allclose(np.ptp(V, axis=0), [60, 40, 20], atol=1.0), np.ptp(V, axis=0)
    assert abs(V[:, 2].min()) < 0.5
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all(), "the sample's mesh is not closed"


def test_the_sample_scan_file_opens_with_no_scanner_and_no_key():
    """The sample scan a newcomer is told to open is a real scan file: the app's open path accepts it and it holds
    the scan and the mesh. No scanner, no API key needed."""
    sample = REPO / "samples" / "sample.scandalous"
    assert sample.is_file(), "samples/sample.scandalous is missing (run tools/make_sample_scan.py)"
    assert SF.is_scan_file(str(sample))
    _is_the_block(SF.load(str(sample)))


def test_the_sample_generator_writes_a_file_the_app_opens(tmp_path, monkeypatch):
    """tools/make_sample_scan.py writes that file again, through the app's own mesher."""
    import importlib.util
    monkeypatch.syspath_prepend(str(REPO / "tools"))
    spec = importlib.util.spec_from_file_location("make_sample_scan", REPO / "tools" / "make_sample_scan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = str(tmp_path / "sample.scandalous")
    mod.main(["make_sample_scan.py", out])
    _is_the_block(SF.load(out))


def test_the_core_is_one_package_named_for_the_app_with_its_modules_grouped():
    """The core is scandalous/, not named for a scanner: only the plugin mechanism, the pipeline, paths, settings, keys
    and the GPU switch sit at its top, and everything else is in a group. What a user runs is in bin/."""
    import os
    assert not (REPO / "hx").exists() and not (REPO / "hx-mcp").exists()
    core = REPO / "scandalous"
    assert {f.name for f in core.glob("*.py")} == {"__init__.py", "ext.py", "gpu.py", "keys.py", "paths.py", "pipeline.py",
                                                   "settings.py"}
    groups = {d.name for d in core.iterdir() if d.is_dir() and d.name != "__pycache__"}
    assert groups == {"agent", "ai", "cad", "files", "geometry", "interfaces", "scanning"}
    for g in groups:
        assert (core / g / "__init__.py").is_file(), g
    named_for_a_scanner = [str(f.relative_to(REPO)) for d in ("scandalous", "app", "tools") for f in (REPO / d).rglob("*.py")
                           if f.name.startswith(("hx", "einscan"))]
    assert not named_for_a_scanner, named_for_a_scanner
    for name in ("scandalous", "scandalous-mcp"):
        launcher = REPO / "bin" / name
        assert launcher.is_file() and os.access(launcher, os.X_OK), name
        assert 'here=$(dirname "$(dirname "$(readlink -f "$0")")")' in launcher.read_text(), name   # the repo, not bin/


def test_every_core_module_imports_under_its_new_name():
    """A fresh Python at the repo root imports the core by its new name and the old name is gone."""
    import subprocess
    import sys
    code = ("import importlib.util as u, scandalous.geometry.merge, scandalous.files.scanfile, scandalous.scanning.scan, "
            "scandalous.cad.surfaces, scandalous.ai.cleanup, scandalous.agent.bridge; "
            "assert u.find_spec('hx') is None")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr


def test_every_source_file_says_whose_it_is_and_under_which_licence():
    """The copyright and SPDX lines are at the top of every script and module, after the #! line when there is one."""
    import subprocess
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
    if not tracked:
        pytest.skip("not a git checkout")
    source = [f for f in tracked if f.endswith((".py", ".sh", ".rules", ".yml")) or f.startswith("bin/") or f == "Makefile"]
    assert len(source) > 200
    for f in source:
        if not (REPO / f).is_file():
            continue                                    # removed in the working tree, not yet committed
        lines = (REPO / f).read_text().split("\n")
        at = 1 if lines[0].startswith("#!") else 0
        assert lines[at:at + 2] == ["# Copyright (C) 2026 The Scandalous contributors",
                                    "# SPDX-License-Identifier: GPL-3.0-or-later"], f
