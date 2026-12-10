# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pipeline's stages as extension points (scandalous/interfaces/stage.py, plugins/stages/, scandalous/pipeline.py)."""
import pathlib

import numpy as np
import pytest

from scandalous import ext, pipeline
from scandalous.interfaces import stage

REPO = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _stages_are_read_again():
    pipeline.reset_stages()
    yield
    pipeline.reset_stages()


def test_each_stage_is_a_declared_point_with_its_standard_plugin():
    assert pipeline.STAGES == ("fusion", "merge", "clean", "mesh")
    for name, interface in stage.POINTS.items():
        assert ext._POINTS[name]["interface"] is interface
        entries = ext.list_implementations(name, settings={})
        assert [(e["name"], e["source"], e["chosen"], e["broken"]) for e in entries] == [("standard", "folder", True, None)]
        assert (REPO / "plugins" / "stages" / name / "standard.py").is_file()
        impl = ext.get(name, settings={})
        assert isinstance(impl, interface) and type(impl).__module__ == f"scandalous_plugins.stages.{name}.standard"
        declared = [m for m in vars(interface) if not m.startswith("_") and callable(getattr(interface, m))]
        assert declared and all(m in vars(type(impl)) for m in declared), name       # nothing left unimplemented


def test_the_pipeline_calls_the_chosen_plugin_and_names_unknown_stages_and_members():
    assert pipeline.get_stage("fusion", "fuse").__self__.__class__.__name__ == "StandardFusion"
    assert pipeline.get_stage("clean").__name__ == "clean"
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 5.0]], np.float32)
    assert pipeline.level_on_board(V, np.zeros(0, np.float32)).shape == V.shape
    with pytest.raises(KeyError, match="unknown stage"):
        pipeline.get_stage("polish")
    with pytest.raises(KeyError, match="no member"):
        pipeline.get_stage("mesh", "no_such_thing")
    with pytest.raises(KeyError, match="bundle"):
        pipeline.get_stage("mesh")


def test_a_stage_plugin_in_a_folder_replaces_the_standard_one_and_its_neighbours_do_not_change(tmp_path, monkeypatch):
    """A file in plugins/stages/clean/ chosen in the settings is what pipeline.clean runs; the other stages stay."""
    (tmp_path / "stages" / "clean").mkdir(parents=True)
    (tmp_path / "stages" / "clean" / "keep_all.py").write_text(
        "from scandalous.interfaces.stage import Clean\n\n\n"
        "class KeepAll(Clean):\n    name, version = 'Keep everything', '0.1'\n\n"
        "    def clean(self, scan, **kw):\n        return scan, {'removed': 0, 'by': 'keep_all'}\n")
    monkeypatch.setattr(ext, "PLUGIN_DIRS", [*ext.PLUGIN_DIRS, str(tmp_path)])
    names = [e["name"] for e in ext.list_implementations("clean", settings={})]
    assert names == ["standard", "keep_all"]
    monkeypatch.setattr(ext, "load_settings", lambda: {"clean": "keep_all"})
    pipeline.reset_stages()
    scan = {"points": np.zeros((3, 3), np.float32)}
    assert pipeline.clean(scan) == (scan, {"removed": 0, "by": "keep_all"})
    assert pipeline.get_stage("mesh", "mesh_scan").__self__.__class__.__name__ == "StandardMesh"


def test_set_stage_still_replaces_a_stage_in_code():
    pipeline.set_stage("clean", lambda scan, **kw: (scan, "mine"))
    assert pipeline.clean({})[1] == "mine"
    pipeline.set_stage("mesh", {"mesh_scan": lambda scan, **kw: "a mesh"})
    assert pipeline.mesh_scan({}) == "a mesh"
    pipeline.set_stage("clean", None)
    assert pipeline.get_stage("clean").__self__.__class__.__name__ == "StandardClean"
