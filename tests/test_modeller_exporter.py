# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The modeller and exporter extension points (scandalous/interfaces/, plugins/modellers/, plugins/exporters/): the built-ins are registered,
a toy modeller and a toy exporter registered in a test appear in the app and run, and a modeller that cannot
be revised with words turns the Update box off with a reason.

No network, no key, no scanner.
"""
import importlib.util
import os
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtWidgets

from scandalous import ext
from scandalous.interfaces import exporter, modeller

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


def setup_function(fn):
    """Re-establish the `modeller`, `exporter` and `driver` points when a test in another file (test_ext.py's
    `ext._reset()`) cleared the global point registry, so these tests do not depend on test ordering."""
    if "modeller" not in ext._POINTS:
        ext.declare("modeller", modeller.Modeller, "description", order=("surfaces",))
    if "exporter" not in ext._POINTS:
        ext.declare("exporter", exporter.Exporter, "step", order=("stl", "script", "report"))
    if "driver" not in ext._POINTS:
        from scandalous.interfaces.driver import ScannerDriver
        ext.declare("driver", ScannerDriver, "fake")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_modeller", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    guard = mock.patch("scandalous_plugins.drivers.einscan_hx.device.Scanner", side_effect=RuntimeError("Scanner must not be opened in tests"))
    guard.start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    w = hxmod.Main()
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    yield w
    guard.stop()
    w.close()


# ---- the built-ins are registered -------------------------------------------

def test_the_modeller_point_has_the_two_built_ins():
    entries = {e["name"]: e for e in ext.list_implementations("modeller", settings={})}
    assert list(entries) == ["description", "surfaces"] and entries["description"]["chosen"]
    for name, shown in (("description", "By description (agent)"), ("surfaces", "By surface fitting")):
        assert entries[name] == {"name": name, "display": shown, "version": "1.0", "source": "folder",
                                 "chosen": name == "description", "broken": None}
    m = modeller.modes()
    assert m["description"].revisable is True
    assert m["surfaces"].revisable is False


def test_the_exporter_point_has_the_four_built_ins():
    entries = {e["name"]: e for e in ext.list_implementations("exporter", settings={})}
    assert set(entries) == {"step", "stl", "script", "report"}
    assert list(entries) == ["step", "stl", "script", "report"] and entries["step"]["chosen"]
    for name, shown in (("step", "STEP"), ("stl", "STL"), ("script", "cadquery script"), ("report", "Report (JSON)")):
        assert entries[name] == {"name": name, "display": shown, "version": "1.0", "source": "folder",
                                 "chosen": name == "step", "broken": None}
    e = exporter.exporters()
    assert e["step"].needs == ("solid",)
    assert e["stl"].needs == ("V", "F")
    assert e["report"].needs == ("report",)


# ---- a toy modeller and a toy exporter appear in the app and run ------------

class _ToyModeller(modeller.Modeller):
    """A modeller that always returns a fixed result: no agent, no fitting, just a box."""
    id, name, version = "toy", "Toy modeller", "0.1"
    revisable = True

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        import cadquery as cq
        solid = cq.Workplane("XY").box(10, 10, 5)
        return modeller.Result(
            solid=solid,
            report={"fit": {"questions": []}, "grade": {"within2": 1.0}, "description": {"seen": "a toy box"}},
            match={"within2": 1.0},
            questions=[],
            revisable=True,
            V=np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
                        [0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]], float),
            F=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], int),
            points=scan.get("points"), frame=None,
            scan_seen=None,
            summary="toy box",
        )


class _ToyExporter(exporter.Exporter):
    """An exporter that writes a text file saying it was called."""
    id, name, version = "toy", "Toy exporter", "0.1"
    needs = ("solid",)

    def write(self, result, base, log=print):
        path = base + "_toy.txt"
        with open(path, "w") as f:
            f.write("toy exporter ran\n")
        log("wrote %s" % path)
        return path


def test_a_toy_modeller_and_toy_exporter_appear_in_the_app_and_run(hxmod, qapp, tmp_path, monkeypatch):
    """Register a toy modeller and a toy exporter; they appear in the app's boxes, and running the toy modeller
    through the worker produces its result. The toy exporter writes its file when asked."""
    # Register the toy modeller and exporter
    toy_m = _ToyModeller()
    toy_e = _ToyExporter()
    modeller.register_modeller(toy_m)
    exporter.register_exporter(toy_e)
    try:
        # They appear in the app's boxes
        w = hxmod.Main()
        w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
        try:
            m_names = [w.modeller_box.itemData(i) for i in range(w.modeller_box.count())]
            assert "toy" in m_names
            assert w.modeller_box.itemText(m_names.index("toy")) == "Toy modeller"
            e_names = [w.exporter_box.itemData(i) for i in range(w.exporter_box.count())]
            assert "toy" in e_names
            assert w.exporter_box.itemText(e_names.index("toy")) == "Toy exporter"

            # Running the toy modeller through the worker produces its result
            scan = {"points": np.zeros((10, 3)), "board": np.zeros(0)}
            base = str(tmp_path / "toy_test")
            worker = hxmod.CadModelWorker(scan, base, modeller=toy_m)
            got = []
            worker.done.connect(lambda r, m: got.append((r, m)))
            worker.run()
            r, msg = got[0]
            assert r is not None and "toy box" in r["summary"]
            assert r["revisable"] is True
            assert r["grade"]["within2"] == 1.0

            # The toy exporter writes its file
            path = toy_e.write(r, base)
            assert os.path.exists(path) and "toy exporter ran" in open(path).read()
        finally:
            w.close()
    finally:
        ext._CODE["modeller"].pop("toy", None)
        ext._CODE["exporter"].pop("toy", None)


# ---- a non-revisable modeller turns the Update box off with a reason --------

class _NonRevisableModeller(modeller.Modeller):
    """A modeller that cannot be revised with words."""
    id, name, version = "norev", "Non-revisable", "0.1"
    revisable = False

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        import cadquery as cq
        solid = cq.Workplane("XY").box(5, 5, 2)
        return modeller.Result(
            solid=solid,
            report={"fit": {"questions": []}, "grade": {"within2": 0.9}, "description": {"seen": "a block"}},
            match={"within2": 0.9},
            questions=[],
            revisable=False,
            V=np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0],
                        [0, 0, 2], [5, 0, 2], [5, 5, 2], [0, 5, 2]], float),
            F=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], int),
            points=scan.get("points"), frame=None,
            scan_seen=None,
            summary="non-revisable block",
        )


def test_a_non_revisable_modeller_turns_the_update_box_off_with_a_reason(win, monkeypatch):
    """A modeller with `revisable=False` turns the Update box off and says why in the tooltip."""
    nr = _NonRevisableModeller()
    modeller.register_modeller(nr)
    try:
        scan = {"points": np.zeros((10, 3)), "board": np.zeros(0)}
        base = "/tmp/norev_test"
        win.offer_cad_model(scan, base)
        # Simulate a model result from the non-revisable modeller
        r = nr.model(scan).as_dict()
        win.on_cad_model(r, "CAD model saved")
        assert win.cad_box.isHidden()
        assert win.cad_update_btn.isHidden()
        assert not win.cad_update_btn.isEnabled()
        assert "cannot be revised with words" in win.cad_update_btn.toolTip()
        assert not win.cad_text.isHidden()
    finally:
        ext._CODE["modeller"].pop("norev", None)


def test_every_exporter_and_modeller_is_a_plugin_file_and_the_core_holds_only_the_interfaces():
    """plugins/exporters/ and plugins/modellers/ hold one file per implementation; the core has the interfaces only."""
    import pathlib
    repo = pathlib.Path(__file__).resolve().parent.parent
    assert sorted(f.stem for f in (repo / "plugins" / "exporters").glob("*.py")) == ["report", "script", "step", "stl"]
    assert not (repo / "scandalous" / "exporter.py").exists()
    assert sorted(f.stem for f in (repo / "plugins" / "modellers").glob("*.py")) == ["description", "surfaces"]
    assert not (repo / "scandalous" / "modeller.py").exists()
    for m in modeller.modes().values():
        assert type(m).__module__.startswith("scandalous_plugins.modellers.") and isinstance(m, modeller.Modeller)
    assert not [c for c in modeller.Modeller.__subclasses__() if c.__module__.startswith("scandalous.")]
    for e in exporter.exporters().values():
        assert type(e).__module__.startswith("scandalous_plugins.exporters.") and isinstance(e, exporter.Exporter)
    assert not [c for c in exporter.Exporter.__subclasses__() if c.__module__.startswith("scandalous.")]
