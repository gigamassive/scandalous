# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Swapping an extension point's implementation while the app runs: scandalous.ext (chosen, choose, generation),
the Components page of the Settings window, and the window part that waits for a scan or a job to end."""
import importlib.util
import os
from unittest import mock

import numpy as np
import pytest
from PySide6 import QtWidgets

from scandalous import ext, pipeline
from scandalous import settings as S

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")

KEEP_ALL = ("from scandalous.interfaces.stage import Clean\n\n\n"
            "class KeepAll(Clean):\n    name, version = 'Keep everything', '0.1'\n\n"
            "    def clean(self, scan, **kw):\n        return scan, {'removed': 0, 'by': 'keep_all'}\n")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("scandalous_components", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def plugins(tmp_path, monkeypatch):
    """A plugins folder of the test's own beside the repo's, and a settings file of its own."""
    root = tmp_path / "plugins"
    (root / "stages" / "clean").mkdir(parents=True)
    monkeypatch.setattr(ext, "PLUGIN_DIRS", [*ext.PLUGIN_DIRS, str(root)])
    monkeypatch.setattr(ext, "CONFIG_FILE", str(tmp_path / "extensions.json"))
    pipeline.reset_stages()
    yield root
    pipeline.reset_stages()


@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch, plugins):
    guard = mock.patch("scandalous_plugins.drivers.einscan_hx.device.Scanner",
                       side_effect=RuntimeError("Scanner must not be opened in tests"))
    guard.start()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(S, "CONFIG_DIR", str(tmp_path / "cfg"))
    w = hxmod.Main(bridge_path=str(tmp_path / "bridge.sock"))
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    yield w
    guard.stop()
    w.close()


def test_every_point_has_a_title_and_a_name_in_use():
    assert ext.points() == {"driver": "Scanner", "scan_mode": "Scan mode", "modeller": "Scan to CAD model",
                            "exporter": "Export format", "provider": "AI model", "fusion": "Fusing a scan",
                            "merge": "Merging scans", "clean": "Cleaning a scan", "mesh": "Meshing"} or \
        set(ext.points().values()) == {"Scanner", "Scan mode", "Scan to CAD model", "Export format", "AI model",
                                       "Fusing a scan", "Merging scans", "Cleaning a scan", "Meshing"}
    assert ext.chosen("clean", settings={}) == "standard" and ext.chosen("clean", settings={"clean": "x"}) == "x"
    # The scanner: with none chosen, the one real driver that works; the fake when there are none or several.
    auto = ext._POINTS["driver"]["auto"]
    assert auto(["fake", "einscan_hx"]) == "einscan_hx" and auto(["fake"]) is None and auto(["fake", "a", "b"]) is None
    assert ext.chosen("driver", settings={"driver": "fake"}) == "fake"
    assert [e["name"] for e in ext.list_implementations("driver", settings={}) if e["chosen"]] == [ext.chosen("driver", {})]


def test_a_choice_is_saved_only_when_it_can_be_used(plugins):
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    (plugins / "stages" / "clean" / "broken.py").write_text("raise RuntimeError('no good')\n")
    for bad, why in (({"polish": "x"}, "unknown extension point"), ({"clean": "nope"}, "not installed"),
                     ({"clean": "broken"}, "does not load")):
        with pytest.raises(ValueError, match=why):
            ext.choose(bad)
    assert ext.load_settings() == {}
    assert ext.choose({"clean": "keep_all"}) == {"clean": "keep_all"}
    assert ext.choose({"exporter": "stl"}) == {"clean": "keep_all", "exporter": "stl"} == ext.load_settings()


def test_a_new_stage_choice_is_what_the_pipeline_runs_next_with_no_restart(plugins):
    """The pipeline keeps the stage it built, and builds the new one when a choice is saved or the folders are read
    again: nobody has to tell it."""
    scan = {"points": np.zeros((3, 3), np.float32)}
    assert pipeline.get_stage("clean").__self__.__class__.__name__ == "StandardClean"
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    before = ext.generation()
    ext.choose({"clean": "keep_all"})
    assert ext.generation() > before
    assert pipeline.clean(scan) == (scan, {"removed": 0, "by": "keep_all"})
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL.replace("'by': 'keep_all'", "'by': 'edited'"))
    assert pipeline.clean(scan)[1]["by"] == "keep_all"            # the edit on disk is not read by itself
    ext.rescan()
    assert pipeline.clean(scan)[1]["by"] == "edited"
    ext.choose({"clean": "standard"})
    assert pipeline.get_stage("clean").__self__.__class__.__name__ == "StandardClean"


def test_the_page_lists_every_point_with_what_is_installed_and_what_is_in_use(qapp, hxmod, plugins):
    page = hxmod.ComponentsPage()
    assert set(page.boxes) == set(ext.points())
    for point, box in page.boxes.items():
        assert [box.itemData(i) for i in range(box.count())] == [e["name"] for e in ext.list_implementations(point)]
        assert box.currentData() == ext.chosen(point)
    assert page.boxes["provider"].currentData() == "anthropic"
    assert page.choices() == {} and page.save() == ""
    assert ext.load_settings() == {}                               # opening and saving unchanged writes nothing


def test_choosing_in_the_page_and_saving_makes_the_change(qapp, hxmod, plugins):
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    asked = []
    page = hxmod.ComponentsPage(apply=lambda choices, rescan: asked.append((choices, rescan)) or "done")
    box = page.boxes["clean"]
    assert box.itemText(box.findData("keep_all")) == "Keep everything (0.1)"
    box.setCurrentIndex(box.findData("keep_all"))
    page.boxes["exporter"].setCurrentIndex(page.boxes["exporter"].findData("stl"))
    assert page.save() == "done" and asked == [({"clean": "keep_all", "exporter": "stl"}, False)]
    # with no window, the page's own apply saves the choice
    page = hxmod.ComponentsPage()
    page.boxes["clean"].setCurrentIndex(page.boxes["clean"].findData("keep_all"))
    assert page.save() == "Saved." and ext.load_settings() == {"clean": "keep_all"}
    assert pipeline.clean({"points": np.zeros((1, 3))})[1]["by"] == "keep_all"


def test_a_broken_plugin_is_shown_with_its_error_and_cannot_be_chosen(qapp, hxmod, plugins):
    (plugins / "stages" / "clean" / "broken.py").write_text("raise RuntimeError('no good')\n")
    page = hxmod.ComponentsPage()
    box = page.boxes["clean"]
    i = box.findData("broken")
    assert i >= 0 and "does not load" in box.itemText(i) and not box.model().item(i).isEnabled()
    assert page.errors["clean"].text() == "broken: RuntimeError: no good" and not page.errors["clean"].isHidden()
    assert page.errors["mesh"].isHidden()
    box.setCurrentIndex(i)                                          # forced past the greyed-out item
    assert "does not load" in page.save() and ext.load_settings() == {}
    # a broken plugin that the settings file names is not what is in use: the default is
    ext.save_settings({"clean": "broken"})
    again = hxmod.ComponentsPage()
    assert again.boxes["clean"].currentData() == "standard"


def test_the_button_reads_the_folders_again_so_a_new_or_edited_plugin_shows_up(qapp, hxmod, plugins):
    page = hxmod.ComponentsPage()
    assert page.boxes["clean"].findData("keep_all") < 0
    assert any(str(plugins) == f for f in page.folders()) and str(plugins) in page.rescan_btn.toolTip()
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    page.rescan_btn.click()
    box = page.boxes["clean"]
    assert box.itemText(box.findData("keep_all")) == "Keep everything (0.1)" and "read again" in page.status.text()
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL.replace("'0.1'", "'0.2'"))
    page.rescan_btn.click()
    assert page.boxes["clean"].itemText(page.boxes["clean"].findData("keep_all")) == "Keep everything (0.2)"


def test_the_settings_window_has_the_components_page_and_saving_it_applies_them(qapp, hxmod, plugins, tmp_path):
    asked = []
    dlg = hxmod.SettingsDialog(config_dir=str(tmp_path / "cfg"), apply_components=lambda c, r: asked.append((c, r)) or "",
                               current_components=lambda: {"scan_mode": "handheld"})
    assert [dlg.pages.tabText(i) for i in range(dlg.pages.count())] == ["AI model", "Components"]
    assert dlg.components.boxes["scan_mode"].currentData() == "handheld"      # what the window says is in use
    dlg.components.boxes["exporter"].setCurrentIndex(dlg.components.boxes["exporter"].findData("stl"))
    dlg._save()
    assert asked == [({"exporter": "stl"}, False)]


def test_the_window_swaps_now_when_nothing_runs(win, plugins):
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    assert win.components_in_use() == {"scan_mode": "handheld"}
    note = win.request_components({"clean": "keep_all", "modeller": "surfaces", "scan_mode": "laser"}, rescan=True)
    assert "Cleaning a scan" in note and "Scan to CAD model" in note and "read again" in note
    assert win.statusBar().currentMessage() == note
    assert ext.load_settings() == {"clean": "keep_all", "modeller": "surfaces", "scan_mode": "laser"}
    assert pipeline.clean({"points": np.zeros((1, 3))})[1]["by"] == "keep_all"       # the next scan uses it
    assert win.modeller_box.currentData() == "surfaces" and type(win._chosen_modeller()).__name__ == "SurfaceModeller"
    assert win.mode_box.currentData() == "laser"
    assert "does not load" in win.request_components({"clean": "nope"}) or "not installed" in win.statusBar().currentMessage()


def test_a_swap_asked_for_while_a_scan_runs_waits_until_it_ends_and_the_window_says_so(win, plugins):
    (plugins / "stages" / "clean" / "keep_all.py").write_text(KEEP_ALL)
    win.source = object()                                           # a capture is running
    note = win.request_components({"clean": "keep_all", "driver": "fake"})
    assert note == win.COMPONENTS_WAIT == win.statusBar().currentMessage() and "when it ends" in note
    win._components_when_idle()                                     # the timer's tick, still running
    assert ext.load_settings() == {} and win._pending_components is not None
    assert pipeline.get_stage("clean").__self__.__class__.__name__ == "StandardClean"   # nothing changed mid-scan
    win.request_components({"exporter": "stl"})                     # a second change joins the first
    win.source = None                                               # the capture ended: the driver is closed, idle
    win._components_when_idle()
    assert ext.load_settings() == {"clean": "keep_all", "driver": "fake", "exporter": "stl"}
    assert win._pending_components is None and not win._components_timer.isActive()
    assert "Changed" in win.statusBar().currentMessage() and win.exporter_box.currentData() == "stl"
    assert pipeline.clean({"points": np.zeros((1, 3))})[1]["by"] == "keep_all"


def test_a_change_still_waiting_when_the_window_closes_is_saved_for_the_next_start(win, plugins):
    win.source = object()
    win.request_components({"exporter": "stl"})
    win.source = None
    win.flush_components()
    assert ext.load_settings() == {"exporter": "stl"} and win._pending_components is None


def test_the_window_starts_in_the_scan_mode_chosen_in_settings(qapp, hxmod, tmp_path, monkeypatch, plugins):
    ext.save_settings({"scan_mode": "laser", "driver": "fake"})
    monkeypatch.setattr(S, "CONFIG_DIR", str(tmp_path / "cfg"))
    w = hxmod.Main(bridge_path=str(tmp_path / "bridge2.sock"))
    try:
        assert w.mode_box.currentData() == "laser"
    finally:
        w.close()


def test_the_components_are_under_headings_in_the_order_a_scan_goes_through_them(qapp, hxmod, plugins):
    groups = ext.groups()
    assert groups["Scanner"] == ["driver", "scan_mode"] and groups["From a scan to a mesh"] == ["fusion", "merge", "clean", "mesh"]
    assert set(groups["CAD model"]) == {"provider", "modeller", "exporter"} and len(groups) == 3
    page = hxmod.ComponentsPage()
    assert page.headings == ["Scanner", "From a scan to a mesh", "CAD model"]
    assert list(page.boxes)[:2] == ["driver", "scan_mode"] and set(page.boxes) == set(ext.points())
    # a point a plugin declares with no group is still listed, under its own heading at the end
    ext.declare("polisher", ext.ExtensionPoint, "none", factory=lambda: ext.ExtensionPoint(), title="Polishing")
    page.refresh()
    assert page.headings[-1] == "Other" and "polisher" in page.boxes


def test_a_provider_is_listed_by_the_name_a_user_knows_and_one_provider_has_no_tab_to_choose(qapp, hxmod, plugins, tmp_path):
    shown = {e["name"]: e["display"] for e in ext.list_implementations("provider")}
    assert shown["anthropic"] == "Claude (Anthropic)"                      # the identifier stays the key file's name
    dlg = hxmod.SettingsDialog(config_dir=str(tmp_path))
    assert dlg._tabs.count() == 1 and dlg._tabs.tabBar().isHidden()
    assert dlg._current().name == "anthropic"
