# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CAD model in the app: the agent describes the scan, the user corrects it in words (app/scandalous.py).

Claude is replaced by a fake that returns a fixed description and records what it was asked. No network, no key,
no scanner."""
import importlib.util
import json
import os
import unittest.mock as mock

import cadquery as cq
import numpy as np
import pytest
from PySide6 import QtWidgets

from scandalous.cad import describe as D
from scandalous.cad import describe_ai as A
from test_describe import cloud, slab

from app_parts import swap

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_cadmodel", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def scan():
    """A slab with a raised island, as a scan: in the scanner's own frame, with the marker board under it."""
    part = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5).edges("|Z").fillet(2.0))
    P, _ = cloud(part, turn=0.0, move=(0.0, 0.0))
    t = np.radians(25)
    R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    c = np.array([40.0, -20.0, 300.0])
    return {"points": P @ R.T + c, "board": np.r_[c, R @ [0, 0, 1.0]]}


def describing(calls):
    """A stand-in for scandalous.cad.describe_ai.write_description: names the one island a boss, and keeps what it was asked."""
    def fake(body, cands, hint=None, previous=None, report=None, client=None, pictures=(), colour=(), record=None, miss=None):
        calls.append({"hint": hint, "previous": previous, "report": report, "pictures": list(pictures), "colour": list(colour),
                      "miss": miss})
        island = [c.id for c in cands if c.sort == "out"]
        return {"object": "lid", "seen": "A flat lid with one raised pad.",
                "body": {"shape": "box", "top": "flat", "edges": {"kind": "round", "where": "top"}},
                "features": [{"name": "pad", "kind": "boss", "form": "prism", "outline": "rounded_rectangle", "candidates": island}],
                "rules": [], "ignore": [], "questions": ["Is the pad a button?"] if not hint else []}
    return fake


def run(worker):
    got = []
    worker.done.connect(lambda r, m: got.append((r, m)))
    worker.run()                                                              # in this thread: no event loop needed
    return got[0]


def test_worker_builds_the_model_and_writes_it_beside_the_scan(hxmod, qapp, scan, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "write_description", describing(calls))
    base = str(tmp_path / "hx_test")
    r, msg = run(hxmod.CadModelWorker(scan, base))
    assert r is not None and msg.endswith("hx_test_cad.step") and os.path.getsize(base + "_cad.step") > 1000
    saved = json.load(open(base + "_description.json"))
    assert saved["description"]["features"][0]["name"] == "pad" and any("pad" in line for line in saved["measured"])
    assert r["grade"]["within2"] > 0.95
    lo, hi = scan["points"].min(0), scan["points"].max(0)                     # drawn where the scan is, not at the origin
    assert np.all(r["V"].min(0) > lo - 13) and np.all(r["V"].max(0) < hi + 13) and len(r["F"]) > 50
    assert calls[0]["hint"] is None and calls[0]["previous"] is None


def test_worker_applies_the_users_correction_to_the_earlier_result(hxmod, qapp, scan, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "write_description", describing(calls))
    base = str(tmp_path / "hx_test")
    first, _ = run(hxmod.CadModelWorker(scan, base))
    second, _ = run(hxmod.CadModelWorker(scan, base, previous=first, words="the pad is a button"))
    assert calls[-1]["hint"] == "the pad is a button"
    assert calls[-1]["previous"]["object"] == "lid" and "pad" in calls[-1]["report"]      # it revises, with the measurements
    assert second["fit"]["questions"] == [] and second["solid"].isValid()


def test_a_failure_is_a_message_not_a_crash(hxmod, qapp, tmp_path):
    r, msg = run(hxmod.CadModelWorker({"points": np.zeros((10, 3)), "board": np.zeros(0)}, str(tmp_path / "x")))
    assert r is None and "marker board" in msg


def test_report_says_what_was_seen_how_well_it_matches_and_what_is_asked(hxmod, qapp, scan, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "write_description", describing([]))
    r, _ = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    text = hxmod.cad_report(r)
    assert "A flat lid with one raised pad." in text and "within 0.3 mm" in text
    assert "Modelled: 1 pad." in text and "• Is the pad a button?" in text


@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    w = hxmod.Main()
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    yield w
    w.close()


class FakeWorker:
    """Stands in for CadModelWorker in the window: never starts a thread, remembers what it was given."""
    made = []

    def __init__(self, scan, base, previous=None, words=None, notes=()):
        self.scan, self.base, self.previous, self.words, self.notes = scan, base, previous, words, list(notes)
        self.log = self.done = self.progress = self.finished = mock.Mock()
        FakeWorker.made.append(self)

    def start(self):
        pass

    def isRunning(self):
        return False


def test_nothing_about_cad_shows_until_a_scan_is_meshed(win):
    assert all(w.isHidden() for w in (win.cad_model_btn, win.cad_text, win.cad_box, win.cad_update_btn))


def test_after_a_mesh_the_model_is_offered_and_the_box_waits_for_a_model(win, scan):
    win.offer_cad_model(scan, "/tmp/x")
    assert not win.cad_model_btn.isHidden() and win.cad_model_btn.isEnabled()
    assert win.cad_box.isHidden() and win.cad_update_btn.isHidden()


def test_no_key_or_no_board_turns_the_button_off_and_says_why(win, scan, monkeypatch):
    win.offer_cad_model({"points": scan["points"], "board": np.zeros(0)}, "/tmp/x")
    assert not win.cad_model_btn.isEnabled() and "marker board" in win.cad_model_btn.toolTip()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    win.offer_cad_model(scan, "/tmp/x")
    assert not win.cad_model_btn.isEnabled() and "Settings" in win.cad_model_btn.toolTip()


def test_the_model_its_description_and_the_correction_box_appear_together(win, hxmod, scan, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "write_description", describing([]))
    r, msg = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    win.offer_cad_model(scan, str(tmp_path / "hx_test"))
    win.on_cad_model(r, msg)
    assert "A flat lid with one raised pad." in win.cad_text.text()
    assert not win.cad_box.isHidden() and not win.cad_update_btn.isHidden() and win.mesh_item is not None
    assert "hx_test_cad.step" in win.agent.text()


def test_update_sends_the_users_words_with_the_earlier_result(win, hxmod, scan, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "write_description", describing([]))
    r, msg = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    win.offer_cad_model(scan, str(tmp_path / "hx_test"))
    win.on_cad_model(r, msg)
    swap(monkeypatch, "CadModelWorker", FakeWorker)
    FakeWorker.made.clear()
    win.update_cad_model()                                                    # an empty box asks nothing
    assert FakeWorker.made == []
    win.cad_box.setPlainText("  there is a small dimple near one corner ")
    win.update_cad_model()
    sent = FakeWorker.made[0].notes[-1]                                       # the box's words: a note about the whole part
    assert sent.text == "there is a small dimple near one corner" and sent.at is None and FakeWorker.made[0].previous is r
    win.on_cad_model(r, "CAD model saved")
    assert win.cad_box.toPlainText() == ""                                    # taken: the box is ready for the next one


def test_a_failed_model_keeps_what_was_there(win, hxmod, scan, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "write_description", describing([]))
    r, msg = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    win.offer_cad_model(scan, str(tmp_path / "hx_test"))
    win.on_cad_model(r, msg)
    win.cad_box.setPlainText("make it round")
    win.on_cad_model(None, "CAD model failed: RuntimeError: Could not reach the Claude API")
    assert win._cad_result is r and win.cad_box.toPlainText() == "make it round" and "failed" in win.agent.text()


def test_every_run_leaves_a_log_beside_the_scan_and_a_failed_one_says_where(hxmod, qapp, scan, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import anthropic
    def client(text):
        resp = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", _request_id="req-9",
                               usage=SimpleNamespace(input_tokens=5, output_tokens=7))
        return lambda: SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: resp)))
    monkeypatch.setattr(anthropic, "Anthropic", client("this is not a description"))
    base = str(tmp_path / "hx_test")
    w = hxmod.CadModelWorker(scan, base)
    r, msg = run(w)
    assert r is None and "not JSON" in msg and w.log_dir in msg and w.log_dir.startswith(base + "_model_log")
    names = os.listdir(os.path.join(w.log_dir, "call_01"))
    assert "sent.txt" in names and "error.txt" in names and any(n.endswith(".png") for n in names)
    assert open(os.path.join(w.log_dir, "call_01", "answer.json")).read() == "this is not a description"
    session = json.load(open(os.path.join(w.log_dir, "session.json")))
    assert session["kind"] == "first model" and "ValueError" in session["error"]


def test_an_update_shows_claude_where_the_earlier_model_missed_and_the_model_is_coloured_by_it(win, hxmod, scan, tmp_path, monkeypatch):
    """The model on show carries its miss against the scan as colour, and the run that revises it sends Claude the
    miss maps of the model being revised; a first model has none to send."""
    calls = []
    monkeypatch.setattr(A, "write_description", describing(calls))
    r, msg = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    assert calls[0]["miss"] is None and len(r["miss"][0]) == 5 and len(r["scan_seen"]) > 1000
    win.offer_cad_model(scan, str(tmp_path / "hx_test"))
    win.on_cad_model(r, msg)
    assert "Colours on the model" in win.cad_text.text()
    grey = (win._mesh_base[:, :3] == D.MISS_OK).all(1)
    assert 0.3 < grey.mean() < 1.0                                            # on the scan mostly; the underside is unseen
    del calls[:]
    r2, _ = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test"), previous=r, words="the pad is a button"))
    assert calls[0]["miss"] is r["miss"] and r2 is not None


def test_a_switch_on_the_models_thumbnail_takes_the_miss_colours_off_and_puts_them_back(win, hxmod, scan, tmp_path, monkeypatch):
    """The model can be seen clean: the switch in the corner of its thumbnail draws it plain grey, and coloured by its
    miss again. The choice is kept for the next model. A mesh's thumbnail has no such switch."""
    monkeypatch.setattr(A, "write_description", describing([]))
    r, msg = run(hxmod.CadModelWorker(scan, str(tmp_path / "hx_test")))
    win.offer_cad_model(scan, str(tmp_path / "hx_test"))
    win.on_cad_model(r, msg)
    plain = lambda: bool((win._mesh_base[:, :3] == (191, 199, 209)).all())
    sw = win.results["model"]["miss_btn"]
    assert not sw.isHidden() and sw.isChecked() and sw.parent() is win.results["model"]["btn"] and not plain()
    sw.click()
    assert plain() and win._result_shown == "model" and not win.miss_shown
    win.on_cad_model(r, msg)                                                  # the next model: still clean
    assert plain() and not win.results["model"]["miss_btn"].isChecked()
    win.results["model"]["miss_btn"].click()
    assert not plain() and win.miss_shown
    win.keep_result("mesh", r["V"], r["F"])
    assert "miss_btn" not in win.results["mesh"]
    win.results["model"]["miss_btn"].click()                                  # with the mesh on show: nothing is redrawn
    win.show_result("mesh")
    shown = win.mesh_item
    win.results["model"]["miss_btn"].click()
    assert win.mesh_item is shown and win._result_shown == "mesh"
    win.keep_result("model", r["V"], r["F"])                                  # a model with no colours: nothing to switch
    assert win.results["model"]["miss_btn"].isHidden()
