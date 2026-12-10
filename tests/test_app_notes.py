# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Notes on the model in the app (app/scandalous.py): the brush paints where one applies, one card is open at a time, the
agent's questions arrive as notes, and the notes go to the agent with their places and what the scan shows there.

Claude is replaced by a fake. No network, no key, no scanner."""
import importlib.util
import os
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtWidgets

from scandalous.cad import describe_ai as A
from scandalous.files import notes as N
from scandalous.geometry.pick import project
from test_app_cad_model import describing, run, scan  # noqa: F401  (scan is a fixture)

from app_parts import swap

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_notes", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def result(hxmod, qapp, scan, tmp_path_factory):  # noqa: F811
    with mock.patch.object(A, "write_description", describing([])):
        r, _ = run(hxmod.CadModelWorker(scan, str(tmp_path_factory.mktemp("m") / "hx_test")))
    return r


@pytest.fixture()
def win(qapp, hxmod, scan, result, tmp_path, monkeypatch):  # noqa: F811
    """The window with a finished scan and its model on show, looked at from above."""
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    w = hxmod.Main()
    w.resize(1200, 800); w.show()
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    w.offer_cad_model(scan, str(tmp_path / "hx_test"))
    w.on_cad_model(dict(result), "CAD model saved")
    G = w._to_gl(w._shown[0])
    w.view3d.opts["center"] = hxmod.QtGui.QVector3D(*G.mean(0))
    w.view3d.setCameraPosition(distance=150, elevation=60, azimuth=-60)
    yield w
    w._closing = True
    w.close()


def on_model(win, hxmod, k=0):
    """A view pixel that is on the model: where the middle of one of its upward triangles is drawn."""
    V, F = win._shown
    G = win._to_gl(V)
    T = G[F]
    up = np.flatnonzero((np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2] > 1e-6) & (T[:, :, 2].mean(1) > G[:, 2].max() - 3))
    up = up[np.linspace(0, len(up) - 1, 12).astype(int)]                        # a dozen spread over the top
    xy, front = project(T[up[k]].mean(0)[None], hxmod._gl_mvp(win.view3d), win.view3d.width(), win.view3d.height())
    assert front[0]
    return float(xy[0, 0]), float(xy[0, 1])


def pin(win, hxmod, text, k=0):
    win.on_view_click(*on_model(win, hxmod, k))
    win.note_card.box.setPlainText(text)
    win.note_card.save()


def test_the_agents_question_arrives_as_a_note_about_the_whole_part(win):
    asks = [n for n in win.notes if n.kind == "question"]
    assert [n.text for n in asks] == ["Is the pad a button?"] and asks[0].at is None      # the fake names no candidate
    assert "About the whole part, the agent asks:" in win.cad_text.text() and "• Is the pad a button?" in win.cad_text.text()
    assert win.PIN_HINT in win.agent.text()


def test_a_click_on_the_model_pins_a_note_there_and_opens_its_card(win, hxmod):
    x, y = on_model(win, hxmod)
    win.on_view_click(x, y)
    n = win.notes[-1]
    assert n.kind == "note" and n.at is not None and not win.note_card.isHidden() and win._open_note is n
    lo, hi = win._shown[0].min(0), win._shown[0].max(0)
    assert np.all(np.array(n.at) > lo - 0.01) and np.all(np.array(n.at) < hi + 0.01)       # on the model, in the scan's frame
    xy, _ = project(win._to_gl(np.array([n.at])), hxmod._gl_mvp(win.view3d), win.view3d.width(), win.view3d.height())
    assert np.hypot(xy[0, 0] - x, xy[0, 1] - y) < 1.5                                      # under the pointer
    win.note_card.box.setPlainText("a countersunk hole")
    win.note_card.save()
    assert n.text == "a countersunk hole" and win.note_card.isHidden() and n.id in win.balloons
    assert win.balloons[n.id].text() == str(n.id) and "Note %d is painted" % n.id in win.agent.text()
    assert N.load(win._cad_base + "_notes.json")[-1].text == "a countersunk hole"          # kept beside the scan


def test_a_click_off_the_model_pins_nothing_and_a_note_left_empty_is_dropped(win, hxmod):
    before = len(win.notes)
    win.on_view_click(3.0, 3.0)                                                # the corner of the view: no model there
    assert len(win.notes) == before and win.note_card.isHidden()
    win.on_view_click(*on_model(win, hxmod))
    assert len(win.notes) == before + 1
    win.close_note()                                                           # Escape, or a click elsewhere
    assert len(win.notes) == before and win.balloons == {}
    assert win.bench.findChildren(hxmod.Balloon) == []                         # gone from the view at once


def test_one_card_is_open_at_a_time(win, hxmod):
    pin(win, hxmod, "first", 0)
    pin(win, hxmod, "second", 1)
    a, b = [n for n in win.notes if n.at is not None]
    win.balloons[a.id].click()
    assert win._open_note is a and win.note_card.box.toPlainText() == "first"
    win.balloons[b.id].click()
    assert win._open_note is b and win.note_card.box.toPlainText() == "second"
    assert len(win.bench.findChildren(hxmod.NoteCard)) == 1
    win.on_view_click(*on_model(win, hxmod))                                   # a click elsewhere closes it, pins nothing
    assert win.note_card.isHidden() and len([n for n in win.notes if n.at is not None]) == 2


def test_the_balloon_stays_on_its_spot_as_the_view_turns_and_clear_of_the_part(win, hxmod):
    pin(win, hxmod, "here")
    n = win.notes[-1]
    for az in (-60, 30, 140):
        win.view3d.setCameraPosition(azimuth=az)                               # the view's own signal moves the balloon
        xy, _ = project(win._to_gl(np.array([n.at])), hxmod._gl_mvp(win.view3d), win.view3d.width(), win.view3d.height())
        x0, y0, bx, by, _ = win.leaders.lines[0]
        assert np.hypot(x0 - xy[0, 0], y0 - xy[0, 1]) < 1e-6
        c = win.balloons[n.id].geometry().center()
        assert abs(c.x() - bx) <= 2 and abs(c.y() - by) <= 2 and 30 < np.hypot(bx - x0, by - y0) < 70


def test_model_sends_the_notes_with_their_places_and_marks_those_the_agent_used(win, hxmod, scan, monkeypatch):  # noqa: F811
    pin(win, hxmod, "a countersunk hole")
    n = win.notes[-1]
    made, Real = [], hxmod.CadModelWorker

    class Fake:
        def __init__(self, scan, base, previous=None, words=None, notes=()):
            self.previous, self.notes = previous, list(notes)
            self.log = self.done = self.progress = self.finished = mock.Mock()
            made.append(self)

        def start(self):
            pass

        def isRunning(self):
            return False

    swap(monkeypatch, "CadModelWorker", Fake)
    win.make_cad_model()                                                       # the bar's Model: notes it has not seen
    assert made[0].previous is win._cad_result and n in made[0].notes
    calls = []
    monkeypatch.setattr(A, "write_description", lambda *a, **k: dict(describing(calls)(*a, **k), _notes_used=[n.id]))
    r, msg = run(Real(win._cad_scan, win._cad_base, made[0].previous, notes=made[0].notes))
    said = calls[-1]["hint"]
    c, B = r["frame"]
    where = N.place(r["body"], (np.asarray(n.at, float) - c) @ B)               # the face it was clicked on, and where
    assert "Note %d, painted on face %s, a from" % (n.id, where[0]) in said and said.endswith(": a countersunk hole")
    assert len(calls[-1]["pictures"]) == 1                                     # a close view of the scan where it was painted
    assert "Is the pad a button?" not in said                                  # a question with no answer says nothing
    win.on_cad_model(r, msg)
    assert n.used and "3px solid" in win.balloons[n.id].styleSheet()           # the green ring
    assert not any(m.kind == "question" for m in win.notes)                    # the fake asks nothing once told something
    swap(monkeypatch, "CadModelWorker", Fake)
    win.make_cad_model()                                                       # nothing new to say: the model is made afresh
    assert made[-1].previous is None


def test_the_view_gives_its_matrix_so_a_click_can_be_placed(win, hxmod):
    """pyqtgraph's projectionMatrix needs the region and viewport; without them every pick silently found nothing."""
    assert hxmod._gl_mvp(win.view3d) is not None and hxmod._gl_mvp_inv(win.view3d) is not None
    assert np.allclose(hxmod._gl_mvp(win.view3d) @ hxmod._gl_mvp_inv(win.view3d), np.eye(4), atol=1e-6)
    assert win.hit(*on_model(win, hxmod)) is not None


def test_a_question_pinned_on_the_model_is_answered_in_its_card(win, hxmod):
    at = win._shown[0][np.argmax(win._to_gl(win._shown[0])[:, 2])]
    q = N.Note(N.next_id(win.notes), "Is this a button?", tuple(at), kind="question")
    win.notes.append(q); win.show_notes()
    b = win.balloons[q.id]
    assert b.text() == "?" and hxmod.Balloon.AMBER in b.styleSheet()
    b.click()
    assert win.note_card.head.text() == "THE AGENT ASKS" and win.note_card.ask.text() == "Is this a button?"
    assert win.note_card.remove_btn.isHidden()
    win.note_card.box.setPlainText("yes, it presses in")
    win.note_card.save()
    assert q.answer == "yes, it presses in" and q.open() and b.text() == str(q.id) and hxmod.Balloon.BLUE in b.styleSheet()


def test_a_new_scan_starts_with_no_notes(win, hxmod, scan, tmp_path):  # noqa: F811
    pin(win, hxmod, "here")
    win.offer_cad_model(scan, str(tmp_path / "another"))
    assert win.notes == [] and win.balloons == {} and win.leaders.lines == []
    win.offer_cad_model(scan, win._cad_base.replace("another", "hx_test"))     # the first scan again: its notes are read back
    assert [n.text for n in win.notes if n.at is not None] == ["here"]


# ---------------------------------------------------------------------------
# The brush: paint where a note applies
# ---------------------------------------------------------------------------

def test_a_brush_stroke_on_the_model_is_where_a_new_note_applies(win, hxmod):
    (x0, y0), (x1, y1) = on_model(win, hxmod), on_model(win, hxmod, 1)
    assert win.can_paint(x0, y0) and not win.can_paint(3.0, 3.0)                # on the model, and off it
    win.on_paint(x0, y0)
    win.on_paint(x1, y1)                                                       # the brush moves: the gap is painted too
    assert len(win._stroke) >= 2 and win._stroke_r > 0 and win._open_note is None
    assert win._tinted > 0                                                     # the surface under the brush is shaded ...
    shaded = win.mesh_item.opts["meshdata"].vertexColors()
    changed = np.flatnonzero((shaded != win._mesh_base).any(1))
    assert len(changed) == win._tinted and len(shaded) == len(win._shown[0])   # ... its own points, nothing drawn on top
    G = win._to_gl(win._shown[0][changed])
    assert np.linalg.norm(G[:, None] - win._to_gl(np.array(win._stroke))[None], axis=2).min(1).max() <= win._stroke_r + 1e-6
    win.on_stroke()
    n = win.notes[-1]
    assert win._open_note is n and not win.note_card.isHidden() and n.region and n.r > 0
    assert np.linalg.norm(np.array(n.region) - n.at, axis=1).min() < 2 * n.r   # its balloon points into the paint
    lo, hi = win._shown[0].min(0), win._shown[0].max(0)
    assert np.all(np.array(n.region) > lo - 0.01) and np.all(np.array(n.region) < hi + 0.01)    # on the model
    before = len(n.region)
    win.on_paint(*on_model(win, hxmod, 2)); win.on_stroke()                     # with its card open: more of the same note
    assert win._open_note is n and len(win.notes) == len([m for m in win.notes if m is not n]) + 1
    assert len(n.region) >= before
    win.note_card.box.setPlainText("a slot goes here")
    win.note_card.save()
    assert "Note %d is painted" % n.id in win.agent.text()
    assert N.load(win._cad_base + "_notes.json")[-1].region == n.region        # kept beside the scan
    assert win._tinted > 0                                                     # and still shaded on the model
    win.open_note(n.id); win.remove_note()
    assert win._tinted == 0                                                    # the paint goes with its note
    assert np.array_equal(win.mesh_item.opts["meshdata"].vertexColors(), win._mesh_base)


def test_the_pointer_is_a_paint_brush_over_the_model_only(win, hxmod):
    win._last_hover = 0.0
    win.on_view_hover(*on_model(win, hxmod))
    assert win._brushing and win.view3d.cursor().pixmap().width() == 32
    win._last_hover = 0.0
    win.on_view_hover(3.0, 3.0)
    assert not win._brushing
    assert not hasattr(win, "ghost")                                           # the '+' beside the pointer is gone


def test_a_press_on_the_model_paints_and_one_beside_it_still_turns_the_view(win, hxmod):
    from PySide6 import QtCore, QtGui
    view, got = win.view3d, []
    view.painted.connect(lambda x, y: got.append("paint")); view.stroked.connect(lambda: got.append("stroke"))
    view.clicked.connect(lambda x, y: got.append("click"))

    def mouse(kind, x, y, button=QtCore.Qt.MouseButton.LeftButton, held=QtCore.Qt.MouseButton.LeftButton):
        p = QtCore.QPointF(x, y)
        return QtGui.QMouseEvent(kind, p, view.mapToGlobal(p), button, held, QtCore.Qt.KeyboardModifier.NoModifier)
    E = QtCore.QEvent.Type
    x, y = on_model(win, hxmod)
    az = view.opts["azimuth"]
    view.mousePressEvent(mouse(E.MouseButtonPress, x, y))
    view.mouseMoveEvent(mouse(E.MouseMove, x + 6, y, QtCore.Qt.MouseButton.NoButton))
    view.mouseReleaseEvent(mouse(E.MouseButtonRelease, x + 6, y, held=QtCore.Qt.MouseButton.NoButton))
    assert got == ["paint", "paint", "stroke"] and view.opts["azimuth"] == az   # painted: the view did not turn
    assert win.notes[-1].region and win._open_note is win.notes[-1]
    win.close_note()
    got.clear()
    view.mousePressEvent(mouse(E.MouseButtonPress, 3.0, 3.0))                   # beside the model: the view turns
    view.mouseMoveEvent(mouse(E.MouseMove, 43.0, 3.0, QtCore.Qt.MouseButton.NoButton))
    view.mouseReleaseEvent(mouse(E.MouseButtonRelease, 43.0, 3.0, held=QtCore.Qt.MouseButton.NoButton))
    assert got == [] and view.opts["azimuth"] != az
    az = view.opts["azimuth"]
    right = QtCore.Qt.MouseButton.RightButton
    view.mousePressEvent(mouse(E.MouseButtonPress, x, y, right, right))         # the right button turns it from anywhere
    view.mouseMoveEvent(mouse(E.MouseMove, x + 40, y, QtCore.Qt.MouseButton.NoButton, right))
    view.mouseReleaseEvent(mouse(E.MouseButtonRelease, x + 40, y, right, QtCore.Qt.MouseButton.NoButton))
    assert got == [] and view.opts["azimuth"] != az
    az, centre = view.opts["azimuth"], QtGui.QVector3D(view.opts["center"])
    mid = QtCore.Qt.MouseButton.MiddleButton
    view.mousePressEvent(mouse(E.MouseButtonPress, x, y, mid, mid))             # the middle button moves it, also over the model
    view.mouseMoveEvent(mouse(E.MouseMove, x + 40, y, QtCore.Qt.MouseButton.NoButton, mid))
    view.mouseReleaseEvent(mouse(E.MouseButtonRelease, x + 40, y, mid, QtCore.Qt.MouseButton.NoButton))
    assert got == [] and view.opts["azimuth"] == az and (view.opts["center"] - centre).length() > 1e-3


def test_scan_with_a_model_on_show_asks_before_it_is_cleared(win):
    win.src_box.setCurrentIndex(1); win.replay_path = "/nonexistent.raw"
    started = []
    win._new_source = lambda *a, **k: started.append(a)
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No) as ask:
        win.toggle()
    assert "clears the model" in ask.call_args[0][2] and not started and win._shown is not None    # kept


def test_the_agent_gets_a_painted_note_with_what_the_scan_shows_there_and_a_close_picture(win, hxmod, monkeypatch):
    win.on_paint(*on_model(win, hxmod)); win.on_stroke()
    win.note_card.box.setPlainText("a countersunk hole")
    win.note_card.save()
    n, calls = win.notes[-1], []
    monkeypatch.setattr(A, "write_description", describing(calls))
    run(hxmod.CadModelWorker(win._cad_scan, win._cad_base, win._cad_result, notes=win.notes))
    said, pictures = calls[-1]["hint"], calls[-1]["pictures"]
    assert "Note %d, painted on face" % n.id in said and "In the scan there" in said and "a countersunk hole" in said
    assert len(pictures) == 1 and "note %d" % n.id in pictures[0][0] and pictures[0][1].shape[2] == 3
