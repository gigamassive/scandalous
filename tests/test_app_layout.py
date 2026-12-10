# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The window's layout (app/scandalous.py): the 3D view is the whole window; the cameras, the distance frame and its
pill, the bar of what can be done now, and the notes float over it. Offscreen, no scanner."""
import importlib.util
import os
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from test_app import FakeSource

from app_parts import swap

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")
GOOD = {"tracked": True, "distance": 452.0, "range": "ok", "markers": 8}


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_layout", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    swap(monkeypatch, "Source", FakeSource)
    w = hxmod.Main()
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    w.resize(1200, 800); w.show()
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    yield w
    w._closing = True
    w.close()


class Scanned:
    """A finished handheld scan, as far as the window needs one."""
    n_points, color_frames, board_mode = 5000, [], True


def test_the_3d_view_is_the_whole_window(win):
    assert win.centralWidget() is win.bench
    assert win.view3d.geometry() == win.bench.rect()


def test_the_cameras_are_small_in_the_corner_and_a_click_enlarges_them(win):
    small = win.pips.size()
    assert small.width() < 0.3 * win.bench.width() and win.pips.y() < 40
    assert win.pips.x() + small.width() > win.bench.width() - 40                # top right
    win.pips.mousePressEvent(None)
    assert win.pips.width() > 2.5 * small.width() and win.pips.x() + win.pips.width() <= win.bench.width()
    win.pips.mousePressEvent(None)
    assert win.pips.size() == small


def test_the_bar_is_bottom_centre_and_starts_with_scan_alone(win):
    bar = win.bar.geometry()
    assert abs(bar.center().x() - win.bench.width() / 2) < 3 and bar.bottom() > win.bench.height() - 60
    assert [b.text() for b in win.bar.findChildren(QtWidgets.QPushButton) if not b.isHidden()] == ["RESET", "SCAN"]
    assert win.agent.geometry().bottom() < bar.top() and win.agent.isVisible()   # the app's words sit on the bar


def test_scanning_distance_colours_the_whole_edge_and_names_it_in_the_pill(win):
    win.show_distance(GOOD)
    assert all(b.isVisible() and "#2a7a2a" in b.styleSheet() for b in win.frame_bars)
    assert win.dist.text() == "452 mm  good" and win.dist.y() == 0
    assert abs(win.dist.geometry().center().x() - win.bench.width() / 2) < 3     # the pill hangs from the top, centred
    spans = sorted((b.width(), b.height()) for b in win.frame_bars)
    assert spans[-1][0] == win.bench.width() and spans[0][1] == win.bench.height()   # all four edges, corner to corner
    win.show_distance(dict(GOOD, distance=318.0, range="too close"))
    assert all("#a33" in b.styleSheet() for b in win.frame_bars) and "too close" in win.dist.text()
    win.show_distance({"tracked": False, "markers": 2})
    assert all("#a33" in b.styleSheet() for b in win.frame_bars) and "Not tracking" in win.dist.text()


def test_the_edge_is_only_for_distance(win):
    win.show_distance(GOOD)
    win.banner("Done", "#2a7a2a")
    assert win.dist.isVisible() and not any(b.isVisible() for b in win.frame_bars)
    win.banner("", None)
    assert not win.dist.isVisible()


def test_after_a_scan_the_bar_offers_colour_and_the_model(win):
    win.session = Scanned()
    win.offer_cad_model({"points": np.zeros((5, 3)), "board": np.r_[0, 0, 0, 0, 0, 1.0]}, "/tmp/x")
    shown = [b.text() for b in win.bar.findChildren(QtWidgets.QPushButton) if not b.isHidden()]
    assert shown == ["RESET", "SCAN", "Scan colour", "Model"]
    win.source = FakeSource(None)                                             # scanning: only STOP belongs there
    win.update_bar()
    assert [b.text() for b in win.bar.findChildren(QtWidgets.QPushButton) if not b.isHidden()] == ["RESET", win.start_btn.text()]
    win.source = None


def test_scan_colour_asks_first_and_reuses_the_finished_scan(win):
    win.session = s = Scanned()
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
        win.scan_colour()
    assert win.source is None                                                 # no go-ahead, no lights
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes) as ask:
        win.scan_colour()
    assert "white LEDs" in ask.call_args[0][2]
    assert win.source._started and win.source.session is s and win.source.color_pass is True
    assert win.start_btn.text() == "STOP" and "Colour" in win.dist.text() and win.session is s
    win.source = None


def test_scan_colour_needs_a_scan_and_the_scanner(win):
    win.scan_colour()
    assert win.source is None                                                 # nothing scanned yet
    win.session = Scanned()
    win.src_box.setCurrentIndex(1)                                            # a replayed recording
    with mock.patch.object(QtWidgets.QMessageBox, "question") as ask:
        win.scan_colour()
    assert win.source is None and not ask.called and "replayed recording" in win.agent.text()


def test_a_source_started_for_colour_turns_the_leds_on_and_never_the_laser(hxmod, qapp, monkeypatch):
    """The scanner thread of a colour scan: emitters end in safe_idle, the laser is never switched on."""
    calls = []
    lasers = []

    class Ctl:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a))

    class Cap:
        def start(self):
            calls.append(("cap.start", ()))

        def read(self, timeout=1.0):
            return None          # no live frames: the loop ends at once

    class Driver:
        ctl = Ctl()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def info(self):
            return {}

        @property
        def control(self):
            return self.ctl

        def set_up_for_mode(self, mode):
            self.ctl.safe_idle()
            from scandalous_plugins.drivers.einscan_hx.modes import PRESETS
            for method, args in PRESETS[mode.id].steps:
                getattr(self.ctl, method)(*args)

        def emitter_on(self, mode):
            if mode.emitter == "laser":
                lasers.append(True)
                self.ctl.laser_work_mode(4)
            elif mode.emitter == "projector":
                self.ctl.projector_control(3)

        def emitter_off(self, mode):
            if mode.emitter == "laser":
                lasers.append(False)
                self.ctl.laser_work_mode(1)
            elif mode.emitter == "projector":
                self.ctl.projector_control(1)

        def leds_on(self, mode):
            pass

        def leds_off(self, mode):
            pass

        def frame_source(self):
            return Cap()

        def button_poller(self, ctl, on_press):
            return None

        def stop(self):
            calls.append(("stop", ()))

        def close(self):
            calls.append(("close", ()))

    swap(monkeypatch, "get_driver", lambda settings=None: Driver())
    src = hxmod.Source(hxmod.MODES.get_mode("handheld"), None, reconstruct=True, session=mock.Mock())
    src.color_pass, src.running = True, False                                 # the loop ends at once
    src._live()
    names = [c[0] for c in calls]
    assert ("trigger_mode", (3,)) in calls and ("color_strobe_mode", (3,)) in calls      # LEDs with the colour camera
    assert names[-1] == "close" and True not in lasers


def test_options_float_over_the_view_and_do_not_move_it(win):
    before = win.view3d.geometry()
    assert win.options_panel.isHidden()
    win.options_btn.setChecked(True)
    assert not win.options_panel.isHidden() and win.view3d.geometry() == before
    assert win.options_panel.geometry().bottom() < win.agent.y()
    win.options_btn.setChecked(False)
    assert win.options_panel.isHidden()


def test_the_notes_card_sits_under_the_cameras_clear_of_the_bar(win, hxmod):
    win.cad_text.setText("A die.\n\n97% of the scan is within 0.3 mm of this model.")
    for w in (win.cad_text, win.cad_box, win.cad_update_btn):
        w.setVisible(True)
    win.cad_card.setVisible(True)
    win.place()
    card = win.cad_card.geometry()
    assert card.top() > win.pips.geometry().bottom() and card.bottom() < win.agent.y()
    assert card.right() <= win.bench.width() and QtCore.QRect(card).intersects(win.bar.geometry()) is False


def test_a_spot_is_confirmed_by_crossings_seconds_apart_at_the_full_frame_rate(win, hxmod):
    """The gap between crossings that count is in the frames a scan gets through: 40, 1.4 s at 30 a second."""
    P = np.tile([[1.0, 2.0, 3.0]], (4, 1)).astype(np.float32)
    for frame in (0, 30, 60):                                  # half a second apart: one pass, not three
        win.on_points(P, {"frame": frame})
    assert win.support.min_gap == 40 and not win.support.confirmed(win.support.add(P, 61)).any()
    for frame in (150, 240):
        rows = win.support.add(P, frame)
    assert win.support.confirmed(rows).all()


def test_the_axes_are_a_small_mark_in_the_bottom_right_corner_that_turns_with_the_view(win):
    import pyqtgraph.opengl as gl
    a = win.axis_mark
    assert not any(isinstance(i, gl.GLAxisItem) for i in win.view3d.items)         # nothing drawn at the 3D origin
    W, H = win.bench.width(), win.bench.height()
    assert not a.isHidden() and a.width() <= 100 and a.height() <= 100
    assert W - a.geometry().right() < 40 and H - a.geometry().bottom() < 40        # bottom right, clear of the edge
    assert a.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
    win.view3d.setCameraPosition(elevation=90, azimuth=-90)                         # from straight above: z at the eye
    top = {n: (dx, dy, depth) for n, _, dx, dy, depth in a.arrows()}
    assert top["z"][2] > 0.99 and abs(top["x"][0]) > 0.99 and abs(top["y"][1]) > 0.99
    win.view3d.setCameraPosition(elevation=0, azimuth=-90)                          # from the side: z up the screen
    side = {n: (dx, dy, depth) for n, _, dx, dy, depth in a.arrows()}
    assert side["z"][1] < -0.99 and abs(side["y"][2]) > 0.99
    assert a.grab().toImage().pixelColor(a.width() // 2, a.height() // 2).alpha() > 0      # it paints


def test_the_options_are_in_named_groups_with_the_common_first_and_the_rare_folded_away(win):
    assert [s.title for s in win.sections] == ["Scanning", "View", "Mesh", "CAD model", "Several scans of one object",
                                               "Scanner", "Advanced"]
    inside = {s.title: s.body.findChildren(QtWidgets.QWidget) for s in win.sections}
    assert win.mode_box in inside["Scanning"] and win.bright in inside["Scanning"]
    assert win.mesh_btn in inside["Mesh"] and win.modeller_box in inside["CAD model"]
    assert win.exporter_box in inside["CAD model"] and win.series_add_btn in inside["Several scans of one object"]
    for rare in (win.src_box, win.rec_btn, win.snap_btn, win.bayer_btn):
        assert rare in inside["Advanced"]
    win.options_btn.setChecked(True)
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    first, advanced = win.sections[0], win.sections[-1]
    assert first.mapTo(win.options, QtCore.QPoint(0, 0)).y() < win.sections[1].mapTo(win.options, QtCore.QPoint(0, 0)).y()
    assert win.mode_box.isVisible() and not win.src_box.isVisible()            # Advanced starts folded
    advanced.header.setChecked(True)
    assert win.src_box.isVisible()
    advanced.header.setChecked(False)
    assert not win.src_box.isVisible()


def test_settings_stays_at_the_foot_of_the_options_however_far_they_scroll(win):
    win.options_btn.setChecked(True)
    for _ in range(5):
        QtWidgets.QApplication.processEvents()
    assert win.options.height() > win.options_panel.height()                   # the groups do not all fit: they scroll
    assert win.settings_btn.isVisible() and win.settings_btn.parent() is win.options_panel
    foot = win.settings_btn.geometry()
    assert foot.bottom() <= win.options_panel.height() and foot.top() > win.options_panel.height() - 60
