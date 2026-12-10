# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline tests for the Main window in app/scandalous.py.

Qt runs with QT_QPA_PLATFORM=offscreen (exported by the Makefile).
The scanner driver (scandalous.interfaces.driver.get_driver) is patched to raise, so no hardware is ever opened.
"""
import importlib.util
import os
import time
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from app_parts import swap

# ---------------------------------------------------------------------------
# Load app/scandalous.py via importlib (app/ is not a package)
# ---------------------------------------------------------------------------

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")

@pytest.fixture(scope="session")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Shared QApplication (one per process)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# FakeSource: a QObject stand-in for Source that never starts a thread
# ---------------------------------------------------------------------------

class FakeSource(QtCore.QObject):
    frame = QtCore.Signal(object, object)
    points = QtCore.Signal(object, dict)
    info = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    button = QtCore.Signal(str)
    note = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, mode, replay=None, reconstruct=False, session=None):
        super().__init__()
        self.mode = mode
        self.replay = replay
        self.session = session
        self.paused = False
        self.color_pass = False
        self.running = True
        self.brightness = 8   # scandalous.scanning.brightness.DEFAULT
        self.sc = None
        self.recording = None
        self._started = False

    def start(self):
        self._started = True

    def wait(self, timeout=None):
        pass

    def isRunning(self):
        return False

    def set_paused(self, paused):
        self.paused = paused

    def set_brightness(self, level):
        self.brightness = level
        return level


# ---------------------------------------------------------------------------
# Fixture: Main window with FakeSource injected and Scanner blocked
# ---------------------------------------------------------------------------

@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    """Return a Main window whose Source is replaced with FakeSource and whose driver is the HX driver (no hardware
    is opened: FakeSource never runs the live loop that opens the scanner, and Main's construction only asks the
    driver for its presets)."""
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    # Also replace the Source class where the window looks it up, so toggle() creates FakeSource
    swap(monkeypatch, "Source", FakeSource)

    w = hxmod.Main()
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")    # never the real folders
    yield w

    # Teardown (monkeypatch puts Source back)
    w.close()


# ---------------------------------------------------------------------------
# Helper: pump the Qt event loop briefly
# ---------------------------------------------------------------------------

def pump(n=5):
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


# ---------------------------------------------------------------------------
# Tests: Scanner is never opened
# ---------------------------------------------------------------------------

def test_window_title_is_scandalous(win):
    """The main window's title is the app's name: Scandalous."""
    assert win.windowTitle() == "Scandalous"


def test_scanner_never_opened(win, hxmod):
    """No scanner is ever opened during the test suite: the driver is the HX driver, but it is only asked for its
    presets at construction; the live loop that opens the hardware is a FakeSource and never runs."""
    from scandalous.interfaces import driver
    d = driver.get_driver()
    assert d is not None and d._sc is None       # the HX driver, never opened (no hardware in tests)
    assert win.source is None                    # nothing has been started: the scanner was not opened


def test_main_says_no_driver_when_only_the_fake_is_installed(hxmod, monkeypatch):
    """With no scanner driver that works (only the fake), main() shows a status message saying no
    scanner driver is installed. The app still starts, opens scan files and replays with the fake driver."""
    import sys
    from scandalous import ext

    # Only the fake is listed, as when the scanner's driver folder is missing or does not load.
    monkeypatch.setattr(sys, "argv", ["scandalous"])
    fake_impls = [{"name": "fake", "display": "Fake (synthetic frames)", "version": "1.0",
                   "source": "folder", "chosen": True, "broken": None}]
    monkeypatch.setattr(ext, "list_implementations", lambda point, **kw: fake_impls if point == "driver" else [])
    monkeypatch.setattr(ext, "broken_notes", lambda point, **kw: "")
    monkeypatch.setattr(ext, "_POINTS", {"driver": {}})

    # Patch Main so we can observe the status bar message without running the full Qt event loop.
    messages = []
    class FakeMain:
        def __init__(self, replay=None):
            self.mode_box = type("MB", (), {"findData": lambda self, k: 0, "setCurrentIndex": lambda self, i: None})()
            self._sb = type("SB", (), {"showMessage": lambda self, m, ms: messages.append(m)})()
        def statusBar(self):
            return self._sb
        def show(self):
            pass
    monkeypatch.setattr(hxmod, "Main", FakeMain)
    monkeypatch.setattr(hxmod, "limit_memory", lambda *a, **k: None)
    monkeypatch.setattr(hxmod.QtWidgets.QApplication, "exec", lambda *a: 0)   # main() must return: no event loop

    # Patch sys.exit so main() returns instead of exiting.
    monkeypatch.setattr(sys, "exit", lambda *a: None)

    hxmod.main()
    assert any("no scanner driver is installed" in m for m in messages), f"expected the no-driver note, got {messages}"


def test_main_says_nothing_when_a_driver_is_installed(hxmod, monkeypatch):
    """When a scanner driver is there and loads, main() does not show the no-driver message."""
    import sys
    from scandalous import ext

    monkeypatch.setattr(sys, "argv", ["scandalous"])
    fake_impls = [
        {"name": "fake", "display": "Fake (synthetic frames)", "version": "1.0",
         "source": "folder", "chosen": False, "broken": None},
        {"name": "einscan_hx", "display": "EinScan HX", "version": "1.0",
         "source": "folder", "chosen": True, "broken": None},
    ]
    monkeypatch.setattr(ext, "list_implementations", lambda point, **kw: fake_impls if point == "driver" else [])
    monkeypatch.setattr(ext, "broken_notes", lambda point, **kw: "")
    monkeypatch.setattr(ext, "_POINTS", {"driver": {}})

    messages = []
    class FakeMain:
        def __init__(self, replay=None):
            self.mode_box = type("MB", (), {"findData": lambda self, k: 0, "setCurrentIndex": lambda self, i: None})()
            self._sb = type("SB", (), {"showMessage": lambda self, m, ms: messages.append(m)})()
        def statusBar(self):
            return self._sb
        def show(self):
            pass
    monkeypatch.setattr(hxmod, "Main", FakeMain)
    monkeypatch.setattr(hxmod, "limit_memory", lambda *a, **k: None)
    monkeypatch.setattr(hxmod.QtWidgets.QApplication, "exec", lambda *a: 0)   # main() must return: no event loop
    monkeypatch.setattr(sys, "exit", lambda *a: None)

    hxmod.main()
    assert not any("no scanner driver is installed" in m for m in messages), f"unexpected no-driver note: {messages}"


# ---------------------------------------------------------------------------
# Tests: toggle() / lights-on question
# ---------------------------------------------------------------------------

def test_toggle_laser_mode_asks_lights_on_question(win, hxmod):
    """In a laser mode, toggle() must ask the 'Lights on' question."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("laser"))
    win.src_box.setCurrentIndex(0)  # scanner (not replay), so the question fires

    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.No) as mq:
        win.toggle()
        mq.assert_called_once()
        args = mq.call_args[0]
        assert "Lights on" in args[1]


def test_toggle_no_answer_starts_nothing(win, hxmod):
    """Answering No to the lights-on question must leave self.source as None."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("laser"))
    win.src_box.setCurrentIndex(0)

    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.No):
        win.toggle()
    assert win.source is None


def test_toggle_yes_answer_starts_source(win, hxmod):
    """Answering Yes must set self.source and call start()."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("laser"))
    win.src_box.setCurrentIndex(0)

    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.Yes):
        win.toggle()
    assert win.source is not None
    assert win.source._started


# ---------------------------------------------------------------------------
# Tests: handheld live start begins paused with banner
# ---------------------------------------------------------------------------

def test_handheld_live_start_begins_paused(win, hxmod):
    """A live handheld start must begin paused (trigger starts the scan)."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("handheld"))
    win.src_box.setCurrentIndex(0)  # live (not replay)

    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.Yes):
        win.toggle()

    assert win.source is not None
    assert win.source.paused is True


def test_handheld_live_start_banner_text(win, hxmod):
    """The banner must read 'Pull trigger to start' after a live handheld start."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("handheld"))
    win.src_box.setCurrentIndex(0)

    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.Yes):
        win.toggle()

    assert "Pull trigger to start" in win.dist.text()


# ---------------------------------------------------------------------------
# Tests: on_button('func') — pause / resume toggle
# ---------------------------------------------------------------------------

def _start_handheld(win):
    """Start a live handheld source, return it."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("handheld"))
    win.src_box.setCurrentIndex(0)
    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.Yes):
        win.toggle()
    return win.source


def test_on_button_func_pauses_running_source(win):
    src = _start_handheld(win)
    # source starts paused (handheld live); manually set it running first
    src.paused = False
    win.on_button("func")
    assert src.paused is True
    assert "Laser off" in win.dist.text() or "pull trigger" in win.dist.text()


def test_on_button_func_resumes_paused_source(win):
    src = _start_handheld(win)
    src.paused = True
    shown = []                      # what the pill says at the moment the scanner is told
    told = src.set_paused
    src.set_paused = lambda paused: (shown.append((win.dist.text(), not win.dist.isHidden())), told(paused))
    win.on_button("func")
    assert src.paused is False
    # the words change before the laser is switched, so a pull shows at once (2026-11-28: it lagged the pull)
    assert shown == [("Starting…", True)]


def test_scan_warns_when_another_program_fills_the_gpu(win, hxmod):
    # 2026-11-28: another job held 29 of the card's 32 GB, every GPU step fell back to the CPU, and nothing said so
    from scandalous import gpu
    with mock.patch.object(gpu, "room", return_value=(1 << 30, 32 << 30)):
        win._gpu_look.join()
        _start_handheld(win)
        assert "GPU is busy" in win.agent.text() and "Pull the scanner's trigger" in win.agent.text()
        assert "the CPU (the GPU is full" in hxmod.gpu_for_job() and gpu.cupy() is None
    with mock.patch.object(gpu, "room", return_value=(20 << 30, 32 << 30)):
        win.toggle(); win.on_finished() if win.source is not None else None
        _start_handheld(win)
        assert "GPU is busy" not in win.agent.text()
        assert hxmod.gpu_for_job() == "the GPU"
    with mock.patch.object(gpu, "room", return_value=None):
        assert hxmod.gpu_for_job() == "the CPU"
    gpu.reset()


def test_progress_bar_follows_a_job(win, hxmod):
    seen = []
    job = hxmod.MeshWorker(None, "x.stl")
    job.progress.connect(lambda lo, hi, s: seen.append((lo, hi)))
    win.watch(job)
    assert not win.progress.isHidden()
    for name, _ in hxmod.MESH_STEPS:
        job.step(name)
    assert seen[0][0] == 0 and abs(seen[-1][1] - 1) < 1e-9
    assert all(a[1] == b[0] for a, b in zip(seen, seen[1:]))            # each step starts where the last ended
    lo, hi, _, t0 = win._step
    at = [win.progress_now(t0 + t) for t in (0, 1, 5, 500)]
    assert at == sorted(at) and at[0] == lo and at[-1] < hi + 1e-9      # moves on, never past the step's end
    assert win.progress_now(t0 + 5) < hi                                # a step that runs long is never shown done
    job.finished.emit()
    assert win.progress.isHidden()


def _tracked(distance=452.0, range="ok"):
    return {"tracked": True, "markers": 8, "matched": 8, "distance": distance, "range": range, "scanner": (0, 0, 400),
            "frame": 1}


def test_a_frame_arriving_after_the_pause_leaves_the_pause_banner(win):
    # The frame being worked on when the trigger is pulled is handed on after the pause. Its distance used to write
    # "452 mm  good" over the pause banner, and nothing wrote the banner again: the scan looked as if it ran on.
    src = _start_handheld(win)
    src.paused = False
    win.on_points(np.zeros((0, 3), np.float32), _tracked())
    assert "good" in win.dist.text()
    win.on_button("func")
    win.on_points(np.zeros((0, 3), np.float32), _tracked())
    assert win.dist.text() == "Laser off: pull trigger to resume"
    win.on_button("func")                                                # resumed: the distance shows again
    win.on_points(np.zeros((0, 3), np.float32), _tracked())
    assert "good" in win.dist.text()


def test_on_button_func_banner_paused(win):
    src = _start_handheld(win)
    src.paused = False
    win.on_button("func")
    assert "Laser off: pull trigger to resume" in win.dist.text()


def test_on_button_func_banner_running(win):
    src = _start_handheld(win)
    src.paused = True
    win.on_button("func")
    assert "Starting…" in win.dist.text()


# ---------------------------------------------------------------------------
# Tests: on_button left/right steps brightness, clamped at both ends
# ---------------------------------------------------------------------------

def test_on_button_right_steps_brightness_up(win):
    idx0 = win.bright.currentIndex()
    win.on_button("right")
    assert win.bright.currentIndex() == idx0 + 1


def test_on_button_left_steps_brightness_down(win):
    win.bright.setCurrentIndex(3)
    win.on_button("left")
    assert win.bright.currentIndex() == 2


def test_on_button_right_stops_at_last(win):
    win.bright.setCurrentIndex(win.bright.count() - 1)
    win.on_button("right")
    assert win.bright.currentIndex() == win.bright.count() - 1


def test_on_button_left_stops_at_first(win):
    win.bright.setCurrentIndex(0)
    win.on_button("left")
    assert win.bright.currentIndex() == 0


# ---------------------------------------------------------------------------
# Tests: on_button up/down changes view distance
# ---------------------------------------------------------------------------

def test_on_button_up_decreases_distance(win):
    win.view3d.setCameraPosition(distance=600)
    d0 = win.view3d.opts["distance"]
    win.on_button("up")
    assert win.view3d.opts["distance"] < d0


def test_on_button_down_increases_distance(win):
    win.view3d.setCameraPosition(distance=600)
    d0 = win.view3d.opts["distance"]
    win.on_button("down")
    assert win.view3d.opts["distance"] > d0


# ---------------------------------------------------------------------------
# Tests: on_button func_double resets view, func_long calls make_mesh(auto=True)
# ---------------------------------------------------------------------------

def test_on_button_func_double_resets_view(win):
    with mock.patch.object(win, "reset_view") as rv:
        win.on_button("func_double")
        rv.assert_called_once()


def test_on_button_func_long_calls_make_mesh_auto(win):
    with mock.patch.object(win, "make_mesh") as mm:
        win.on_button("func_long")
        mm.assert_called_once_with(auto=True)


# ---------------------------------------------------------------------------
# Tests: make_mesh with no scan shows message and starts no worker
# ---------------------------------------------------------------------------

def test_make_mesh_no_scan_shows_message(win):
    win.session = None
    win.make_mesh()
    msg = win.statusBar().currentMessage()
    assert "Laser scan" in msg or "Scan something" in msg


def test_make_mesh_no_scan_starts_no_worker(win):
    win.session = None
    win.make_mesh()
    # mesher attribute should not exist or not be running
    assert getattr(win, "mesher", None) is None or not win.mesher.isRunning()


# ---------------------------------------------------------------------------
# FakeSession helpers for MeshWorker and SeriesAddWorker tests
# ---------------------------------------------------------------------------

class FakeSession:
    """Minimal stand-in for HandheldSession used in worker tests."""

    def __init__(self, n_points=5000):
        self._n = n_points
        self.n_points = n_points

    def cleaned(self, log=print):
        rng = np.random.default_rng(42)
        P = rng.uniform(-30, 30, (self._n, 3)).astype(np.float32)
        O = (P + rng.uniform(-5, 5, P.shape)).astype(np.float32)
        FR = np.zeros(self._n, np.int32)
        board = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # floor at z=0 normal +z
        return {"points": P, "origins": O, "frames": FR, "board": board}


# ---------------------------------------------------------------------------
# Tests: MeshWorker — fewer than 1000 points reports 'Not enough points'
# ---------------------------------------------------------------------------

def test_mesh_worker_too_few_points(hxmod, tmp_path):
    path = str(tmp_path / "out.stl")
    session = FakeSession(n_points=10)
    results = []

    worker = hxmod.MeshWorker(session, path)
    worker.done.connect(lambda V, F, scan, msg: results.append(msg))
    worker.run()   # call directly (synchronous, same thread → direct signal delivery)

    assert len(results) == 1
    assert "Not enough points" in results[0]


# ---------------------------------------------------------------------------
# Tests: MeshWorker — enough points writes the three output files
# ---------------------------------------------------------------------------

def test_mesh_worker_writes_files(hxmod, tmp_path):
    """MeshWorker must write NAME.stl, NAME_mesh.ply and NAME_scan.npz."""
    path = str(tmp_path / "scan.stl")
    session = FakeSession(n_points=5000)
    results = []

    # Synthetic V/F for the mesh
    rng = np.random.default_rng(1)
    fake_V = rng.uniform(-20, 20, (100, 3)).astype(np.float32)
    fake_F = np.arange(99).reshape(33, 3).astype(np.int32)

    with mock.patch("scandalous.scanning.scan.mesh_scan", return_value=(fake_V, fake_F)), \
         mock.patch("scandalous.scanning.scan.level_on_board", return_value=fake_V):
        worker = hxmod.MeshWorker(session, path)
        worker.done.connect(lambda V, F, scan, msg: results.append((V, F, msg)))
        worker.run()

    assert len(results) == 1
    V_out, F_out, msg = results[0]
    assert V_out is not None, f"Expected mesh, got: {msg}"

    stl_path = tmp_path / "scan.stl"
    ply_path = tmp_path / "scan_mesh.ply"
    npz_path = tmp_path / "scan_scan.npz"

    assert stl_path.exists(), "NAME.stl was not written"
    assert ply_path.exists(), "NAME_mesh.ply was not written"
    assert npz_path.exists(), "NAME_scan.npz was not written"
    assert (tmp_path / "scan_cloud.ply").exists(), "NAME_cloud.ply (the fused cloud) was not written"


# ---------------------------------------------------------------------------
# Tests: SeriesAddWorker — writes part_NN_scan.npz
# ---------------------------------------------------------------------------

def test_series_add_worker_writes_npz(hxmod, tmp_path):
    series_dir = tmp_path / "hx_series"
    path = str(series_dir / "part_01_scan.npz")
    session = FakeSession(n_points=5000)
    results = []

    worker = hxmod.SeriesAddWorker(session, path)
    worker.done.connect(lambda scan, msg: results.append((scan, msg)))
    worker.run()

    assert len(results) == 1
    scan, msg = results[0]
    assert scan is not None, f"Expected scan dict, got: {msg}"
    assert (series_dir / "part_01_scan.npz").exists(), "part_01_scan.npz was not written"


def test_series_add_worker_too_few_points(hxmod, tmp_path):
    path = str(tmp_path / "part_01_scan.npz")
    session = FakeSession(n_points=5)
    results = []

    worker = hxmod.SeriesAddWorker(session, path)
    worker.done.connect(lambda scan, msg: results.append((scan, msg)))
    worker.run()

    assert results[0][0] is None
    assert "Not enough points" in results[0][1]


# ---------------------------------------------------------------------------
# Tests: scan-series flow — merge_series with <2 parts starts no worker
# ---------------------------------------------------------------------------

def test_merge_series_requires_two_parts(win, hxmod):
    """merge_series with fewer than two parts must start no SeriesMergeWorker."""
    win.series = []  # zero parts
    win.merge_series()
    assert win.series_worker is None or not win.series_worker.isRunning()

    win.series = [{"points": np.zeros((10, 3), np.float32)}]  # one part
    win.merge_series()
    assert win.series_worker is None or not win.series_worker.isRunning()


# ---------------------------------------------------------------------------
# Tests: live view hides unconfirmed points
# ---------------------------------------------------------------------------

def _flat(n=300, seed=0):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(0, 20, n), r.uniform(0, 20, n), np.full(n, 400.0)].astype(np.float32)


def test_live_view_hides_points_until_other_passes_confirm_them(win):
    info = {}
    win.on_points(_flat(), dict(info, frame=0))
    assert len(win.shown_points()) == 0
    for f in (100, 200):                                 # passes seconds apart, in the scanner's 55 frames a second
        win.on_points(_flat(seed=f), dict(info, frame=f))
    stray = np.c_[np.linspace(0, 30, 40), np.full(40, 10.0), np.full(40, 420.0)].astype(np.float32)
    win.on_points(stray, dict(info, frame=205))
    shown = win.shown_points()
    assert len(shown) > 0 and not (shown[:, 2] > 410).any()
    win.unconfirmed_box.setChecked(True)
    assert len(win.shown_points()) == win.cloud_n


def test_clear_3d_resets_live_support(win):
    win.on_points(_flat(), {"frame": 0})
    assert win.support is not None
    win.clear_cloud()
    assert win.support is None and win.cloud_rows == []


def test_live_cloud_is_drawn_solid_and_shaded(win):
    # additive blending summed a dense scan to a white blob (2026-11-23); points are now opaque and lit by their normals
    r = np.random.default_rng(3)
    d = r.normal(size=(3000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    dome = (np.array([0, 0, 400.0]) + 20 * d * np.array([1, 1, -1]) * np.sign(d[:, 2:3])).astype(np.float32)
    win.on_points(dome, {"fan": 0, "segments": 3})
    win.draw_cloud()
    from pyqtgraph.opengl.GLGraphicsItem import GLOptions
    assert win.cloud._GLGraphicsItem__glOpts == GLOptions["opaque"]
    col = win.cloud_colors(wait=True)
    assert col.shape == (3000, 4) and np.ptp(col[:, :3].sum(1)) > 0.3      # lit faces differ from shadowed ones


def test_the_handheld_cloud_is_drawn_as_a_surface_that_sweeps_fill_in(win):
    # 2026-11-28: every laser point was drawn as a 2-pixel dot, so a scan showed as the stripes of its first sweeps
    x = np.linspace(0, 40, 2000)
    stripe = lambda y: np.c_[x, np.full_like(x, y), np.full_like(x, 400.0)].astype(np.float32)
    win.on_points(stripe(0.2), {"frame": 0})
    n1 = win.cloud_n
    assert abs(n1 - 40 / win.support.dot) <= 2 and len(win.cloud_rows[0]) == n1 # one point for each small cell, not 2000
    win.on_points(stripe(0.2), {"frame": 100})
    assert win.cloud_n == n1 and len(win.cloud_chunks) == 1                     # the same ground again draws nothing new
    win.on_points(stripe(1.2), {"frame": 200})
    assert win.cloud_n == 2 * n1                                                # the sweep beside it fills in
    assert win.dots() == {"size": 1.3 * win.support.dot, "pxMode": False}       # dots the size of their cells
    assert win.support.dot <= 0.5                                               # 0.8 mm cells drew dots that were too big
    win.clear_cloud()
    win.on_points(stripe(0.4), {"fan": 0, "segments": 1})                       # not handheld: every point, as before
    assert win.cloud_n == 2000 and win.dots() == {"size": 2.0, "pxMode": True}


def test_a_chunk_is_lit_three_times_and_then_left_alone(win, hxmod):
    # a stripe is first lit when its only neighbours are its own line, so it is lit again once sweeps have filled in
    # around it; lighting it over and over made the cloud shimmer for as long as the scan went on (2026-11-28)
    r = np.random.default_rng(3)
    win.on_points(np.c_[r.uniform(0, 30, (500, 2)), np.full(500, 400.0)].astype(np.float32), {"fan": 0, "segments": 3})
    v = win.cloud_shading[id(win.cloud_chunks[0])]
    win.cloud_colors(wait=True)
    assert v[1] == 1
    win.cloud_colors(wait=True)
    assert v[1] == 1                                                            # not yet: nothing has filled in
    v[2] -= hxmod.Main.SHADE_AGAIN_S + 0.1
    win.cloud_colors(wait=True)
    assert v[1] == 2
    v[2] -= hxmod.Main.SHADE_LAST_S
    win.cloud_colors(wait=True)
    assert v[1] == 3
    v[2] -= 1000
    win.cloud_colors(wait=True)
    assert v[1] == 3                                                            # and never again


def test_a_point_in_shadow_is_still_seen():
    # on the view's dark ground a point lit near black read as a point removed
    from scandalous.scanning.live_shade import BASE, shade
    away = shade(np.array([[0.0, 0.0, -1.0], [-0.35, 0.45, -0.82]]))             # facing straight away from the light
    assert away[:, :3].min() > 0.25 and np.all(away[:, :3] >= 0.49 * BASE)
    assert shade(np.array([[0.35, -0.45, 0.82]]))[0, :3].sum() > away[0, :3].sum() + 0.5      # and still plainly shaded


def test_lighting_the_live_cloud_does_not_hold_up_the_view(win, hxmod, qapp):
    # 2026-11-28: the lighting ran in the draw, on the UI thread, and froze the view for up to 7 s at a time on a real
    # scan. A draw now shows new points plain at once, and their lighting arrives from its own thread.
    import threading
    import time
    from scandalous.scanning.live_shade import UNLIT
    seen = []
    import app.window.cloud as cloud                     # the part of the window that lights the live cloud
    light = cloud.lit
    cloud.lit = lambda *a: (seen.append(threading.current_thread()), light(*a))[1]
    try:
        r = np.random.default_rng(3)
        d = r.normal(size=(3000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        win.on_points((np.array([0, 0, 400.0]) + 20 * d).astype(np.float32), {"fan": 0, "segments": 3})
        col = win.cloud_colors()
        assert np.allclose(col, UNLIT)                                  # drawn plain, without waiting
        end = time.time() + 10
        while (win._shading or not seen) and time.time() < end:
            qapp.processEvents(); time.sleep(0.01)
        assert seen[0] is not threading.main_thread()
        assert np.ptp(win.cloud_colors()[:, :3].sum(1)) > 0.3           # and lit once the colours are back
    finally:
        cloud.lit = light


def test_static_laser_points_are_always_shown(win):
    win.on_points(_flat(), {"fan": 0, "segments": 3})
    assert len(win.shown_points()) == 300


# ---------------------------------------------------------------------------
# Tests: add_saved_scans_to_series
# ---------------------------------------------------------------------------

def _make_scan_npz(tmp_path, name, n_points=2000):
    """Write a minimal *_scan.npz and return its path."""
    path = tmp_path / name
    np.savez(path,
             points=np.zeros((n_points, 3), np.float32),
             origins=np.zeros((n_points, 3), np.float32),
             board=np.zeros((4, 4), np.float32))
    return str(path)


def test_add_saved_scans_adds_to_series(win, tmp_path):
    """Good *_scan.npz files are appended to self.series."""
    win.series = []
    p = _make_scan_npz(tmp_path, "test_scan.npz")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([p], "")):
        win.add_saved_scans_to_series()
    assert len(win.series) == 1


def test_add_saved_scans_merge_enabled_after_two(win, tmp_path):
    """Merge button becomes enabled once series has 2+ scans."""
    win.series = []
    p1 = _make_scan_npz(tmp_path, "a_scan.npz")
    p2 = _make_scan_npz(tmp_path, "b_scan.npz")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([p1, p2], "")):
        win.add_saved_scans_to_series()
    assert win.series_merge_btn.isEnabled()


def test_add_saved_scans_cancel_changes_nothing(win, tmp_path):
    """Cancelling the dialog (empty list) leaves series untouched."""
    win.series = []
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([], "")):
        win.add_saved_scans_to_series()
    assert win.series == []


def test_add_saved_scans_skip_missing_keys(win, tmp_path):
    """Files missing required keys are skipped; a status message names them."""
    win.series = []
    path = tmp_path / "bad_scan.npz"
    np.savez(str(path), points=np.zeros((2000, 3), np.float32))  # no origins or board
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([str(path)], "")):
        win.add_saved_scans_to_series()
    assert win.series == []


def test_add_saved_scans_skip_too_few_points(win, tmp_path):
    """Files with < 1000 points are skipped."""
    win.series = []
    p = _make_scan_npz(tmp_path, "small_scan.npz", n_points=500)
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([p], "")):
        win.add_saved_scans_to_series()
    assert win.series == []


def test_add_saved_scans_skip_bad_keep_good(win, tmp_path):
    """Bad files in a pick are skipped; good files are still added."""
    win.series = []
    good = _make_scan_npz(tmp_path, "good_scan.npz")
    bad = tmp_path / "bad_scan.npz"
    bad.write_bytes(b"not a zip")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames",
                    return_value=([str(bad), good], "")):
        win.add_saved_scans_to_series()
    assert len(win.series) == 1


def test_add_saved_scans_resets_cache(win, tmp_path):
    """Adding a saved scan resets series_picks / series_cache / series_fits / series_path."""
    win.series = []
    win.series_picks = [0, 1]
    win.series_cache = {"k": "v"}
    win.series_fits = {"f": "v"}
    win.series_path = "/some/path"
    p = _make_scan_npz(tmp_path, "r_scan.npz")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([p], "")):
        win.add_saved_scans_to_series()
    assert win.series_picks == []
    assert win.series_cache == {}
    assert win.series_fits is None
    assert win.series_path is None


def test_add_saved_scans_mixed_with_live(win, tmp_path):
    """File scans and live scans coexist in one series."""
    # Simulate a live scan already in series
    live_scan = {"points": np.zeros((2000, 3), np.float32),
                 "origins": np.zeros((2000, 3), np.float32),
                 "board": np.zeros((4, 4), np.float32)}
    win.series = [live_scan]
    p = _make_scan_npz(tmp_path, "file_scan.npz")
    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileNames", return_value=([p], "")):
        win.add_saved_scans_to_series()
    assert len(win.series) == 2
    assert win.series_merge_btn.isEnabled()


def test_add_saved_scans_btn_disabled_while_busy(win, tmp_path):
    """The button is disabled while series_busy() returns True."""
    # Simulate a busy worker
    class _FakeWorker:
        def isRunning(self):
            return True
    win.series_worker = _FakeWorker()
    win.update_series()
    assert not win.series_add_saved_btn.isEnabled()
    win.series_worker = None


# ---------------------------------------------------------------------------
# Tests: color pass (scanner modes and the button)
# ---------------------------------------------------------------------------

def _real_source_class():
    """The real Source class (the win fixture swaps the module's Source for FakeSource)."""
    spec = importlib.util.spec_from_file_location("hxscan_color", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Ctl:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, a))


class _Session:
    def __init__(self):
        self.color_frames, self.processed = [], []
        self.gate = _Gate()

    def add_color(self, bayer, frame_id):
        self.color_frames.append(frame_id)

    def process(self, imgs, frame_id, laser=True):
        self.processed.append((frame_id, laser))
        return np.zeros((0, 3), np.float32), {"range": "ok"}

    def track(self, imgs, frame_id, laser=True):
        """A tracked frame: in range, with no job. The worker-pool test only needs the method to exist so
        `_start_pool` sees the session can track; the pool branch of `_emit` is not exercised here."""
        return {"range": "ok", "tracked": True}, None


class _Gate:
    def reset(self):
        pass


class _Sc:
    """A fake scanner driver for the Source tests: it records the ctl calls and answers the driver's
    emitter_on / emitter_off by the mode's emitter capability (laser -> laser_work_mode, projector ->
    projector_control), so the app's update_laser / update_projector / set_color_pass reach the ctl."""

    def __init__(self):
        self.ctl = _Ctl()

    @property
    def control(self):
        return self.ctl

    def emitter_on(self, mode):
        if mode.emitter == "laser":
            self.ctl.laser_work_mode(4)
        elif mode.emitter == "projector":
            self.ctl.projector_control(3)

    def emitter_off(self, mode):
        if mode.emitter == "laser":
            self.ctl.laser_work_mode(1)
        elif mode.emitter == "projector":
            self.ctl.projector_control(1)

    def leds_off(self, mode):
        self.ctl.leds(False)

    def leds_on(self, mode):
        self.ctl.leds(True)


def _source(mod):
    from scandalous.interfaces import mode as MODES
    src = mod.Source(MODES.get_mode("handheld"), session=_Session())
    src.sc = _Sc()
    src.laser_on = True
    return src


def test_color_pass_turns_the_lasers_off_and_switches_to_color_frames(qapp):
    mod = _real_source_class()
    src = _source(mod)
    src.set_color_pass(True)
    calls = src.sc.ctl.calls
    assert ("laser_work_mode", (1,)) in calls and ("color_strobe_mode", (3,)) in calls
    assert calls[-1] == ("trigger_mode", (3,)) and not src.laser_on
    src.sc.ctl.calls.clear()
    src.paused = False
    src.update_laser()                                   # the trigger or range gate must not relight the laser
    assert ("laser_work_mode", (4,)) not in src.sc.ctl.calls
    src.set_color_pass(False)
    calls = src.sc.ctl.calls
    assert ("color_strobe_mode", (1,)) in calls and ("trigger_mode", (1,)) in calls
    assert ("laser_work_mode", (4,)) in calls and src.laser_on


def test_color_pass_keeps_color_frames_and_tracks_without_laser_lines(qapp):
    from scandalous.scanning.frames import COLOR_MARK, FRAME_BYTES
    mod = _real_source_class()
    src = _source(mod)
    mono = bytes(FRAME_BYTES)
    color = COLOR_MARK + bytes(FRAME_BYTES - len(COLOR_MARK))
    src._emit(color); src.frame_id += 1
    src._emit(mono); src.frame_id += 1
    assert src.session.color_frames == [] and src.session.processed == [(1, True)]
    src.set_color_pass(True)
    src.paused = True                                    # a color pass keeps tracking even while the laser scan is paused
    src._emit(color); src.frame_id += 1
    src._emit(mono)
    assert src.session.color_frames == [2] and src.session.processed[-1] == (3, False)


def test_status_light_follows_the_scan_and_is_sent_only_on_change(qapp):
    mod = _real_source_class()
    src = _source(mod)
    good = {"tracked": True, "distance": 450.0, "range": "ok"}
    for info in (good, good, dict(good, range="too far"), {"tracked": False}, dict(good, distance=float("nan")), good):
        src.update_status_light(info)
    src.update_status_light(None)                        # the scan stopped
    sent = [a[0] for n, a in src.sc.ctl.calls if n == "indication"]
    assert sent == [3, 1, 2, 3, 0]                       # green, red (out of range, then lost: no repeat), blue, green, off


def test_color_pass_button(win):
    assert not win.color_btn.isEnabled()
    calls = []
    win.source = type("S", (), {"session": object(), "replay": "x.raw",
                                "set_color_pass": lambda self, on: calls.append(on)})()
    win.color_btn.setEnabled(True)
    win.color_btn.setChecked(True)
    win.color_btn.setChecked(False)
    assert calls == [True, False]
    win.source = None
    win.color_btn.setChecked(True)                      # nothing running: the button springs back
    assert not win.color_btn.isChecked()


def test_scan_setup_selector_sets_the_session_board_mode(win):
    from scandalous.scanning.scan import HandheldSession
    win.session = HandheldSession(recon=object())
    win.setup_box.setCurrentIndex(1)
    assert win.session.board_mode is False
    win.setup_box.setCurrentIndex(0)
    assert win.session.board_mode is True
    win.session = None


# ---------------------------------------------------------------------------
# Tests: Record raw can be armed before Start
# ---------------------------------------------------------------------------

def test_record_raw_button_stays_checked_when_no_source(win):
    """Checking Record raw while stopped must not uncheck the button."""
    assert win.source is None
    win.rec_btn.setChecked(True)
    assert win.rec_btn.isChecked()


def test_record_raw_armed_before_start_opens_file_on_toggle(win, tmp_path):
    """When Record raw is checked before Start, the source gets a recording file
    opened before the first frame."""
    # Arm the button while stopped.
    win.rec_btn.setChecked(True)
    assert win.rec_btn.isChecked()

    # Use a replay source (no hardware, no lights-on dialog).
    win.src_box.setCurrentIndex(1)
    win.mode_box.setCurrentIndex(win.mode_box.findData("preview"))

    # Redirect the recording path to tmp_path.
    captured = {}

    def fake_open_recording(self, source):
        path = str(tmp_path / "test_recording.raw")
        source.recording = open(path, "wb")
        captured["path"] = path
        captured["source"] = source

    with mock.patch.object(type(win), "_open_recording", fake_open_recording), \
         mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileName",
                    return_value=(str(tmp_path / "dummy.raw"), "")):
        # Create a dummy replay file so Source won't error.
        (tmp_path / "dummy.raw").write_bytes(b"\x00" * 0)
        win.toggle()

    assert win.source is not None, "source should have started"
    assert win.source.recording is not None, "recording file must be open on the source"
    assert "path" in captured, "_open_recording was not called"

    # Cleanup: close the file.
    win.source.recording.close()
    win.source.recording = None


def test_record_raw_not_checked_before_start_no_recording(win, tmp_path):
    """When Record raw is NOT checked before Start, no recording file is opened."""
    win.rec_btn.setChecked(False)
    win.src_box.setCurrentIndex(1)
    win.mode_box.setCurrentIndex(win.mode_box.findData("preview"))

    opened = []

    def fake_open_recording(self, source):
        opened.append(source)

    with mock.patch.object(type(win), "_open_recording", fake_open_recording), \
         mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileName",
                    return_value=(str(tmp_path / "dummy.raw"), "")):
        (tmp_path / "dummy.raw").write_bytes(b"\x00" * 0)
        win.toggle()

    assert opened == [], "_open_recording should not be called when button is unchecked"
    assert win.source is not None
    assert win.source.recording is None


def test_record_raw_checked_during_run_opens_file(win, tmp_path):
    """Checking Record raw while a source is running opens the recording file."""
    win.rec_btn.setChecked(False)
    win.src_box.setCurrentIndex(1)
    win.mode_box.setCurrentIndex(win.mode_box.findData("preview"))

    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileName",
                    return_value=(str(tmp_path / "dummy.raw"), "")):
        (tmp_path / "dummy.raw").write_bytes(b"\x00" * 0)
        win.toggle()

    assert win.source is not None
    assert win.source.recording is None

    path = str(tmp_path / "live_rec.raw")
    with mock.patch.object(win, "_open_recording",
                           side_effect=lambda src: setattr(src, "recording", open(path, "wb"))):
        win.rec_btn.setChecked(True)

    assert win.source.recording is not None
    win.source.recording.close()
    win.source.recording = None


def test_record_raw_uncheck_during_run_closes_file(win, tmp_path):
    """Unchecking Record raw while a source is running closes the open file."""
    win.src_box.setCurrentIndex(1)
    win.mode_box.setCurrentIndex(win.mode_box.findData("preview"))
    win.rec_btn.setChecked(False)

    with mock.patch("PySide6.QtWidgets.QFileDialog.getOpenFileName",
                    return_value=(str(tmp_path / "dummy.raw"), "")):
        (tmp_path / "dummy.raw").write_bytes(b"\x00" * 0)
        win.toggle()

    assert win.source is not None

    # Directly plant a recording file on the source (as if record(True) already ran).
    path = str(tmp_path / "close_me.raw")
    f = open(path, "wb")
    win.source.recording = f

    # Trigger the "off" branch of record() directly (bypassing Qt signals) to
    # simulate the user unchecking the button while a recording is open.
    win.record(False)

    # The file should now be closed.
    assert f.closed
    assert win.source.recording is None


# ---------------------------------------------------------------------------
# Tests: one button. SCAN starts, STOP cleans, meshes and saves; the rest is inferred or under Options
# ---------------------------------------------------------------------------

def test_the_panel_shows_one_button_and_keeps_the_rest_under_options(win):
    win.show(); pump()
    assert win.start_btn.text() == "SCAN" and win.start_btn.isVisible() and win.agent.isVisible()
    old = (win.src_box, win.mode_box, win.setup_box, win.color_btn, win.bright, win.snap_btn, win.rec_btn, win.bayer_btn,
           win.clear_btn, win.follow_box, win.unconfirmed_box, win.reset_view_btn, win.ply_btn, win.cad_btn,
           win.claude_btn, win.mesh_btn, win.res_box, win.series_add_btn, win.series_merge_btn)
    assert not any(w.isVisible() for w in old)
    assert sorted(b.text() or b.accessibleName() for b in win.findChildren(QtWidgets.QAbstractButton) if b.isVisible()
                  and b.window() is win) == ["Open", "Options", "RESET", "SCAN", "Save as"]      # the file card's icons + RESET
    win.options_btn.setChecked(True); pump()
    rare = (win.src_box, win.snap_btn, win.rec_btn, win.bayer_btn)         # under Advanced, which starts folded
    assert all(w.isVisible() for w in old if w not in rare) and not any(w.isVisible() for w in rare)
    win.sections[-1].header.setChecked(True); pump()
    assert all(w.isVisible() for w in old)
    # the defaults are the inferred ones
    assert win.mode_box.currentData() == "handheld" and win.setup_box.currentData() is True
    assert win.res_box.currentData() is None and win.follow_box.isChecked() and not win.unconfirmed_box.isChecked()


def test_scan_asks_nothing_and_records_the_scan_by_itself(win, tmp_path):
    with mock.patch.object(QtWidgets.QMessageBox, "question") as mq, \
         mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName") as mf:
        win.toggle()
        mq.assert_not_called(); mf.assert_not_called()
    src = win.source
    assert src is not None and src.paused and win.start_btn.text() == "NEXT SCAN" and not win.stop_btn.isHidden()
    assert "trigger" in win.agent.text()
    assert src.recording is not None and os.path.dirname(src.recording.name) == win.record_dir
    assert src.record_paused is False                   # the wait for the trigger is not recorded
    src.recording.close(); src.recording = None


def test_each_scan_is_a_new_scan(win):
    win.toggle()
    first = win.session
    win.source.recording.close(); win.source.recording = None
    win.source = None
    win.toggle()
    assert win.session is not first
    win.source.recording.close(); win.source.recording = None


def test_stopping_a_scan_cleans_meshes_and_saves_without_a_dialog(win, hxmod):
    win.toggle()
    win.session.chunks.append(np.zeros((5000, 3), np.float32))
    win.source.recording.close(); win.source.recording = None
    started = []
    with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName") as dlg, \
         mock.patch("app.window.cloud.MeshWorker") as MW:
        MW.return_value.isRunning.return_value = False
        MW.return_value.start.side_effect = lambda: started.append(MW.call_args[0])
        win.on_finished()
        dlg.assert_not_called()
    assert win.start_btn.text() == "SCAN" and len(started) == 1
    session, path, resolution = started[0]
    assert session is win.session and resolution is None            # resolution comes from the object's size
    assert os.path.dirname(path) == win.scan_dir and path.endswith(".stl") and os.path.isdir(win.scan_dir)
    assert not win.start_btn.isEnabled()                            # until the mesh is done
    win.on_mesh(None, None, None, "Meshing failed: test")
    assert win.start_btn.isEnabled() and "Meshing failed" in win.agent.text()
    win.mesher = None


def test_stopping_with_nothing_scanned_says_so(win):
    win.toggle()
    win.source.recording.close(); win.source.recording = None
    with mock.patch.object(win, "make_mesh") as mm:
        win.on_finished()
        mm.assert_not_called()
    assert "Nothing was scanned" in win.agent.text()


def test_a_long_trigger_press_stops_the_scan(win):
    win.toggle()
    win.source.recording.close(); win.source.recording = None
    with mock.patch.object(win, "stop_scan") as stop:
        win.on_button("func_long")
        stop.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: RESET, left of SCAN: back to the beginning, after a warning
# ---------------------------------------------------------------------------

def test_reset_sits_left_of_scan_and_is_disabled_when_there_is_nothing_to_reset(win):
    win.show(); pump()
    assert win.reset_btn.text() == "RESET" and win.reset_btn.isVisible()
    assert not win.reset_btn.isEnabled()                       # a fresh app has nothing to lose
    assert win.bar.layout().indexOf(win.reset_btn) < win.bar.layout().indexOf(win.start_btn)
    # a scan on show: there is something to lose
    from scandalous import pipeline as PL
    win.session = PL.session()
    win.session.chunks.append(np.zeros((5000, 3), np.float32))
    win.update_reset()
    assert win.reset_btn.isEnabled()
    win.session = None
    win.update_reset()
    assert not win.reset_btn.isEnabled()


def test_reset_asks_first_and_no_changes_nothing(win):
    win.toggle()
    src = win.source
    src.recording.close(); src.recording = None
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No) as ask:
        win.reset()
        ask.assert_called_once()
        assert "This clears the scan on show" in ask.call_args[0][2]
    assert win.source is src and win.session is not None       # nothing changed
    assert win.reset_btn.isEnabled()


def test_reset_while_scanning_stops_the_source_and_saves_nothing(win, hxmod):
    win.toggle()
    src = win.source
    src.recording.close(); src.recording = None
    win.session.chunks.append(np.zeros((5000, 3), np.float32))
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes), \
         mock.patch("app.window.cloud.MeshWorker") as MW, \
         mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName") as dlg:
        win.reset()
    assert src.running is False                                 # the normal stop path: the source ends in safe idle
    win.on_finished()                                           # the finished-scan handler finds nothing to mesh or save
    MW.assert_not_called(); dlg.assert_not_called()
    assert win.source is None and win.session is None and win._shown is None
    assert win.start_btn.text() == "SCAN" and not win.reset_btn.isEnabled()


def test_reset_clears_kept_scans_cloud_model_notes_and_file_card(win):
    win.toggle()
    src = win.source
    src.recording.close(); src.recording = None
    win.session.chunks.append(np.zeros((5000, 3), np.float32))
    win.series.append({"points": np.zeros((5000, 3), np.float32)})
    win.update_series()
    win._shown = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]]))
    from scandalous.files import notes as N
    win.notes = [N.Note(1, "a note")]
    win.file_path = os.path.join(win.scan_dir, "gone.scandalous")
    win.show_file()
    win.update_reset()
    assert win.reset_btn.isEnabled()
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
        win.reset()
    win.on_finished()                                           # the finished-scan handler clears the stopped source
    # as at start: no session, no kept scans, no cloud, no model, SCAN shown
    assert win.source is None and win.session is None and win.board_xf is None
    assert win.series == [] and win.series_dir is None and win.series_path is None
    assert win.cloud_chunks == [] and win.cloud_n == 0 and win._shown is None
    assert win.lap_views == [] and win.results == {}
    assert win.notes == [] and win.file_path is None and win._file_doc is None
    assert win._cad_scan is None and win._cad_base is None and win._cad_result is None
    assert win.start_btn.text() == "SCAN" and win.start_btn.isEnabled()
    assert win.agent.text() == win.READY
    assert not win.reset_btn.isEnabled()
    assert not win.file_card.isHidden() and win.file_card.head.toolTip() == "THE NEXT SCAN IS SAVED AS"


def test_reset_with_nothing_to_reset_does_nothing(win):
    with mock.patch.object(QtWidgets.QMessageBox, "question") as ask:
        win.reset()
        ask.assert_not_called()
    assert win.session is None and win.series == [] and win._shown is None


def test_an_automatic_recording_leaves_out_the_paused_frames(qapp, tmp_path):
    from scandalous.scanning.frames import FRAME_BYTES
    mod = _real_source_class()
    src = _source(mod)
    src.recording = open(tmp_path / "r.raw", "wb")
    buf = bytes(FRAME_BYTES)
    src.record_paused, src.paused = False, True
    src._emit(buf)
    assert src.recording.tell() == 0
    src.paused = False
    src._emit(buf)
    assert src.recording.tell() == FRAME_BYTES
    src.record_paused, src.paused = True, True          # "Keep the raw recording": everything, as before
    src._emit(buf)
    assert src.recording.tell() == 2 * FRAME_BYTES
    src.recording.close()


def test_memory_cap_is_on_data_not_address_space(hxmod):
    # 2026-11-28: the GPU's libraries reserve some 19 GB of addresses they never fill. Under the old address-space cap
    # that left the mesher too little room and meshing failed; a cap on data counts only what is really held.
    import resource
    with mock.patch.object(resource, "setrlimit") as cap:
        hxmod.limit_memory()
    (which, (soft, _)), = [c.args for c in cap.call_args_list]
    assert which == resource.RLIMIT_DATA
    assert soft == int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") * 0.25)


# ---------------------------------------------------------------------------
# Tests: NEXT SCAN, the lap button
# ---------------------------------------------------------------------------

def _lap_scan(win):
    win.toggle()
    win.source.recording.close(); win.source.recording = None
    win.source.auto_recording = False
    return win.source


def test_next_scan_keeps_this_scan_and_starts_another(win):
    src = _lap_scan(win)
    first = win.session
    win.toggle()                                        # nothing scanned yet: there is no lap to take
    assert win.session is first and win.laps == [] and "nothing in it yet" in win.agent.text()
    first.chunks.append(np.zeros((5000, 3), np.float32))
    win.on_points(np.zeros((50, 3), np.float32), {"fan": 0, "segments": 1})
    src.paused = False
    win.toggle()
    assert win.laps == [first] and win.session is not first and src.session is win.session
    assert src.paused is True                           # the laser is off while the object is turned over
    assert win.source is src and win.start_btn.text() == "NEXT SCAN"        # still scanning: as often as wanted
    assert win.cloud_n == 0 and "Scan 2" in win.dist.text()
    second = win.session
    second.chunks.append(np.zeros((5000, 3), np.float32))
    win.toggle()
    assert win.laps == [first, second] and "Scan 3" in win.dist.text()
    win.laps = []


def test_each_finished_scan_gets_a_thumbnail_and_a_click_after_stop_shows_that_scan(win, hxmod):
    _lap_scan(win)
    assert win.lap_views == [] and win.lap_pips.isHidden()
    rng = np.random.default_rng(0)
    clouds = [rng.uniform(0, 30, (400, 3)).astype(np.float32) + 100 * k for k in range(2)]
    for k, C in enumerate(clouds):
        win.session.chunks.append(np.zeros((5000, 3), np.float32))
        win.on_points(C, {"fan": 0, "segments": 1})
        if k == 0:
            win.toggle()                                # NEXT SCAN: scan 1 is done, its thumbnail appears on the left
            assert len(win.lap_views) == 1 and not win.lap_pips.isHidden() and win.cloud_n == 0
            assert win.lap_pips.x() < 60 and len(win.lap_views[0]["G"]) == 400
            win.session.chunks.append(np.zeros((5000, 3), np.float32))
            win.on_points(C + 50, {"fan": 0, "segments": 1})
            win.toggle()                                # a second one, still scanning: below the first, not on top of it
            a, b = (v["btn"].geometry() for v in win.lap_views)
            assert b.top() >= a.bottom() and win.lap_pips.height() >= a.height() + b.height()
            win.lap_views[0]["btn"].click()             # while scanning the view stays on the scan under way
            assert win._lap_shown is None and "after STOP" in win.agent.text()
    with mock.patch.object(win, "merge_laps"):
        win.on_finished()                               # STOP: the last scan gets its thumbnail too
    assert len(win.lap_views) == 3 and win.source is None
    shown = []
    with mock.patch.object(win.cloud, "setData", side_effect=lambda **k: shown.append(k)):
        win.lap_views[1]["btn"].click()
        assert win._lap_shown == 1 and win.lap_views[1]["btn"].isChecked() and not win.lap_views[0]["btn"].isChecked()
        assert shown[-1]["pos"] is win.lap_views[1]["G"]                        # that scan's cloud is what is drawn
        win.draw_cloud()
        assert shown[-1]["pos"] is win.lap_views[1]["G"]                        # and the live cloud does not replace it
        win.lap_views[0]["btn"].click()
        assert win._lap_shown == 0 and shown[-1]["pos"] is win.lap_views[0]["G"]
        win.lap_views[0]["btn"].click()                 # the one on show again: back to the result
        assert win._lap_shown is None and not win.lap_views[0]["btn"].isChecked()
    win.show_mesh(np.zeros((3, 3)), np.array([[0, 1, 2]]))                      # a result arriving takes the view back
    assert win._lap_shown is None
    _lap_scan(win)                                      # the next press of SCAN starts with no thumbnails
    assert win.lap_views == [] and win.lap_pips.isHidden()
    win.stop()


def test_a_thumbnail_shows_the_cloud_in_its_colours(hxmod, qapp):
    G = np.c_[np.random.default_rng(0).uniform(-20, 20, (3000, 2)), np.zeros(3000)]
    col = np.tile(np.array([1.0, 0.0, 0.0, 1.0], np.float32), (len(G), 1))
    img = hxmod.lap_thumb(G, col)
    assert (img.width(), img.height()) == (112, 84)
    mid = img.pixelColor(56, 42)
    assert mid.red() > 200 and mid.green() < 60                                 # the cloud, in its own colour
    assert img.pixelColor(1, 1).red() < 60                                      # and the dark ground beside it
    assert hxmod.lap_thumb(np.zeros((0, 3)), np.zeros((0, 4))).width() == 112   # an empty scan still has a picture


def test_each_scan_of_a_series_can_have_its_own_colour_sweep(win):
    src = _lap_scan(win)
    calls = []
    src.set_color_pass = lambda on: (calls.append(on), setattr(src, "color_pass", bool(on)))
    assert not win.lap_colour_btn.isHidden() and not win.lap_colour_btn.isChecked()
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes) as ask:
        win.lap_colour_btn.click()                      # lasers off, LEDs on: asked first
        assert calls == [True] and ask.call_count == 1 and win.lap_colour_btn.isChecked()
        assert win.lapping() and win.start_btn.text() == "NEXT SCAN" and "Colour" in win.dist.text()
        first = win.session
        first.chunks.append(np.zeros((5000, 3), np.float32))
        win.toggle()                                    # NEXT SCAN ends this scan's colour sweep with it
        assert calls == [True, False] and not win.lap_colour_btn.isChecked() and win.laps == [first]
        assert win.session is not first
        win.lap_colour_btn.click()                      # the next scan's own sweep: asked once for each press of SCAN
        assert calls == [True, False, True] and ask.call_count == 1
        win.lap_colour_btn.click()
        assert calls[-1] is False and "Colour kept for this scan" in win.agent.text()
    with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
        win._colour_ok = False
        win.lap_colour_btn.click()                      # refused: nothing turns on
        assert calls[-1] is False and not win.lap_colour_btn.isChecked() and not win.color_btn.isChecked()
    win.laps = []


def test_the_merge_job_colours_each_scan_from_its_own_colour_pass(hxmod, tmp_path, monkeypatch):
    import scandalous.geometry.merge
    import scandalous.scanning.scan

    class Lap:
        n_points = 5000

        def __init__(self, colour):
            self.color_frames, self.poses = ([(0, None)] if colour else []), {}

        def cleaned(self, log=print):
            return {"points": np.zeros((5000, 3), np.float32), "origins": np.zeros((5000, 3), np.float32),
                    "frames": np.zeros(5000, np.int32), "board": np.zeros(0), "markers": np.zeros((0, 3), np.float32)}

    def colour(scan, session, log=None):
        if session.color_frames:
            scan["colors"], scan["colored"] = np.full((5000, 3), 200, np.uint8), np.ones(5000, bool)
        return bool(session.color_frames)
    swap(monkeypatch, "colour_scan", colour)
    seen = {}

    def merge(parts, **kw):
        seen["coloured"] = ["colors" in p for p in parts]
        return {"scan": dict(parts[0], level=np.zeros(0)), "fits": [], "picks": []}
    monkeypatch.setattr(scandalous.geometry.merge, "merge_scans", merge)
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    monkeypatch.setattr(scandalous.scanning.scan, "mesh_scan", lambda scan, **kw: (V, np.array([[0, 1, 2]])))
    monkeypatch.setattr(scandalous.scanning.scan, "level_on_board", lambda V, board: V)
    swap(monkeypatch, "gpu_for_job", lambda: "the CPU")
    # the app asks the driver for the merged mesh's vertex colors; the fake driver returns None, so stand in the
    # HX's own vertex_colors (the colours are already on the scan, so this is what the real driver would return)
    from scandalous_plugins.drivers.einscan_hx.color import vertex_colors
    class _ColDriver:
        def vertex_colors(self, V, P, rgb, seen):
            return vertex_colors(V, P, rgb, seen)
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: _ColDriver())
    w = hxmod.SeriesMergeWorker([], str(tmp_path / "m.stl"), (0.5, 2.0), [], {}, sessions=[Lap(True), Lap(False)])
    got = []
    w.done.connect(lambda *a: got.append(a))
    w.run()
    assert seen["coloured"] == [True, False] and got[0][0] is not None, got[0][3]
    assert w.vertex_colors is not None and (w.vertex_colors == 200).all()      # the merged mesh is coloured
    assert b"property uchar red" in open(str(tmp_path / "m_mesh.ply"), "rb").read(400)


def test_a_series_gets_the_clean_up_and_can_be_noted_on_and_modelled(win, hxmod, tmp_path, monkeypatch):
    """2026-11-28: the result of a series had no stray clean-up and no way to a CAD model."""
    import scandalous.geometry.auto_clean
    import scandalous.geometry.merge
    import scandalous.scanning.scan

    class Lap:
        n_points, color_frames, poses = 5000, [], {}

        def cleaned(self, log=print):
            return {"points": np.zeros((5000, 3), np.float32), "origins": np.zeros((5000, 3), np.float32),
                    "frames": np.zeros(5000, np.int32), "board": np.array([0, 0, 0, 0, 0, 1.0]),
                    "markers": np.zeros((0, 3), np.float32)}
    cleaned = []
    monkeypatch.setattr(scandalous.geometry.auto_clean, "auto_clean",
                        lambda scan, log=print: (cleaned.append(1), (scan, {"summary": "removed 2 stray group(s)"}))[1])
    rng = np.random.default_rng(0)
    cloud = np.c_[rng.uniform(0, 40, (5000, 2)), rng.uniform(100, 108, 5000)].astype(np.float32)   # in the first scan's frame
    plane = np.array([0, 0, 100.0, 0, 0, 1.0])
    monkeypatch.setattr(scandalous.geometry.merge, "merge_scans", lambda parts, **kw: {
        "scan": {"points": cloud, "origins": cloud, "frames": np.zeros(5000, np.int32), "board": np.zeros(0),
                 "level": plane}, "fits": [[scandalous.geometry.merge.Alignment(np.eye(3), np.zeros(3), 0.2, 0.2, 0.0, 0.5, turned=0.9)]],
        "picks": [0]})
    V = np.array([[0, 0, 100.0], [40, 0, 100], [0, 40, 100], [40, 40, 108]])
    monkeypatch.setattr(scandalous.scanning.scan, "mesh_scan", lambda scan, **kw: (V, np.array([[0, 1, 2], [1, 3, 2]])))
    swap(monkeypatch, "gpu_for_job", lambda: "the CPU")
    w = hxmod.SeriesMergeWorker([], str(tmp_path / "m.stl"), (0.5, 2.0), [], {}, sessions=[Lap(), Lap()])
    got = []
    w.done.connect(lambda *a: got.append(a))
    w.run()
    L, F, result, msg = got[0]
    assert len(cleaned) == 2 and "Cleanup, scan 1: removed 2 stray group(s)" in msg, msg
    cad = w.cad_scan                                                            # the result lying on its board, as saved
    assert abs(cad["board"][2]) < 1e-6 and np.allclose(np.abs(cad["board"][3:]), [0, 0, 1], atol=1e-6)
    assert cad["points"][:, 2].min() > -0.01 and cad["points"][:, 2].max() < 8.01 and len(cad["points"]) == 5000
    assert np.allclose(np.ptp(L, 0), [40, 40, 8], atol=1e-6)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    win.series_worker = w
    win.on_series_merged(L, F, result, msg)
    assert win._cad_scan is cad and not win.cad_model_btn.isHidden() and win.cad_model_btn.isEnabled()
    assert win._shown is not None and np.allclose(win._to_gl(win._shown[0]), L)   # drawn, noted on and modelled in one frame
    assert win.PIN_HINT in win.agent.text() and "turned over" in win.agent.text()
    win.series_worker = None
    win.clear_cloud()
    assert not win._level_view


def test_stop_after_several_scans_puts_them_together_without_a_dialog(win, hxmod):
    _lap_scan(win)
    first = win.session
    first.chunks.append(np.zeros((5000, 3), np.float32))
    win.toggle()
    second = win.session
    second.chunks.append(np.zeros((5000, 3), np.float32))
    win.toggle()                                        # a third scan, left empty: it is not part of the result
    with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName") as dlg, \
         mock.patch("app.window.series.SeriesMergeWorker") as SW, mock.patch.object(win, "make_mesh") as mm:
        SW.return_value.isRunning.return_value = True
        win.on_finished()
        dlg.assert_not_called(); mm.assert_not_called()
        assert SW.call_args.kwargs["sessions"] == [first, second]
        assert os.path.dirname(SW.call_args.args[1]) == win.scan_dir and SW.call_args.args[1].endswith(".stl")
        SW.return_value.start.assert_called_once()
        assert win.laps == [] and win.start_btn.text() == "SCAN" and win.stop_btn.isHidden()
        assert not win.start_btn.isEnabled() and "2 scans" in win.agent.text()
    win.series_worker = None; win.update_series()


def test_stop_after_one_scan_meshes_it_as_before(win):
    _lap_scan(win)
    win.session.chunks.append(np.zeros((5000, 3), np.float32))
    only = win.session
    win.toggle()                                        # NEXT SCAN, then nothing more is scanned
    with mock.patch.object(win, "make_mesh") as mm, mock.patch.object(win, "merge_laps") as ml:
        win.on_finished()
        mm.assert_called_once_with(auto=True); ml.assert_not_called()
    assert win.session is only


def test_the_merge_job_cleans_the_scans_and_meshes_one_alone(hxmod, tmp_path, monkeypatch):
    # a lap with too little in it is left out; when one scan is left it is meshed as it stands, with no alignment
    import scandalous.geometry.merge
    import scandalous.scanning.scan

    class Lap:
        def __init__(self, n):
            self.n_points = n

        def cleaned(self, log=None):
            return {"points": np.zeros((self.n_points, 3), np.float32), "board": np.r_[0, 0, 0, 0, 0, 1.0]}

    tri = (np.eye(3), np.array([[0, 1, 2]]))
    monkeypatch.setattr(scandalous.scanning.scan, "mesh_scan", lambda scan, **k: tri)
    monkeypatch.setattr(scandalous.scanning.scan, "level_on_board", lambda V, b: V)
    monkeypatch.setattr(scandalous.scanning.scan, "auto_resolution", lambda scan: ("x", (0.3, 1.0)))
    merged = []
    monkeypatch.setattr(scandalous.geometry.merge, "merge_scans", lambda parts, **k: merged.append(len(parts)) or
                        {"scan": dict(parts[0], level=parts[0]["board"]), "fits": [], "picks": []})
    out = []
    job = hxmod.SeriesMergeWorker([], str(tmp_path / "a.stl"), None, [], {}, sessions=[Lap(5000), Lap(10)])
    job.done.connect(lambda *a: out.append(a), QtCore.Qt.DirectConnection)
    job.run()
    assert merged == [] and out[0][2] is None and "1 scan(s)" in out[0][3] and len(job.parts) == 1
    assert (tmp_path / "a.stl").exists() and (tmp_path / "a_part01_scan.npz").exists()
    out.clear()
    job = hxmod.SeriesMergeWorker([], str(tmp_path / "b.stl"), None, [], {}, sessions=[Lap(5000), Lap(4000)])
    job.done.connect(lambda *a: out.append(a), QtCore.Qt.DirectConnection)
    job.run()
    assert merged == [2] and out[0][2] is not None and "2 scan(s)" in out[0][3]
    from scandalous import gpu
    gpu.reset()


# ---------------------------------------------------------------------------
# Tests: LED structured-light scan (led_scan)
# ---------------------------------------------------------------------------

def _start_led_scan(win):
    """Start a live led_scan source, return it."""
    win.mode_box.setCurrentIndex(win.mode_box.findData("led_scan"))
    win.src_box.setCurrentIndex(0)
    with mock.patch.object(QtWidgets.QMessageBox, "question",
                           return_value=QtWidgets.QMessageBox.Yes):
        win.toggle()
    return win.source


def test_led_scan_out_of_range_names_the_projector_not_the_laser(win):
    src = _start_led_scan(win)
    src.paused = False
    win.on_points(np.zeros((0, 3), np.float32), _tracked(distance=700.0, range="too far"))
    assert win.dist.text() == "700 mm  too far: projector off"
    win.on_button("func")
    assert win.dist.text() == "Projector off: pull trigger to resume"


def test_laser_scan_out_of_range_still_names_the_laser(win):
    src = _start_handheld(win)
    src.paused = False
    win.on_points(np.zeros((0, 3), np.float32), _tracked(distance=700.0, range="too far"))
    assert win.dist.text() == "700 mm  too far: laser off"


def test_led_scan_mode_is_enabled_in_the_selector(win):
    """led_scan is ready: it appears in the mode selector without the '(not built yet)' suffix."""
    idx = win.mode_box.findData("led_scan")
    assert idx >= 0
    assert "not built yet" not in win.mode_box.itemText(idx)
    assert win.mode_box.model().item(idx).isEnabled()


def test_led_scan_creates_a_session_with_the_speckle_reconstructor(win, monkeypatch):
    """The app asks the driver for the speckle reconstructor: with the HX driver selected it is a SpeckleReconstructor."""
    from scandalous_plugins.drivers.einscan_hx.structured import SpeckleReconstructor
    from scandalous_plugins.drivers.einscan_hx.modes import PRESETS

    class Driver:
        def modes(self):
            return PRESETS

        def speckle_reconstructor(self, **kw):
            return SpeckleReconstructor(**kw)

        def reconstructor(self, **kw):
            return SpeckleReconstructor(**kw)

    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: Driver())
    src = _start_led_scan(win)
    assert src.session is not None
    assert isinstance(src.session.recon, SpeckleReconstructor)
    assert src.paused is True


def test_led_scan_live_start_begins_paused_with_banner(win):
    src = _start_led_scan(win)
    assert src.paused is True
    assert "Pull trigger to start" in win.dist.text()


def _led_source(mod):
    """A real Source for the LED scan, with a recording ctl and the scanner open."""
    from scandalous.interfaces import mode as MODES
    src = mod.Source(MODES.get_mode("led_scan"), session=_Session())
    src.sc = _Sc()
    src.projector_on = True
    return src


def test_led_scan_pause_resume_toggles_the_projector(qapp):
    """Pausing switches ProjectorControl off (1) and resuming restores the preset's mode (3)."""
    src = _led_source(_real_source_class())
    src.set_paused(True)
    assert ("projector_control", (1,)) in src.sc.ctl.calls
    src.set_paused(False)
    assert ("projector_control", (3,)) in src.sc.ctl.calls


def test_led_scan_projector_follows_the_range_gate(qapp):
    """Out of range the projector goes off; back in range it comes on again."""
    src = _led_source(_real_source_class())
    src._ranged({"range": "too far"})
    assert ("projector_control", (1,)) in src.sc.ctl.calls
    src.sc.ctl.calls.clear()
    src._ranged({"range": "ok"})
    assert ("projector_control", (3,)) in src.sc.ctl.calls


def test_pausing_turns_the_units_status_light_off_and_a_late_frame_leaves_it_off():
    # The light on the unit follows the scan: green while it runs in range, off once the trigger pauses it. A frame
    # that was being worked on when the trigger was pulled must not turn it green again.
    src = _led_source(_real_source_class())
    lights = lambda: [a for n, a in src.sc.ctl.calls if n == "indication"]
    src._ranged(_tracked())
    assert lights()[-1] == (src.LIGHT_GREEN,)
    src.set_paused(True)
    assert lights()[-1] == (src.LIGHT_OFF,) and ("projector_control", (1,)) in src.sc.ctl.calls
    src._ranged(_tracked())
    assert lights()[-1] == (src.LIGHT_OFF,)
    src.set_paused(False)
    src._ranged(_tracked())
    assert lights()[-1] == (src.LIGHT_GREEN,)


def test_pausing_turns_the_white_leds_off_and_out_of_range_leaves_them_on():
    # Owner, on the scanner (2026-12-05): the trigger paused the scan but the lights kept flashing. A paused scanner
    # is dark: the projector (or laser) and the white LEDs. Out of range only the projector goes off: the LEDs light
    # the markers the distance is found by.
    src = _led_source(_real_source_class())
    src.leds_on = True
    leds = lambda: [a for n, a in src.sc.ctl.calls if n == "leds"]
    src._ranged(_tracked(distance=700.0, range="too far"))
    assert ("projector_control", (1,)) in src.sc.ctl.calls and leds() == []
    src._ranged(_tracked())
    src.set_paused(True)
    assert leds() == [(False,)] and src.sc.ctl.calls[-2][0] == "leds"       # then the unit's status light
    src.sc.ctl.calls.clear()
    src.set_paused(False)
    names = [n for n, _ in src.sc.ctl.calls]
    assert leds() == [(True,)] and names.index("leds") < names.index("projector_control")   # markers lit first


def test_led_scan_pause_banner_says_projector_off(win):
    src = _start_led_scan(win)
    src.paused = False
    win.on_button("func")
    assert "Projector off" in win.dist.text()


def test_led_scan_color_pass_button_stays_disabled(win):
    _start_led_scan(win)
    assert not win.color_btn.isEnabled()


def test_led_scan_living_path_ends_in_safe_idle(qapp, monkeypatch):
    """The scanner thread of an LED scan: emitters are unlocked, safe_idle runs before the preset's projector is
    switched on, and the exit path ends in safe_idle again."""
    from scandalous.interfaces import mode as MODES
    mod = _real_source_class()
    calls = []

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
            preset = PRESETS[mode.id]
            for method, args in preset.steps:
                getattr(self.ctl, method)(*args)

        def frame_source(self):
            return Cap()

        def button_poller(self, ctl, on_press):
            return None

        def stop(self):
            calls.append(("stop", ()))

        def close(self):
            calls.append(("close", ()))

    from scandalous_plugins.drivers.einscan_hx.modes import PRESETS
    swap(monkeypatch, "get_driver", lambda settings=None: Driver())
    src = mod.Source(MODES.get_mode("led_scan"), session=_Session())
    src.running = False                                            # the loop ends at once
    src._live()
    names = [c[0] for c in calls]
    assert "unlock_emitters" in names
    assert names.index("safe_idle") < names.index("projector_control")   # idle first, then the preset's projector
    assert ("projector_control", (3,)) in calls
    assert names.index("stop") > names.index("projector_control")        # the capture is stopped on the way out
    assert names[-1] == "close"                                           # the device is closed last


def test_led_scan_next_scan_keeps_the_speckle_reconstructor(win):
    """NEXT SCAN starts a new session for the turned-over object: it must match speckle too, not look for laser
    lines in projector frames."""
    from scandalous_plugins.drivers.einscan_hx.structured import SpeckleReconstructor
    src = _start_led_scan(win)
    win.session.chunks.append(np.zeros((5, 3), np.float32))        # this scan has something in it
    win.session.origins.append(np.zeros(3, np.float32)); win.session.frame_ids.append(0)
    first = win.session
    win.next_scan()
    assert win.session is not first and src.session is win.session
    assert isinstance(win.session.recon, SpeckleReconstructor)


def test_swapping_the_stages_swaps_the_workers(hxmod, tmp_path, monkeypatch):
    """A stage is an extension point: set a toy mesher and a toy fusion in scandalous.pipeline and the app's workers run
    them, with only the documented data between the stages."""
    from scandalous import pipeline as PL
    calls = []

    def toy_fuse_scan(scan, **kw):
        calls.append(("fuse_scan", scan["points"].shape, kw))
        P = scan["points"][::5]
        return {"points": P, "normals": np.zeros_like(P), "counts": np.ones(len(P), np.int64),
                "cell": np.arange(len(scan["points"]), dtype=np.int32) // 5}

    def toy_backed_scan(scan, cloud):
        calls.append(("backed_scan", len(cloud["cell"])))
        keep = cloud["cell"] >= 0
        return {**scan, "points": scan["points"][keep]}

    def toy_write_cloud(path, cloud, board=None):
        calls.append(("write_cloud", path))
        with open(path, "wb") as f:
            f.write(b"toy")

    def toy_mesh_scan(scan, **kw):
        calls.append(("mesh_scan", len(scan["points"]), kw))
        V = scan["points"].copy()
        F = np.arange(99).reshape(33, 3).astype(np.int32)
        return V, F

    monkeypatch.setattr(PL, "_stages", {
        "fusion": {"fuse_scan": toy_fuse_scan, "backed_scan": toy_backed_scan, "write_cloud": toy_write_cloud,
                   "fuse": PL.get_stage("fusion", "fuse")},
        "mesh": {"mesh_scan": toy_mesh_scan,
                 "level_on_board": PL.get_stage("mesh", "level_on_board"),
                 "auto_resolution": PL.get_stage("mesh", "auto_resolution"),
                 "write_stl": PL.get_stage("mesh", "write_stl"),
                 "write_ply_mesh": PL.get_stage("mesh", "write_ply_mesh")},
    })
    try:
        path = str(tmp_path / "toy.stl")
        results = []
        worker = hxmod.MeshWorker(FakeSession(n_points=5000), path)
        worker.done.connect(lambda V, F, scan, msg: results.append((V, F, msg)))
        worker.run()
    finally:
        PL.reset_stages()

    assert len(results) == 1
    V, F, msg = results[0]
    assert V is not None, f"Expected the toy mesh, got: {msg}"
    assert F.shape == (33, 3)
    assert (tmp_path / "toy.stl").exists()
    assert (tmp_path / "toy_cloud.ply").read_bytes() == b"toy"   # the toy fusion wrote the cloud file
    names = [c[0] for c in calls]
    assert names.count("fuse_scan") == 1 and names.count("backed_scan") == 1
    mesh_calls = [c for c in calls if c[0] == "mesh_scan"]
    assert len(mesh_calls) == 1
    _, n, kw = mesh_calls[0]
    assert kw["voxel"] == 0.2 and kw["normal_radius"] == 1.0    # the backed scan reached the toy mesher at High


def test_led_scan_brightness_sends_no_laser_power(qapp):
    """The brightness steps are laser power; an LED scan keeps the level and sends nothing."""
    src = _led_source(_real_source_class())
    assert src.set_brightness(3) == 3
    assert src.sc.ctl.calls == []
    laser = _source(_real_source_class())
    laser.sc = _Sc()
    laser.set_brightness(3)
    assert ("device_luminance", (1, 20)) in laser.sc.ctl.calls


def test_led_scan_works_on_the_newest_frame(qapp):
    """Speckle matching is slower than the cameras: the frames that came in meanwhile are skipped (and still
    recorded), so the scan follows the hand."""
    mod = _real_source_class()
    src = _led_source(mod)
    seen, written = [], []
    src._emit = lambda buf: (seen.append(buf), setattr(src, "running", False))
    src.recording = type("Rec", (), {"write": lambda self, b: written.append(b)})()
    queue = [(0, 0, b"a"), (0, 0, b"b"), (0, 0, b"c")]

    class Cap:
        def read(self, timeout):
            return queue.pop(0) if queue else None
    src._loop(Cap())
    assert seen == [b"c"] and written == [b"a", b"b"] and src.frame_id == 3


# ---------------------------------------------------------------------------
# Tests: the modes come from the registry, with no branch on a mode's name
# ---------------------------------------------------------------------------

def test_the_mode_box_lists_the_modes_the_driver_supports(hxmod, qapp, monkeypatch, tmp_path):
    """The mode box is filled from the scan_mode registry, filtered by what the connected driver supports, in the
    registry's display order — a mode a plugin registers and the driver supports shows up with no edit to the app."""
    from scandalous.interfaces import mode as MODES
    from fake_driver import FakeDriver

    class MadeUp(MODES.ScanMode):
        id, name, version = "madeup", "Made-up mode", "0.1"
        emitter, handheld, brightness, skippable, keeps_reconstructor = "laser", True, False, False, False
        emitter_on, emitter_off = "On", "Off"
        trigger_mode = 1

        @property
        def reconstructor(self):
            from test_scan_mode import _MadeUpRecon
            return _MadeUpRecon()

        @property
        def note(self):
            return ""

    d = FakeDriver()
    swap(monkeypatch, "get_driver", lambda: d)
    MODES.register_mode(MadeUp())
    w = hxmod.Main()
    try:
        w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
        names = [w.mode_box.itemData(i) for i in range(w.mode_box.count())]
        assert "madeup" in names                                   # the plugin's mode is in the box
        assert names == [k for k in MODES.modes() if k in d.supported_modes()]   # the registry's display order
        assert w.mode_box.itemText(names.index("madeup")) == "Made-up mode"
    finally:
        MODES.ext._CODE["scan_mode"].pop("madeup", None)
        w._closing = True
        w.close()


def test_a_made_up_mode_registered_on_the_fake_driver_scans_with_the_emitter_left_off(
        hxmod, qapp, monkeypatch, tmp_path):
    """A mode from a plugin that the driver supports starts, yields points and stops, with no edit to the app:
    the emitters are never unlocked (a preview's light stays off) and the capture ends in safe idle."""
    import scandalous_plugins.drivers.einscan_hx.buttons as BT
    from scandalous.interfaces import mode as MODES
    from fake_driver import FakeDriver

    class MadeUp(MODES.ScanMode):
        id, name, version = "madeup", "Made-up mode", "0.1"
        emitter, handheld, brightness, skippable, keeps_reconstructor = "none", False, False, False, False
        emitter_on, emitter_off = "On", "Off"
        trigger_mode = 2

        @property
        def reconstructor(self):
            from test_scan_mode import _MadeUpRecon
            return _MadeUpRecon()

        @property
        def note(self):
            return ""

    d = FakeDriver(frames_per_capture=3)
    swap(monkeypatch, "get_driver", lambda: d)
    monkeypatch.setattr(BT, "ButtonPoller", mock.Mock())
    MODES.register_mode(MadeUp())
    w = hxmod.Main()
    try:
        w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
        w.mode_box.setCurrentIndex(w.mode_box.findData("madeup"))
        w.src_box.setCurrentIndex(0)
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            w.toggle()
        assert w.source is not None
        src = w.source
        src.wait(30000)
        for _ in range(100):                                                  # the points and finished signals are queued to the UI thread
            if w.source is None:
                break
            pump()
        assert src.recon is not None and w.cloud_n > 0                       # the mode's reconstructor made points
        w.stop()                                                              # the user presses STOP: the app stops the source
        for _ in range(100):                                                  # the finished signal is queued to the UI thread
            if w.source is None:
                break
            pump()
        assert w.source is None and w.start_btn.text() == "SCAN"             # and the app stopped it
        assert "unlock_emitters" not in [c[0] for c in d.ctl.calls]          # nothing was ever turned on
        assert d.ctl.calls[-1] == ("safe_idle", ())                          # and the device went dark on the way out
    finally:
        MODES.ext._CODE["scan_mode"].pop("madeup", None)
        w._closing = True
        w.close()


def test_the_button_words_and_controls_for_each_builtin_mode(win):
    """The pause/resume words and the controls shown for each built-in mode come from the mode object: the laser
    modes say 'Laser off', the LED scan says 'Projector off'; the colour pass is offered only for a handheld laser
    scan, and the brightness steps are laser power (the LED scan keeps the level but sends nothing)."""
    from scandalous.interfaces import mode as MODES
    words = {"preview": "Off", "preview_led": "Off", "laser": "Laser off",
             "handheld": "Laser off", "led_scan": "Projector off"}
    for key, m in MODES.modes().items():
        assert m.emitter_off == words[key]
    assert [m.emitter_on for m in MODES.modes().values()] == ["On", "On", "Laser on", "Laser on", "Projector on"]

    # the colour pass is the laser's: offered only for a handheld laser scan, off for every other mode
    for key in ("preview", "preview_led", "laser", "handheld", "led_scan"):
        win.mode_box.setCurrentIndex(win.mode_box.findData(key))
        win.src_box.setCurrentIndex(0)
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            win.toggle()
        assert win.color_btn.isEnabled() == (key == "handheld")
        win.source = None
        win.session = None


def test_the_worker_pool_is_chosen_by_what_the_reconstructor_says(qapp, monkeypatch):
    """The scanner thread puts the laser lines on worker processes only when the reconstructor says it can
    (`uses_worker_pool`): a reconstructor that cannot use the pool works frame by frame on the thread."""
    mod = _real_source_class()
    from scandalous.interfaces import mode as MODES
    from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor

    class NoPoolRecon(LaserReconstructor):
        uses_worker_pool = False

    with mock.patch("scandalous.scanning.pool.LaserPool") as pool:
        src = mod.Source(MODES.get_mode("handheld"), session=_Session())
        src.session.recon = NoPoolRecon()
        src._start_pool()
        assert src.pool is None and not pool.called            # it said no: no worker processes
        src2 = mod.Source(MODES.get_mode("handheld"), session=_Session())
        src2.session.recon = LaserReconstructor()
        src2._start_pool()
        assert src2.pool is not None and pool.called           # it said yes: the pool is running
        if src2.pool is not None:
            src2.pool.close()


# ---------------------------------------------------------------------------
# The colour pass: its preview is upright, and its banner has no laser in it
# ---------------------------------------------------------------------------

def test_the_colour_preview_is_upright_and_in_the_sensors_pattern(win):
    """The colour sensor is mounted upside down and its pattern is GB: the preview shows the frame as the colour
    pipeline does (plugins/drivers/einscan_hx/color.demosaic), so what is at the top of the scene is at the top."""
    from scandalous.scanning.frames import FrameKind
    from scandalous_plugins.drivers.einscan_hx.color import demosaic
    raw = np.zeros((1024, 1280), np.uint8)
    raw[:200] = 200                                         # bright rows at the top of the raw (upside-down) frame
    raw[::2, 1::2] //= 2                                    # and not grey, so a wrong pattern would show
    shown = []
    win.views[2].show_array = shown.append
    win.on_frame(FrameKind.COLOR, (raw,))
    assert win.bayer_btn.text() == "Colour pattern: GB"
    assert np.array_equal(shown[0], demosaic(raw)) and shown[0][-100:].mean() > shown[0][:100].mean() + 50


def test_out_of_range_in_a_colour_pass_does_not_speak_of_the_laser(win):
    src = _start_handheld(win)
    src.paused = False
    src.color_pass = True
    win.on_points(np.zeros((0, 3), np.float32), _tracked(distance=250.0, range="too close"))
    assert win.dist.text() == "250 mm  too close"
    win.source.color_pass = False
    win.on_points(np.zeros((0, 3), np.float32), _tracked(distance=250.0, range="too close"))
    assert win.dist.text() == "250 mm  too close: laser off"

# The window never waits for the scanner: commands and STOP run off its thread
# ---------------------------------------------------------------------------

def _bare_source(hxmod):
    from scandalous.interfaces import mode as MODES
    src = hxmod.Source(MODES.get_mode("handheld"))
    src.sc = None
    return src


def test_the_trigger_starts_and_pauses_the_scan_on_the_scanner_thread_and_tells_the_window(hxmod, qapp):
    """A pull of the trigger is acted on where it is read, not queued behind the window's work: the scan is paused or
    resumed on the calling thread, and the window gets `trigger` to change its words. Other buttons go to the window."""
    src = _bare_source(hxmod)
    src.paused = True
    told, buttons, paused = [], [], []
    src.trigger.connect(told.append, QtCore.Qt.DirectConnection)
    src.button.connect(buttons.append, QtCore.Qt.DirectConnection)
    src.set_paused = lambda p: (paused.append(p), setattr(src, "paused", p))
    src.pressed("func")
    assert told == [True] and paused == [False] and buttons == []
    src.pressed("func")
    assert told == [True, False] and paused == [False, True]
    src.pressed("left")
    assert buttons == ["left"] and len(told) == 2


def test_device_commands_asked_by_the_window_run_in_order_on_another_thread(hxmod, qapp, monkeypatch):
    import threading
    src = _bare_source(hxmod)
    ran = []
    src.post(lambda: ran.append(("idle", threading.current_thread().name)))      # no scanner thread: at once, here
    assert ran == [("idle", threading.current_thread().name)]
    monkeypatch.setattr(src, "isRunning", lambda: True)
    gate = threading.Event()
    src.post(lambda: (gate.wait(2), ran.append((1, threading.current_thread().name))))
    src.post(lambda n: ran.append((n, threading.current_thread().name)), 2)
    assert len(ran) == 1                                    # the caller did not wait for the first
    gate.set()
    src.post(lambda: 1 / 0)                                 # a failed command is a note, and the next still runs
    src.post(lambda: ran.append((3, "")))
    src._end_commands()
    assert [r[0] for r in ran[1:]] == [1, 2, 3] and ran[1][1] == ran[2][1] == "scanner-commands"


def test_stop_does_not_wait_for_the_scanner_and_scan_comes_back_when_it_has_stopped(win):
    win.toggle()
    src = win.source
    src.recording.close(); src.recording = None
    src.wait = mock.Mock(side_effect=AssertionError("the window waited for the scanner"))
    win.stop_scan()
    assert src.running is False and win.source is src
    assert not win.start_btn.isEnabled() and win.dist.text() == "Stopping…"
    src.wait = lambda *a: None
    with mock.patch.object(win, "make_mesh"):
        win.on_finished()
    assert win.source is None and win.start_btn.isEnabled() and win.stop_btn.isEnabled() and win.start_btn.text() == "SCAN"


def test_the_window_asks_for_device_commands_through_post(win):
    """NEXT SCAN, COLOUR and brightness go to the scanner through Source.post, so the window never does the
    exchanges with the scanner itself; nothing more is added to the scan from the moment NEXT SCAN is pressed."""
    win.toggle()
    src = win.source
    posted = []
    src.post = lambda fn, *a: posted.append((fn.__name__, a))
    src.set_paused(False)
    win.session = src.session = mock.Mock(n_points=10, recon=None)
    with mock.patch.object(win, "keep_lap"):
        win.next_scan()
    assert posted == [("set_paused", (True,))] and src.paused is True
    win.set_brightness(3)
    assert posted[-1] == ("set_brightness", (3,))


# ---------------------------------------------------------------------------
# NEXT SCAN: the next scan can find laser lines
# ---------------------------------------------------------------------------

def test_the_next_scan_has_a_reconstructor_so_its_first_frame_does_not_end_the_scan(win):
    """NEXT SCAN starts a new session for the next side of the object. It must have a reconstructor, as the first
    one has: without one the first frame after the trigger raised in the scanner thread, the thread ended, and a
    finished thread is a STOP, so the scans were put together instead of the next one being taken."""
    src = _start_handheld(win)
    first = win.session
    assert first.recon is not None
    first.chunks.append(np.zeros((5, 3), np.float32))
    with mock.patch.object(win, "keep_lap"):
        win.next_scan()
    assert win.session is not first and src.session is win.session and win.laps == [first]
    assert win.session.recon is not None and type(win.session.recon) is type(first.recon)
    imgs = (np.zeros((1024, 1280), np.uint8), np.zeros((1024, 1280), np.uint8))
    win.session.track(imgs, 0)                               # the first frame of the next scan: no error


def test_a_scanner_thread_that_fails_says_so_in_the_apps_line(win):
    src = _start_handheld(win)
    src.recording.close(); src.recording = None
    src.error.emit("AttributeError: 'NoneType' object has no attribute 'rig'")
    assert "The scanner stopped by itself" in win.agent.text() and "rig" in win.agent.text()
    win.on_finished()                                       # what follows a finished scan keeps the reason on show
    assert "The scanner stopped by itself" in win.agent.text() and "Nothing was scanned" in win.agent.text()
    win.say("ready")
    assert "stopped by itself" not in win.agent.text()


def test_a_frame_whose_lines_arrive_after_next_scan_goes_to_the_scan_it_was_tracked_in(hxmod, qapp):
    """Laser lines are found on worker processes and come back a few frames late. A frame tracked in one scan must
    not be added to the next: after NEXT SCAN the object has been turned, and its pose is of the scan before."""
    from concurrent.futures import Future
    from scandalous.interfaces import mode as MODES
    src = hxmod.Source(MODES.get_mode("handheld"))
    added = []
    def scan(name):
        return type("S", (), {"add": lambda self, lines, info, job: (added.append((name, lines)), (np.zeros((1, 3), np.float32), info))[1]})()
    first, second = scan("first"), scan("second")
    fut = Future(); fut.set_result(("lines of frame 7",))
    src.session = first
    src.pending.append(({}, {"known": None}, fut, 0.0, first))
    src.session = second                                    # NEXT SCAN
    src._drain(wait=True)
    assert added == [("first", "lines of frame 7")]


# A long scan: the redraw does not walk every frame
# ---------------------------------------------------------------------------

def _scan_frames(win, n, per=40, seed=0):
    """Feed n tracked frames of a handheld scan to the window, each lit to its final colours."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        P = (rng.random((per, 3)) * [80, 80, 10] + [k % 7, 0, 0]).astype(np.float32)
        win.on_points(P, dict(_tracked(), frame=k * 30, scanner=np.array([0.0, 0.0, 400.0 + k])))
    for C in win.cloud_chunks:                              # as after the last lighting pass
        v = win.cloud_shading[id(C)]
        v[0], v[1] = np.full((len(C), 4), 0.5, np.float32) + np.float32(len(C) % 5) / 10, 3


def test_frames_with_final_colours_join_one_block_and_the_picture_is_the_same(win):
    """After minutes of scanning there are thousands of frames, and a redraw went through each of them. The frames
    whose colours are final are joined into one block: what is drawn (points, colours, which are confirmed) is the
    same, and the number of chunks a redraw walks stays small."""
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6                 # no redraw while the frames are fed
    win.SETTLE_AFTER = 50
    _scan_frames(win, 120)
    n = len(win.cloud_chunks)
    assert n > 100
    P0, C0 = win.shown_points().copy(), win.cloud_colors().copy()
    at = {id(C): win.cloud_shading[id(C)][3] for C in win.cloud_chunks}
    first = win.cloud_chunks[0]
    win.settle_cloud()
    assert len(win.cloud_chunks) == 1 and len(win.cloud_rows) == 1 and len(win.cloud_shading) == 1
    assert np.array_equal(win.shown_points(), P0) and np.array_equal(win.cloud_colors(), C0)
    block = win.cloud_shading[id(win.cloud_chunks[0])]
    assert block[1] == 3 and block[3].shape == (len(win.cloud_chunks[0]), 3)       # the scanner's place, per point
    assert np.array_equal(block[3][0], at[id(first)])
    _scan_frames(win, 30, seed=1)                           # too few new frames: they wait
    win.cloud_shading[id(win.cloud_chunks[0])][1] = 3
    win.settle_cloud()
    assert len(win.cloud_chunks) > 1


def test_a_frame_still_to_be_lit_holds_back_the_frames_after_it_and_later_frames_make_a_block_of_their_own(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.SETTLE_AFTER = 20
    _scan_frames(win, 60)
    win.cloud_shading[id(win.cloud_chunks[30])][1] = 1       # this one is lit once more later
    win.settle_cloud()
    assert len(win.cloud_chunks) == 31                      # the first 30 joined; the order of the rest is kept
    first = win.cloud_chunks[0]
    win.cloud_shading[id(win.cloud_chunks[1])][1] = 3
    win.cloud_shading[id(first)][1] = 0                     # the board turned: the block is lit again, and is left alone
    win.settle_cloud()
    assert len(win.cloud_chunks) == 2 and win.cloud_chunks[0] is first
    assert [b["P"] is C for b, C in zip(win._old, win.cloud_chunks)] == [True, True]


def test_the_settled_block_is_lit_again_with_each_points_own_scanner_place(win):
    """When the board frame changes every chunk is lit again; the block gives the place the scanner stood for each
    of its points, so its normals still turn towards the scanner that saw them."""
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.SETTLE_AFTER = 10
    _scan_frames(win, 30)
    win.settle_cloud()
    block = win.cloud_chunks[0]
    win.cloud_shading[id(block)][1] = 0
    col = win.cloud_colors(wait=True)                       # lit here and now
    assert col.shape == (len(win.shown_points()), 4) and win.cloud_shading[id(block)][1] == 1
    assert len(win.cloud_shading[id(block)][0]) == len(block)


def test_thinning_the_drawn_cloud_keeps_the_settled_block_in_step(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.SETTLE_AFTER = 10
    _scan_frames(win, 30)
    win.settle_cloud()
    win.max_points = 100                                    # the next frame takes the cloud over the limit
    win.on_points(np.random.default_rng(5).random((40, 3)).astype(np.float32) * 80, dict(_tracked(), frame=5000, scanner=np.zeros(3)))
    block = win.cloud_chunks[0]
    v = win.cloud_shading[id(block)]
    assert block is win._old[0]["P"] and win._old[0]["dirty"] and len(v[0]) == len(block) == len(v[3]) == len(win.cloud_rows[0])


def _on_show(win):
    """Every point the view draws for the live cloud: the settled blocks' pictures and the recent frames'."""
    items = [b["item"] for b in win._old] + [win.cloud]
    pos = [np.asarray(i.pos) for i in items if np.asarray(i.color).ndim == 2]
    return np.vstack(pos) if pos else np.zeros((0, 3))


def test_a_redraw_draws_the_recent_frames_and_leaves_the_settled_blocks_pictures_alone(win):
    """The work of a redraw must not grow with the scan: the settled blocks have their own pictures in the view, and
    a redraw gives the view only the recent frames, and a block again when it changed or in its turn."""
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.SETTLE_AFTER, win.OLD_BUDGET = 20, 1
    _scan_frames(win, 60)
    win.draw_cloud()                                        # the 60 frames become a block
    _scan_frames(win, 20, seed=1); win.draw_cloud()
    _scan_frames(win, 20, seed=2); win.draw_cloud()
    assert len(win._old) == 3 and len(win.cloud_chunks) == 3
    for _ in range(3):
        win.draw_cloud()                                    # one block a redraw (OLD_BUDGET): now all are drawn
    assert not any(b["dirty"] for b in win._old)
    want = win._to_gl(win.shown_points())
    got = _on_show(win)
    assert len(got) == len(want) and np.allclose(np.sort(got, 0), np.sort(want, 0), atol=1e-4)
    calls = []
    for b in win._old:
        b["item"].setData = lambda *a, b=b, **k: calls.append(id(b))
    live = []
    win.cloud.setData = lambda *a, **k: live.append(len(k["pos"]))
    _scan_frames(win, 3, seed=3)
    win.cloud_shading[id(win.cloud_chunks[0])][1] = 3
    win.draw_cloud()
    assert len(calls) == 1                                  # one block in its turn, not all three
    assert live and live[-1] <= 3 * 40                      # and only the three new frames


def test_settled_blocks_are_joined_two_by_two_when_there_are_many_and_go_with_the_cloud(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.SETTLE_AFTER, win.OLD_BLOCKS = 10, 4
    for k in range(5):
        _scan_frames(win, 10, seed=k)
        for C in win.cloud_chunks:
            win.cloud_shading[id(C)][1] = 3
        win.draw_cloud()
    assert len(win._old) == 3                               # five became two pairs and the odd one
    assert all(b["P"] is C for b, C in zip(win._old, win.cloud_chunks))
    assert len(win.cloud_rows) == len(win.cloud_chunks) == 3
    shown = len(win.view3d.items)
    win.clear_cloud()
    assert win._old == [] and len(win.view3d.items) == shown - 3      # their pictures left the view


def test_the_cloud_is_lit_again_when_the_board_turns_not_when_it_moves_a_hair(win):
    """The board is fitted again every two seconds and moves a little each time. Lighting every point again for that
    took all cores for seconds on a large scan: only a turn that can be seen does it."""
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    win.last_board = time.time() + 1e6                      # the board stays as set here
    win.board_xf = (np.zeros(3), np.eye(3))
    _scan_frames(win, 5)
    win.light_due(wait=True)
    for C in win.cloud_chunks:
        win.cloud_shading[id(C)][1] = 3
    win.board_xf = (np.array([0.4, 0.0, 0.2]), np.eye(3) + 0.001)
    win.light_due()
    assert all(v[1] == 3 for v in win.cloud_shading.values())
    turn = np.array([[0.95, 0.31, 0.0], [-0.31, 0.95, 0.0], [0.0, 0.0, 1.0]])
    win.board_xf = (np.zeros(3), turn)
    with mock.patch.object(win._shade_pool, "submit") as submit:
        win.light_due()
    assert submit.called and all(v[1] == 0 for v in win.cloud_shading.values())


def test_one_lighting_job_takes_new_frames_first_and_no_more_than_its_budget(win):
    _start_handheld(win)
    win.last_cloud_draw = time.time() + 1e6
    _scan_frames(win, 6)
    for C in win.cloud_chunks:
        win.cloud_shading[id(C)][1] = 0                     # all to be lit again
    new = win.cloud_chunks[-1]
    win.cloud_shading[id(new)][0] = None                    # and one never lit
    win.LIGHT_BUDGET = 2 * 40
    with mock.patch.object(win._shade_pool, "submit") as submit:
        win.light_due()
    ids = submit.call_args[0][1][1]
    assert len(ids) == 2 and ids[0] == id(new)
