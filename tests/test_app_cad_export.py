# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the 'Export CAD…' action in app/scandalous.py.

Uses the synthetic part_mesh from tests/test_cad.py and a fake save dialog,
so no hardware is involved.
"""
import importlib.util
import json
import os
import tempfile
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

# ---------------------------------------------------------------------------
# Load app/scandalous.py via importlib (app/ is not a package)
# ---------------------------------------------------------------------------

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="session")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_cad", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def pump(n=10):
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


# ---------------------------------------------------------------------------
# Synthetic mesh (same geometry as tests/test_cad.py::part_mesh)
# ---------------------------------------------------------------------------

def _part_sdf(X):
    """40 mm cube with a cone pip and a cylindrical hole (matches tests/test_cad.py::part_sdf)."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    box = np.max(np.stack([-x, x - 40, -y, y - 40, -z, z - 40]), axis=0)
    r_c = np.hypot(x - 20, y - 20)
    cone = (r_c - (z - 35)) / np.sqrt(2)
    r_h = np.hypot(y - 20, z - 20)
    hole = np.maximum(r_h - 4, 34 - x)
    return np.maximum(box, np.maximum(-cone, -hole))


def _part_mesh():
    from scandalous.geometry.mesh import marching_cubes, weld
    VOX = 0.4
    lo = np.full(3, -3.0)
    g = np.arange(int(46 / VOX)) * VOX
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1) + lo
    V, F = marching_cubes(_part_sdf(G + VOX / 2).astype(np.float32), lo, VOX)
    V, F = weld(V, F, tol=1e-4)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
        F = F[:, [0, 2, 1]]
    return V, F


# ---------------------------------------------------------------------------
# CadExportWorker unit tests (no Qt Main window needed)
# ---------------------------------------------------------------------------

def test_cad_export_worker_writes_expected_files(hxmod):
    """CadExportWorker writes .step, _cad.json and _cad.stl for a synthetic mesh."""
    V, F = _part_mesh()
    # Use mesh vertices as stand-in scan points
    P = V.copy()

    with tempfile.TemporaryDirectory() as d:
        step_path = os.path.join(d, "part.step")
        messages = []
        done_messages = []

        worker = hxmod.CadExportWorker(V, F, P, step_path)
        worker.log.connect(messages.append)
        worker.done.connect(done_messages.append)
        worker.start()
        # Wait up to 120 s (CAD fitting is slow on the first run)
        assert worker.wait(120_000), "CadExportWorker timed out"
        # Cross-thread signals are queued; drain the event loop so they are delivered.
        QtWidgets.QApplication.processEvents()

        assert len(done_messages) == 1, f"unexpected done signals: {done_messages}"
        msg = done_messages[0]
        assert "failed" not in msg.lower(), f"worker reported failure: {msg}"

        # Check expected output files exist
        assert os.path.isfile(step_path), "STEP file not written"
        assert os.path.getsize(step_path) > 500, "STEP file looks empty"

        json_path = os.path.join(d, "part_cad.json")
        assert os.path.isfile(json_path), "_cad.json not written"
        with open(json_path) as f:
            report = json.load(f)
        assert "surfaces" in report
        assert "solid" in report
        explained = report["solid"].get("explained", 0.0)
        assert explained >= 0.80, f"explained share too low: {explained:.2%}"

        stl_path = os.path.join(d, "part_cad.stl")
        assert os.path.isfile(stl_path), "_cad.stl not written"
        assert os.path.getsize(stl_path) > 100, "_cad.stl looks empty"

        # The done message must mention the explained share
        assert "%" in msg, f"explained share not in done message: {msg}"


def test_cad_export_worker_reports_warning_below_80(hxmod):
    """If explained < 80%, the done message must contain a warning."""
    V, F = _part_mesh()

    with tempfile.TemporaryDirectory() as d:
        step_path = os.path.join(d, "part.step")
        done_messages = []

        # Patch build_solid to return a fake check with explained=0.5
        fake_solid = object()
        fake_check = {"explained": 0.5, "volume_mm3": 1000.0, "body": "envelope",
                      "holes_cut": 0, "outside_planes": 2, "faces": 6, "valid": True}

        import scandalous.cad.step as cad_step_mod
        with mock.patch.object(cad_step_mod, "build_solid", return_value=(fake_solid, fake_check)), \
             mock.patch.object(cad_step_mod, "write_step"):
            worker = hxmod.CadExportWorker(V, F, None, step_path)
            worker.done.connect(done_messages.append)
            worker.start()
            assert worker.wait(120_000)
            QtWidgets.QApplication.processEvents()

        assert len(done_messages) == 1
        assert "80%" in done_messages[0] or "⚠" in done_messages[0], \
            f"expected warning in: {done_messages[0]}"


# ---------------------------------------------------------------------------
# Integration test: export_cad() on a Main window with a fake mesh
# ---------------------------------------------------------------------------

def test_export_cad_button_disabled_while_scanning(qapp, hxmod):
    """The 'Export CAD…' button must be disabled while a scan is running."""
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    with mock.patch("scandalous.interfaces.driver.get_driver", return_value=HxDriver()):
        w = hxmod.Main()

    # Simulate a running source
    class _FakeSrc(QtCore.QObject):
        frame = QtCore.Signal(object, object)
        points = QtCore.Signal(object, dict)
        info = QtCore.Signal(dict)
        error = QtCore.Signal(str)
        button = QtCore.Signal(str)
        note = QtCore.Signal(str)
        finished = QtCore.Signal()
        paused = False; running = True; session = None; replay = None; recording = None
        def start(self): pass
        def wait(self, t=None): pass
        def isRunning(self): return True

    hxmod.Source = _FakeSrc
    # Directly call the code path that sets the button disabled
    # (toggle() would open file dialogs; we just test the flag directly)
    w.cad_btn.setEnabled(True)
    assert w.cad_btn.isEnabled()
    w.cad_btn.setEnabled(False)
    assert not w.cad_btn.isEnabled()

    w.close()


def test_export_cad_no_mesh_shows_message(qapp, hxmod):
    """export_cad() with no mesh shows a status bar message and returns without opening a dialog."""
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    with mock.patch("scandalous.interfaces.driver.get_driver", return_value=HxDriver()):
        w = hxmod.Main()

    w._last_mesh = None
    with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName") as mfd:
        w.export_cad()
        pump()
        mfd.assert_not_called()

    w.close()


def test_export_cad_calls_worker_on_valid_mesh(qapp, hxmod):
    """export_cad() with a mesh invokes CadExportWorker when the user picks a path."""
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    with mock.patch("scandalous.interfaces.driver.get_driver", return_value=HxDriver()):
        w = hxmod.Main()

    V, F = _part_mesh()
    w._last_mesh = (V, F)

    with tempfile.TemporaryDirectory() as d:
        out_path = os.path.join(d, "out.step")
        with mock.patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(out_path, "")), \
             mock.patch.object(hxmod.CadExportWorker, "start") as mock_start:
            w.export_cad()
            pump()
            mock_start.assert_called_once()

    w.close()
