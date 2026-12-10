# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""CANCEL: a job under way (meshing, a series, the CAD model, an export, the AI clean-up) can be stopped."""
# ruff: noqa: F811  (the fixtures are test_app's, imported below)
import os
import time
import unittest.mock as mock

import numpy as np

from test_app import FakeSession, hxmod, qapp, win  # noqa: F401  (fixtures)


# ---------------------------------------------------------------------------
# CANCEL: any job under way can be stopped
# ---------------------------------------------------------------------------

class SlowSession(FakeSession):
    """A scan whose clean-up goes on, logging as the real one does, until the job is cancelled (or 5 s pass)."""

    def cleaned(self, log=print):
        end = time.time() + 5
        while time.time() < end:
            log("aligning frames…")
            time.sleep(0.005)
        return super().cleaned(log)


def _until(qapp, test, seconds=5.0):
    end = time.time() + seconds
    while not test() and time.time() < end:
        qapp.processEvents(); time.sleep(0.005)
    return test()


def test_a_cancelled_mesh_job_stops_at_its_next_line_says_nothing_more_and_writes_nothing(hxmod, tmp_path):
    path, said = str(tmp_path / "scan.stl"), []
    worker = hxmod.MeshWorker(FakeSession(5000), path)
    worker.done.connect(lambda *a: said.append(a))
    fake_V = np.random.default_rng(1).uniform(-20, 20, (100, 3)).astype(np.float32)

    def mesh(*a, **k):                                      # cancelled while the mesh is being built
        worker.cancel()
        return fake_V, np.arange(99).reshape(33, 3).astype(np.int32)

    with mock.patch("scandalous.scanning.scan.mesh_scan", side_effect=mesh), \
         mock.patch("scandalous.scanning.scan.level_on_board", return_value=fake_V):
        worker.run()
    assert said == []
    assert not (tmp_path / "scan.stl").exists() and not (tmp_path / "scan_mesh.ply").exists()
    assert not list(tmp_path.glob("*.scandalous"))
    assert (tmp_path / "scan_scan.npz").exists()            # written whole before the cancel: the scan is not lost

    worker = hxmod.MeshWorker(FakeSession(5000), str(tmp_path / "b.stl"))
    worker.done.connect(lambda *a: said.append(a))
    worker.cancel()                                         # before it starts
    worker.run()
    assert said == [] and not list(tmp_path.glob("b*"))


def test_cancelled_series_jobs_and_export_write_nothing(hxmod, tmp_path):
    said = []
    add = hxmod.SeriesAddWorker(FakeSession(5000), str(tmp_path / "parts" / "p1_scan.npz"))
    add.done.connect(lambda *a: said.append(a))
    add.session.cleaned = lambda log=print, c=add.session.cleaned: (add.cancel(), c(log))[1]
    add.run()
    assert said == [] and not (tmp_path / "parts").exists()

    merge = hxmod.SeriesMergeWorker([], str(tmp_path / "m.stl"), (0.5, 2.0), [], {}, sessions=[FakeSession(5000)])
    merge.done.connect(lambda *a: said.append(a))
    merge.cancel()
    merge.run()
    assert said == [] and not list(tmp_path.glob("m*"))

    export = hxmod.CadExportWorker(np.zeros((3, 3)), np.zeros((1, 3), int), None, str(tmp_path / "e.step"))
    export.done.connect(lambda *a: said.append(a))
    export.cancel()
    export.run()
    assert said == [] and not list(tmp_path.glob("e*"))


def test_a_cancelled_cad_model_drops_the_answer_that_comes_back(hxmod, tmp_path):
    """The call to the AI model cannot be called back: it runs to its end, and what it returns is not used."""
    said, job = [], None

    class Modeller:
        id = "other"

        def model(self, scan, **k):
            job.cancel()                                    # CANCEL is pressed while the answer is on its way
            return mock.Mock()

    job = hxmod.CadModelWorker({}, str(tmp_path / "x"), modeller=Modeller())
    job.done.connect(lambda *a: said.append(a))
    job.run()
    assert said == [] and not list(tmp_path.glob("x_cad*")) and not list(tmp_path.glob("x_description*"))


def test_cancel_gives_the_window_back_at_once_while_the_job_ends_by_itself(win, hxmod, qapp):
    win.session = SlowSession(5000)
    win.make_mesh(auto=True)
    job = win.mesher
    assert not win.cancel_btn.isHidden() and not win.start_btn.isEnabled() and not win.progress.isHidden()
    assert _until(qapp, lambda: "aligning" in win.statusBar().currentMessage())
    t0 = time.time()
    win.cancel_btn.click()
    assert time.time() - t0 < 0.5                           # nothing is waited for
    assert win.cancel_btn.isHidden() and win.progress.isHidden() and win.start_btn.isEnabled()
    assert "Cancelled" in win.agent.text() and win.mesh_btn.isEnabled()
    assert not win.job_running(job) and win.session is not None      # the scan is kept
    assert _until(qapp, lambda: not job.isRunning() and job not in win._abandoned)
    qapp.processEvents()
    assert "Cancelled" in win.agent.text()                  # the job said nothing after it
    assert not [f for f in os.listdir(win.scan_dir) if f.endswith((".stl", ".ply", ".npz"))]


def test_another_job_can_start_while_a_cancelled_one_is_still_ending(win, hxmod, qapp):
    class Deaf(FakeSession):                                # a job in a call that cannot be interrupted
        def cleaned(self, log=print):
            log("aligning frames…")
            time.sleep(0.6)
            return super().cleaned(log)

    win.session = Deaf(5000)
    win.make_mesh(auto=True)
    first = win.mesher
    assert _until(qapp, lambda: "aligning" in win.statusBar().currentMessage())
    win.cancel_job()
    assert first.isRunning() and first in win._abandoned
    with mock.patch("app.window.cloud.MeshWorker") as MW:
        MW.return_value.isRunning.return_value = True
        MW.return_value.cancelled = False
        win.make_mesh(auto=True)
        assert MW.return_value.start.called and not win.cancel_btn.isHidden()
        second = win.mesher
        assert _until(qapp, lambda: first not in win._abandoned)       # the first ends at last
        assert win._job is second and not win.cancel_btn.isHidden()      # the second keeps its bar and CANCEL
        win._job = None
    win.mesher = None


def test_scans_whose_putting_together_was_cancelled_can_be_built_again(win, hxmod):
    laps = [FakeSession(5000), FakeSession(5000)]
    win.session = laps[-1]
    with mock.patch("app.window.series.SeriesMergeWorker") as SW:
        SW.return_value.isRunning.return_value = True
        SW.return_value.cancelled = False
        SW.return_value.CANCELLED, SW.return_value.CANCEL_NOTE = (None, None, None), "Cancelled: test"
        SW.return_value.done.emit.side_effect = lambda *a: win.on_series_merged(*a)
        win.merge_laps(laps)
        SW.return_value.cancel.side_effect = lambda: setattr(SW.return_value, "cancelled", True)
        win.cancel_job()
        assert "Cancelled" in win.agent.text() and not win.series_busy()
        win.make_mesh()                                     # Mesh + save STL… under the gear
        assert SW.call_count == 2 and SW.call_args.kwargs["sessions"] == laps
        win._job = None
    win.series_worker = None


def test_cancel_in_the_ai_cleanup_dialog_drops_the_answer(hxmod, qapp):
    scan = {"points": np.zeros((10, 3), np.float32)}
    dlg = hxmod.ClaudeCleanupDialog(scan)
    with mock.patch("scandalous.geometry.segment.segment", side_effect=lambda s: (time.sleep(0.3), ([], []))[1]), \
         mock.patch("scandalous.ai.cleanup.cleanup_plan", return_value={"keep": [], "remove": []}):
        dlg._run()
        worker = dlg._worker
        dlg._cancel()
        assert dlg._worker is None and worker in hxmod.DROPPED
        assert _until(qapp, lambda: worker not in hxmod.DROPPED)
    qapp.processEvents()
    assert dlg._plan is None and not dlg._apply_btn.isEnabled()
