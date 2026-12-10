# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os
import time

import numpy as np
from PySide6 import QtWidgets
import pyqtgraph.opengl as gl

from scandalous import paths
from scandalous import pipeline as PL

import cv2

from app.bridge_server import _kind_of
from app.dialogs.cleanup import ClaudeCleanupDialog
from app.workers.cad_export import CadExportWorker
from app.workers.job import Job


class Output:
    """Exports, snapshots and recordings, the bridge to the agent, and the AI clean-up. A part of the main window
    (app.window.main.Main): `self` is the window."""

    def export_ply(self):
        if not self.cloud_chunks:
            self.statusBar().showMessage("Nothing to export yet", 4000); return
        path = QtWidgets.QFileDialog.getSaveFileName(self, "Export point cloud",
                                                     os.path.expanduser(f"~/hx_{time.strftime('%Y%m%d_%H%M%S')}.ply"), "PLY (*.ply)")[0]
        if not path:
            return
        if self.session is not None and self.session.n_points:
            scan = self.session.cleaned(log=lambda m: self.statusBar().showMessage(m))
            cloud, board = PL.fuse_scan(scan), scan["board"]
        else:
            cloud, board = PL.fuse(np.vstack(self.cloud_chunks), min_points=1), None
        PL.write_cloud(path, cloud, board)
        self.statusBar().showMessage(f"Exported {len(cloud['points']):,} fused points to {path}", 6000)

    def export_cad(self):
        if self._last_mesh is None:
            self.statusBar().showMessage("Mesh the scan first (Mesh + save STL…)", 5000); return
        if self.job_running(getattr(self, "_cad_worker", None)):
            return
        V, F = self._last_mesh
        P = None
        if self._last_scan is not None:
            P = np.asarray(self._last_scan["points"], float)
        default = os.path.expanduser(f"~/hx_{time.strftime('%Y%m%d_%H%M%S')}.step")
        path = QtWidgets.QFileDialog.getSaveFileName(self, "Export CAD (STEP)", default, "STEP (*.step)")[0]
        if not path:
            return
        if not path.endswith(".step"):
            path += ".step"
        self.cad_btn.setEnabled(False)
        self.statusBar().showMessage("Export CAD: fitting surfaces…")
        self._cad_worker = CadExportWorker(V, F, P, path)
        self._cad_worker.log.connect(lambda m: self.statusBar().showMessage(m))
        self._cad_worker.done.connect(self._on_cad_done)
        self.watch(self._cad_worker)
        self._cad_worker.start()

    def _on_cad_done(self, msg):
        self.cad_btn.setEnabled(True)
        self.statusBar().showMessage(msg, 15000)

    def next_bayer(self):
        self.bayer = (self.bayer + 1) % 4
        self.bayer_btn.setText(f"Colour pattern: {self.BAYER[self.bayer][0]}")

    def snapshot(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save snapshot to", os.path.expanduser("~"))
        if not d:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if self.mono:
            cv2.imwrite(f"{d}/hx_{stamp}_left.png", self.mono[0]); cv2.imwrite(f"{d}/hx_{stamp}_right.png", self.mono[1])
        if self.color is not None:
            cv2.imwrite(f"{d}/hx_{stamp}_color.png", cv2.cvtColor(self.color, cv2.COLOR_RGB2BGR))
        self.statusBar().showMessage(f"Saved snapshot {stamp} to {d}", 5000)

    def _open_auto_recording(self, source):
        """Every live scan is recorded so it can be replayed against better algorithms later. Only frames of the scan
        itself are written (not the wait for the trigger), and scandalous.files.recordings.prune keeps the newest few files."""
        try:
            os.makedirs(self.record_dir, exist_ok=True)
            from scandalous.files.recordings import Recording
            source.recording = Recording(os.path.join(self.record_dir, f"hx_{time.strftime('%Y%m%d_%H%M%S')}.raw"))
            source.record_paused, source.auto_recording = False, True
        except OSError as e:                    # a full disk must not stop a scan
            self.statusBar().showMessage(f"Not recording: {e}", 6000)

    def _open_recording(self, source):
        """Open a fresh raw recording file on *source* and show the path in the status bar."""
        path = os.path.join(paths.CAPTURE, f"hx_{time.strftime('%Y%m%d_%H%M%S')}.raw")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        from scandalous.files.recordings import Recording
        source.recording = Recording(path)
        self.statusBar().showMessage(f"Recording to {path}")

    def record(self, on):
        if not self.source:
            return  # button stays checked; recording will open when the next source starts
        if on:
            self._open_recording(self.source)
        elif self.source.recording:
            f, self.source.recording = self.source.recording, None
            f.close()

    # --- live bridge helpers ---------------------------------------------

    def _bridge_snapshot(self) -> list:
        """Return a list of bridge-publishable objects from the current app state."""
        objects = []
        if self._last_scan is not None:
            objects.append({"name": "scan", "kind": "scan", "data": self._last_scan})
        for i, s in enumerate(self.series):
            objects.append({"name": f"series_{i + 1}", "kind": "scan", "data": s})
        if self._last_mesh is not None:
            V, F = self._last_mesh
            objects.append({"name": "mesh", "kind": "mesh", "data": {"V": V, "F": F}})
        return objects

    def _update_bridge_snapshot(self):
        """Push the current objects to the bridge server (call from UI thread)."""
        self._bridge.set_snapshot(self._bridge_snapshot())

    def _on_bridge_update(self, name: str, tool: str, data: object):
        """Slot: show an MCP-edited object in the 3D view (runs in the UI thread)."""
        label = f"MCP ({tool})" if tool and tool != "undo" else ("MCP undo" if tool == "undo" else "MCP update")
        kind = _kind_of(data)
        if kind == "mesh":
            V = np.asarray(data["V"], float)
            F = np.asarray(data["F"]).astype(int)
            self._last_mesh = (V, F)
            self.show_mesh(self._to_gl(V), F)
            self.statusBar().showMessage(f"{label}: updated mesh {name!r}", 6000)
        else:
            P = np.asarray(data["points"], float)
            self._last_scan = data
            self.cloud_chunks = [P.astype(np.float32)]
            self.cloud_n = len(P)
            self.cloud_centered = False
            self.draw_cloud()
            self.statusBar().showMessage(f"{label}: updated scan {name!r} ({len(P):,} pts)", 6000)
        # Keep the bridge snapshot current after showing the edit.
        self._update_bridge_snapshot()

    # --- AI-guided cleanup -----------------------------------------------

    def cleanup_with_claude(self):
        """Open the 'Clean up with AI…' dialog on the last saved scan."""
        if self._last_scan is None:
            self.statusBar().showMessage("Save a scan first (Add scan to series)", 5000)
            return
        dlg = ClaudeCleanupDialog(self._last_scan, self)
        dlg.preview_requested.connect(self._on_ai_preview)
        dlg.apply_requested.connect(self._on_ai_apply)
        dlg.finished.connect(self._on_ai_dialog_closed)
        dlg.exec()

    def _on_ai_preview(self, removed_pts):
        """Show removed points as red dots in the 3D view (or clear if None)."""
        if removed_pts is None or (hasattr(removed_pts, "__len__") and len(removed_pts) == 0):
            self._clear_ai_preview()
            return
        G = self._to_gl(np.asarray(removed_pts, float))
        if self._ai_preview_item is None:
            self._ai_preview_item = gl.GLScatterPlotItem(pos=G.astype(np.float32), size=2.5,
                                                          color=(1.0, 0.1, 0.1, 0.9))
            self.view3d.addItem(self._ai_preview_item)
        else:
            self._ai_preview_item.setData(pos=G.astype(np.float32), color=(1.0, 0.1, 0.1, 0.9), size=2.5)

    def _clear_ai_preview(self):
        if self._ai_preview_item is not None:
            self.view3d.removeItem(self._ai_preview_item)
            self._ai_preview_item = None

    def _on_ai_apply(self, new_scan, msg):
        """Apply the AI cleanup: replace _last_scan and update the 3D display."""
        self._clear_ai_preview()
        self._ai_undo_data = dict(self._last_scan)
        self.undo_ai_btn.setEnabled(True)
        self._last_scan = new_scan
        self.cloud_chunks = [np.asarray(new_scan["points"], np.float32)]
        self.cloud_n = len(new_scan["points"])
        self.cloud_centered = False
        self.cloud_rows, self.support = [], None
        self.draw_cloud()
        self._update_bridge_snapshot()
        self.statusBar().showMessage(msg, 10000)

    def _on_ai_dialog_closed(self):
        """Called whenever the dialog closes (Apply or Cancel); always clears the preview."""
        self._clear_ai_preview()

    def undo_ai_cleanup(self):
        """Restore _last_scan to what it was before the last AI cleanup."""
        if self._ai_undo_data is None:
            return
        self._last_scan = self._ai_undo_data
        self._ai_undo_data = None
        self.undo_ai_btn.setEnabled(False)
        self.cloud_chunks = [np.asarray(self._last_scan["points"], np.float32)]
        self.cloud_n = len(self._last_scan["points"])
        self.cloud_centered = False
        self.cloud_rows, self.support = [], None
        self.draw_cloud()
        self._update_bridge_snapshot()
        self.statusBar().showMessage("AI cleanup undone", 4000)

    def closeEvent(self, e):
        self._closing = True
        self._bridge.running = False
        self._bridge.wait(2000)
        self.stop()
        jobs = [j for j in [self._job] + self._abandoned if isinstance(j, Job)]
        for job in jobs:                                # a job under way stops at its next safe point
            job.cancel()
        for job in jobs:                                # a thread must have ended before its object goes
            job.wait(5000)
        self.flush_components()
        super().closeEvent(e)
