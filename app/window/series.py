# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os
import time

import numpy as np
from PySide6 import QtGui, QtWidgets

from scandalous import pipeline as PL


from app.dialogs.pick import PointPickDialog
from app.workers.series_add import SeriesAddWorker
from app.workers.series_merge import SeriesMergeWorker


class Series:
    """A series of scans of one part: adding, aligning and merging them. A part of the main window
    (app.window.main.Main): `self` is the window."""

    # --- scan series: one object scanned in several orientations
    def series_busy(self):
        return self.job_running(self.series_worker)

    def update_series(self, text=None):
        n, busy = len(self.series), self.series_busy()
        if text is None:
            text = ("Scan the object, add it, reposition it, then scan and add it again." if n == 0 else
                    "1 scan in the series. Reposition the object and scan it again." if n == 1 else
                    f"{n} scans in the series. Scan another side, or merge.")
        self.series_info.setText(text)
        self.series_add_btn.setEnabled(not busy)
        self.series_add_saved_btn.setEnabled(not busy)
        self.series_pick_btn.setEnabled(not busy and n >= 2)
        self.series_merge_btn.setEnabled(not busy and n >= 2)
        self.series_clear_btn.setEnabled(not busy and n > 0)
        can_retry = bool(self.series_fits) and self.series_path and PL.next_picks(self.series_fits, self.series_picks) is not None
        self.series_next_btn.setEnabled(not busy and bool(can_retry))
        self.start_btn.setEnabled(not busy)

    def add_to_series(self):
        if self.series_busy():
            return
        if self.session is None or self.session.n_points == 0:
            self.statusBar().showMessage("Scan the object first, then add the scan to the series", 5000); return
        self.stop()
        self.series_dir = self.series_dir or os.path.expanduser(f"~/hx_series_{time.strftime('%Y%m%d_%H%M%S')}")
        path = os.path.join(self.series_dir, f"part_{len(self.series) + 1:02d}_scan.npz")
        self.series_worker = SeriesAddWorker(self.session, path)
        self.series_worker.log.connect(lambda m: self.statusBar().showMessage(m))
        self.series_worker.done.connect(self.on_series_added)
        self.watch(self.series_worker)
        self.series_worker.start()
        self.update_series("Cleaning this scan…")

    def add_saved_scans_to_series(self):
        if self.series_busy():
            return
        paths_chosen, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add saved scans to series", os.path.expanduser("~"), "Scan files (*_scan.npz)")
        if not paths_chosen:
            return
        added = 0
        for p in paths_chosen:
            name = os.path.basename(p)
            try:
                scan = dict(np.load(p, allow_pickle=False))
            except Exception as exc:
                self.statusBar().showMessage(f"Skipped {name}: {exc}", 8000)
                continue
            missing = [k for k in ("points", "origins", "board") if k not in scan]
            if missing:
                self.statusBar().showMessage(f"Skipped {name}: missing keys {missing}", 8000)
                continue
            if len(scan["points"]) < 1000:
                self.statusBar().showMessage(
                    f"Skipped {name}: only {len(scan['points'])} points (need ≥ 1000)", 8000)
                continue
            self.series.append(scan)
            self.series_picks, self.series_cache, self.series_fits, self.series_path = [], {}, None, None
            self._series_pair_spec = None
            added += 1
        if added:
            self.update_series()
            self.update_reset()
            self.statusBar().showMessage(f"Added {added} scan(s) from file. Series has {len(self.series)} scan(s).", 8000)
        else:
            self.update_series()

    def on_series_added(self, scan, msg):
        if not self.series_worker.cancelled:            # a cancelled job is still on its way out: nothing waits for it
            self.series_worker.wait()
        self.statusBar().showMessage(msg, 8000)
        if scan is None:
            self.update_series(); return
        self._last_scan = scan          # keep for bridge publishing
        self.series.append(scan)
        self.series_picks, self.series_cache, self.series_fits, self.series_path = [], {}, None, None
        self._series_pair_spec = None
        self.clear_cloud()
        self.session, self.board_xf = None, None
        self.reset_view()
        self.update_series()
        self.update_reset()
        self.banner(f"Scan {len(self.series)} added: reposition, press Start", "#1f5fa8")
        self._update_bridge_snapshot()

    def merge_series(self):
        if self.series_busy() or len(self.series) < 2:
            return
        if self.session is not None and self.session.n_points:
            self.statusBar().showMessage("Add the current scan to the series or clear it before merging", 6000); return
        default = os.path.expanduser(f"~/hx_merged_{time.strftime('%Y%m%d_%H%M%S')}.stl")
        path = QtWidgets.QFileDialog.getSaveFileName(self, "Save merged mesh", default, "STL (*.stl)")[0]
        if path:
            self.series_path = path
            self.run_merge()

    def next_alignment(self):
        picks = PL.next_picks(self.series_fits, self.series_picks) if self.series_fits else None
        if picks is not None and not self.series_busy():
            self.series_picks = picks
            self.run_merge()

    def open_pick_dialog(self):
        """Open the PointPickDialog for the last two scans in the series."""
        if self.series_busy() or len(self.series) < 2:
            return
        dlg = PointPickDialog(self.series[-2], self.series[-1], parent=self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            spec = dlg.pair_spec()
            if spec is not None:
                self._series_pair_spec = spec
                self.statusBar().showMessage(
                    f"Picked {len(spec['fixed'])} pairs. Click 'Merge series + save STL…' to run the alignment.", 8000)

    def merge_laps(self, sessions):
        """STOP after several scans of the object: clean each, align them, mesh them as one and save, with no dialog."""
        self.series, self.series_dir = [], None
        self.series_picks, self.series_cache, self.series_fits, self._series_pair_spec = [], {}, None, None
        self.series_path = self.next_base() + ".stl"
        self._kept_laps = list(sessions)                # so that a cancelled build can be asked for again
        os.makedirs(os.path.dirname(self.series_path), exist_ok=True)
        self.banner("Building the model…", "#555")
        self.say(f"Putting {len(sessions)} scans together: cleaning each, aligning them and building the mesh. "
                 "Aligning takes about a minute for each scan after the first.")
        self.run_merge(sessions)

    def run_merge(self, sessions=()):
        self.stop()
        # Build pairs list: one slot per additional scan; fill the last one with the
        # picked pair_spec (if any), leaving earlier slots as None (rotation search).
        n_extra = len(self.series) - 1
        pairs = [None] * n_extra
        if self._series_pair_spec is not None and n_extra > 0:
            pairs[-1] = self._series_pair_spec
        self.series_worker = SeriesMergeWorker(self.series, self.series_path, self.res_box.currentData(), self.series_picks,
                                               self.series_cache, pairs=pairs, sessions=sessions)
        self.series_worker.log.connect(lambda m: self.statusBar().showMessage(m))
        self.series_worker.done.connect(self.on_series_merged)
        self.watch(self.series_worker)
        self.series_worker.start()
        self.update_series("Merging: this takes about a minute per added scan the first time…")

    def on_series_merged(self, V, F, result, msg):
        if not self.series_worker.cancelled:
            self.series_worker.wait()
        self.statusBar().showMessage(msg, 12000)
        fits = "  " + ". ".join(PL.describe(result)) + "." if result is not None else ""     # how well each scan fitted
        self.say(msg.replace(os.path.expanduser("~"), "~") + fits)
        self.banner("Done" if V is not None else "", "#2a7a2a" if V is not None else None)
        if V is None:
            self.update_series(msg); return
        self._kept_laps = []
        self.series = self.series_worker.parts          # the scans as cleaned: the series tools work on them
        self.session, self.board_xf = None, None
        if result is None:                              # one scan had enough in it: meshed alone
            self.series_fits, self.series_picks = None, []
        else:
            self.series_fits, self.series_picks = result["fits"], result["picks"]
        self.cloud_chunks, self.cloud_n, self.cloud_centered = [], 0, False
        self.cloud_rows, self.support = [], None
        self.draw_cloud()
        self.show_mesh(V, F, getattr(self.series_worker, "vertex_colors", None))
        self.view3d.opts["center"] = QtGui.QVector3D(*np.median(V, 0))
        self.view3d.setCameraPosition(distance=450, elevation=35, azimuth=-60)
        self.update_series("<br>".join(PL.describe(result)) if result is not None else None)
        # the result can be noted on and turned into a CAD model like a single scan: it lies on the first scan's board
        self._level_view = True
        self._shown = (np.asarray(V, float), np.asarray(F))
        self.keep_result("mesh", V, F, getattr(self.series_worker, "vertex_colors", None))
        self.built_file(self.series_worker.scan_file)
        self.offer_cad_model(self.series_worker.cad_scan, os.path.splitext(self.series_worker.path)[0])
        self.say(self.agent.text() + "  " + self.PIN_HINT)
        self.update_bar()
        self.update_reset()

    def clear_series(self):
        self.series, self.series_dir, self.series_path = [], None, None
        self.series_picks, self.series_cache, self.series_fits = [], {}, None
        self._series_pair_spec = None
        self.update_series()
        self.update_reset()
