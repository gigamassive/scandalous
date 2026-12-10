# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os
import time

import numpy as np
from PySide6 import QtGui, QtWidgets

from scandalous.files import notes as N


from app.view_helpers import part_view


class Files:
    """The scan file on show: opening, saving, and what is kept in it. A part of the main window
    (app.window.main.Main): `self` is the window."""

    # --- the scan file: one file holds the scans, the model, the notes and the CAD description (scandalous.files.scanfile)
    def next_base(self):
        """Where the next scan is saved, without an extension: the place chosen on the file card, or a dated name."""
        from scandalous.files import scanfile as SF
        if self.file_next:
            return SF.stem(self.file_next)
        return os.path.join(self.scan_dir, f"hx_{time.strftime('%Y%m%d_%H%M%S')}")

    def show_file(self):
        from scandalous.files import scanfile as SF
        if self.file_path:
            self.file_card.show_file("SCAN FILE", self.file_path, True)
        elif self._file_doc is not None:
            self.file_card.show_file("OPENED FROM AN OLDER SCAN: NOT IN ONE FILE YET", self._file_doc["base"] + SF.EXT, True)
        else:
            path = self.file_next or os.path.join(self.scan_dir, "hx_(date)_(time)" + SF.EXT)
            self.file_card.show_file("THE NEXT SCAN IS SAVED AS", path, False)
        if self.bench.place:
            self.place()

    def built_file(self, path):
        """A build has written its scan file: it is the file on show, and the next scan gets a name of its own."""
        self.file_path, self._file_doc, self._file_notes = path, None, None
        if self.file_next:
            self.scan_dir, self.file_next = os.path.dirname(self.file_next), None      # later scans go to the same place
        self.show_file()

    def keep_notes_in_file(self):
        """The notes go into the scan file whenever they change."""
        if not self.file_path:
            return
        from scandalous.files import scanfile as SF
        rows = N.rows([n for n in self.notes if n.said() or n.kind == "question"])
        if rows == (self._file_notes or []):
            return
        try:
            SF.update(self.file_path, notes=rows)
            self._file_notes = rows
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save the notes: {exc}", 8000)

    def keep_cad_in_file(self, result):
        """The CAD model just made goes into the scan file: its description and the STEP.
        Only the description modeller writes those files; a surface-fitting result has nothing to keep here."""
        if not self.file_path or not self._cad_base:
            return
        if result.get("description") is None:
            return
        import json
        from scandalous.files import scanfile as SF
        cad = {}
        try:
            with open(self._cad_base + "_description.json") as f:
                cad["description"] = json.load(f)
            with open(self._cad_base + "_cad.step", "rb") as f:
                cad["step"] = f.read()
            SF.update(self.file_path, cad=cad)
        except (OSError, ValueError) as exc:
            self.statusBar().showMessage(f"Could not put the CAD model into the scan file: {exc}", 8000)

    def file_busy(self):
        return (self.source is not None or self.series_busy()
                or self.job_running(getattr(self, "mesher", None)) or self.job_running(self._cad_model_worker))

    def open_file(self, path=None):
        """Open a scan file: its model is on show with its notes, its scans are the series, and the CAD model can be
        made from it. Scans saved by older versions (NAME_scan.npz and the files beside it) open the same way."""
        from scandalous.files import scanfile as SF
        if self.file_busy():
            self.statusBar().showMessage("Stop the scan, or wait for the model, before opening a file", 6000); return False
        if path is None:
            start = os.path.dirname(self.file_path) if self.file_path else self.scan_dir
            path = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open a scan", start, f"Scans (*{SF.EXT} *{SF.OLD_EXT} *_scan.npz);;All files (*)")[0]
        if not path:
            return False
        if not SF.is_scan_file(path):                   # a loose file of a scan that has its one file: open that
            import re
            base = re.sub(r"(_part\d+)?_(scan\.npz|mesh\.ply)$|\.stl$", "", path)
            whole = next((base + ext for ext in SF.EXTS if os.path.exists(base + ext)), None)
            if whole:
                path = whole
        self.statusBar().showMessage(f"Opening {os.path.basename(path)}…")
        QtWidgets.QApplication.processEvents()
        try:
            loose = not SF.is_scan_file(path)
            doc = SF.from_loose(path) if loose else SF.load(path)
        except (OSError, ValueError, KeyError) as exc:
            self.statusBar().showMessage(f"Could not open {os.path.basename(path)}: {exc}", 10000)
            self.say(f"Could not open {os.path.basename(path)}: {exc}")
            return False
        if loose:
            import re
            doc["base"] = re.sub(r"(_part\d+)?_scan\.npz$", "", path)
        self.show_doc(doc, None if loose else path)
        self.statusBar().showMessage(f"Opened {path}", 6000)
        return True

    def show_doc(self, doc, path):
        """Put an opened scan on show (`path`: its scan file, None when it came from loose files)."""
        from scandalous.files import scanfile as SF
        self.session, self.board_xf = None, None
        self.clear_laps()
        self.clear_cloud()
        self.series, self.series_dir, self.series_path = list(doc["parts"]), None, None
        self.series_picks, self.series_cache, self.series_fits, self._series_pair_spec = [], {}, None, None
        base = SF.stem(path) if path else doc["base"]
        self._notes_session = None
        n_scans = len(doc["parts"])
        self._level_view = True
        for part in doc["parts"]:                       # each scan's thumbnail, as after scanning them
            self.add_lap(*part_view(part))
        if doc["mesh"] is None:
            self._shown = None
            self.offer_cad_model(None, None)
            self.file_path, self._file_doc = path, None if path else doc
            self.update_series()
            self.show_file()
            self.say(f"Opened {os.path.basename(base)}: {n_scans} scan(s) and no model. They are in the series: "
                     "open the options and press 'Merge series + save STL…' to build it.")
            return
        V, F, colors = doc["mesh"]
        V = np.asarray(V, float)
        self.show_mesh(V, F, colors)
        self.view3d.opts["center"] = QtGui.QVector3D(*np.median(V, 0))
        self.view3d.setCameraPosition(distance=450, elevation=35, azimuth=-60)
        self._shown = (V, np.asarray(F))
        self._last_mesh = (V, np.asarray(F))
        T, board = doc["placement"], doc["board"]
        if T is None and doc["scan"] is not None:       # saved before the placement was kept: find it from the model
            T, board = SF.found_placement(doc["scan"], V, F)
        self.offer_cad_model(SF.placed(doc["scan"], board, T), base)
        self.keep_result("mesh", V, F, colors)
        self.keep_saved_model(doc["cad"].get("step"))
        if doc["notes"] is not None:                    # the file's notes, not what may lie beside it
            self.notes = N.from_rows(doc["notes"])
        self.file_path, self._file_doc = path, None if path else doc       # only now: the file's notes are in hand
        self._file_notes = N.rows(self.notes) if doc["notes"] is not None else None
        self.show_notes()
        self.update_series()
        self.show_file()
        had = "  It has a CAD model: press Model to make it again from the scan and the notes." \
            if doc["cad"]["description"] is not None else ""
        self.say(f"Opened {os.path.basename(base)}: {len(F):,} triangles from {n_scans} scan(s), "
                 f"{len(self.notes)} note(s).{had}  " + self.PIN_HINT)
        self.update_bar()

    def keep_saved_model(self, step):
        """The CAD model an opened scan was saved with (STEP bytes) gets its thumbnail, to look at beside the mesh.
        It is the saved solid only: changing it starts from Model again."""
        if not step or self._cad_scan is None:
            return
        import tempfile
        try:
            import cadquery as cq
            from scandalous.cad import describe as D
            from scandalous.geometry.pick import refine
            with tempfile.NamedTemporaryFile(suffix=".step") as f:
                f.write(step); f.flush()
                solid = cq.importers.importStep(f.name).val()
            _, frame = D.to_board(self._cad_scan["points"][::50], self._cad_scan["board"])
            V, F = D.mesh(solid)
            V = D.from_board(V, frame)
            V, F = refine(V, F, max(float(np.linalg.norm(np.ptp(V, axis=0))) / 200, 0.4) if len(V) else 1.0, most=400_000)
            shown = self._result_shown
            self.keep_result("model", V, F)
            self.mark_result(shown)                     # the mesh stays on show: the model is one click away
        except Exception as exc:                        # an unreadable STEP costs only its thumbnail
            self.statusBar().showMessage(f"The saved CAD model could not be shown: {exc}", 8000)

    def save_file_as(self):
        """With a scan on show: save it as another file, which becomes the one open. With none: choose where the next
        scan is saved."""
        from scandalous.files import scanfile as SF
        have = self.file_path or self._file_doc is not None
        start = ((SF.stem(self.file_path) + SF.EXT if self.file_path else self._file_doc["base"] + SF.EXT) if have
                 else self.next_base() + SF.EXT)
        path = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the scan as" if have else "Save the next scan as", start, f"Scan (*{SF.EXT})")[0]
        if not path:
            return
        if not path.endswith(SF.EXT):
            path += SF.EXT
        if not have:
            self.file_next = path
            self.show_file()
            return
        try:
            if self.file_path:
                if os.path.abspath(path) != os.path.abspath(self.file_path):
                    import shutil
                    shutil.copyfile(self.file_path, path)
            else:
                doc = dict(self._file_doc, notes=N.rows([n for n in self.notes if n.said() or n.kind == "question"]))
                SF.write(path, doc)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save {os.path.basename(path)}: {exc}", 10000); return
        self.file_path, self._file_doc = path, None
        self._file_notes = None
        self._cad_base = SF.stem(path)
        self.keep_notes_in_file()
        self.show_file()
        self.statusBar().showMessage(f"Saved {path}", 8000)
