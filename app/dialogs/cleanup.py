# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dialog that shows the AI clean-up's proposal."""

import numpy as np
from PySide6 import QtCore, QtWidgets



from app.workers.cleanup import ClaudeCleanupWorker


DROPPED = []        # runs that were cancelled, until their threads end


class ClaudeCleanupDialog(QtWidgets.QDialog):
    """Modal dialog: type an instruction, run the AI, preview and apply the cleanup plan."""
    preview_requested = QtCore.Signal(object)      # (M,3) float32 removed pts, or None to clear
    apply_requested = QtCore.Signal(object, str)   # new scan dict, status bar message

    def __init__(self, scan, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Clean up with AI…")
        self.setMinimumWidth(500)
        self._scan = scan
        self._plan = self._labels = self._regions = None
        self._worker = None

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Instruction (what to keep or remove):"))
        self._instr = QtWidgets.QPlainTextEdit("keep only the main object")
        self._instr.setFixedHeight(72)
        lay.addWidget(self._instr)
        self._run_btn = QtWidgets.QPushButton("Run")
        self._run_btn.clicked.connect(self._run)
        lay.addWidget(self._run_btn)
        self._status_lbl = QtWidgets.QLabel("")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color:#888;font-size:11px")
        lay.addWidget(self._status_lbl)
        btns = QtWidgets.QDialogButtonBox()
        self._apply_btn = btns.addButton("Apply", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self._apply_btn.setEnabled(False)
        self._cancel_btn = btns.addButton("Cancel", QtWidgets.QDialogButtonBox.ButtonRole.RejectRole)
        self._apply_btn.clicked.connect(self._apply)
        self._cancel_btn.clicked.connect(self._cancel)
        lay.addWidget(btns)

    def _run(self):
        self._run_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)
        self._status_lbl.setStyleSheet("color:#888;font-size:11px")
        self._status_lbl.setText("Running…")
        self._worker = ClaudeCleanupWorker(self._scan, self._instr.toPlainText().strip())
        self._worker.done.connect(self._on_done)
        self._worker.error.connect(self._on_error)
        self._worker.status.connect(self._status_lbl.setText)
        self._worker.start()

    def _on_done(self, plan, labels, regions):
        self._plan, self._labels, self._regions = plan, labels, regions
        keep = plan.get("keep", [])
        remove = plan.get("remove", [])
        clip = plan.get("clip")
        clip_note = ""
        if isinstance(clip, dict):
            if "from_region" in clip:
                clip_note = f", clip at region {clip['from_region']} ({clip.get('keep', 'above')})"
            elif "points" in clip:
                clip_note = f", clip by plane ({clip.get('keep', 'above')})"
        self._status_lbl.setStyleSheet("font-size:11px")
        self._status_lbl.setText(
            f"<b>keep</b> {keep}, <b>remove</b> {remove}{clip_note}<br>"
            f"<i>{plan.get('explanation', '')}</i>")
        self._apply_btn.setEnabled(True)
        # Preview: show region-removed points in red
        pts = np.asarray(self._scan["points"])
        lbl_arr = np.asarray(labels, np.int32)
        remove_set = set(remove)
        mask = np.isin(lbl_arr, sorted(remove_set)) if remove_set else np.zeros(len(pts), bool)
        self.preview_requested.emit(pts[mask].astype(np.float32) if mask.any() else np.zeros((0, 3), np.float32))

    def _on_error(self, msg):
        self._run_btn.setEnabled(True)
        self._status_lbl.setStyleSheet("color:#c33;font-size:11px")
        self._status_lbl.setText(msg)

    def _apply(self):
        if self._plan is None:
            return
        import scandalous.ai.cleanup as ai_mod
        try:
            new_scan = ai_mod.apply_plan(self._scan, self._labels, self._regions, self._plan)
        except Exception as exc:
            self._status_lbl.setStyleSheet("color:#c33;font-size:11px")
            self._status_lbl.setText(f"Apply failed: {exc}")
            return
        rid = self._plan.get("_request_id", "")
        usage = self._plan.get("_usage")
        msg = f"AI cleanup applied ({len(new_scan['points']):,} pts remain)"
        if rid:
            msg += f" | req {rid}"
        if usage:
            msg += (f" | {getattr(usage, 'input_tokens', '?')} in"
                    f" / {getattr(usage, 'output_tokens', '?')} out tok")
        self.apply_requested.emit(new_scan, msg)
        self.accept()

    def drop_run(self):
        """Cancel or close while the AI model is being asked: the request cannot be called back, so its answer is
        dropped when it comes. The worker is kept until its thread has ended."""
        w, self._worker = self._worker, None
        if w is None or not w.isRunning():
            return
        for signal in (w.done, w.error, w.status):
            try:
                signal.disconnect()
            except (RuntimeError, TypeError):
                pass
        DROPPED.append(w)
        w.finished.connect(lambda w=w: DROPPED.remove(w) if w in DROPPED else None)

    def _cancel(self):
        self.drop_run()
        self.preview_requested.emit(None)
        self.reject()

    def closeEvent(self, e):
        self.drop_run()
        self.preview_requested.emit(None)
        super().closeEvent(e)
