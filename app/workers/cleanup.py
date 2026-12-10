# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that asks the model which parts of a mesh are strays."""

from PySide6 import QtCore




class ClaudeCleanupWorker(QtCore.QThread):
    """Run segmentation + Claude API call off the UI thread."""
    done = QtCore.Signal(object, object, object)   # plan dict, labels, regions
    error = QtCore.Signal(str)
    status = QtCore.Signal(str)

    def __init__(self, scan, instruction):
        super().__init__()
        self._scan = scan
        self._instruction = instruction

    def run(self):
        try:
            from scandalous.geometry.segment import segment
            import scandalous.ai.cleanup as ai_mod
            self.status.emit("Segmenting regions…")
            labels, regions = segment(self._scan)
            self.status.emit(f"Asking the AI model ({len(regions)} region(s))…")
            plan = ai_mod.cleanup_plan(self._scan, labels, regions, self._instruction)
            self.done.emit(plan, labels, regions)
        except Exception as exc:
            self.error.emit(str(exc))
