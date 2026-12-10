# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
from PySide6 import QtCore

from scandalous import ext
from scandalous import pipeline as PL
from scandalous.interfaces import mode as MODES
from scandalous.interfaces.driver import get_driver


class Components:
    """Swapping an extension point's implementation while the app runs. A part of the main window
    (app.window.main.Main): `self` is the window.

    A change is made only while nothing runs. During a capture or a job (a mesh, a series, a model) it is kept and
    made when that ends, and the status line says so: a driver or a stage never changes in the middle. The driver
    is open only inside a capture, and a capture ends by closing it, which leaves the emitters in safe idle; so by
    the time a driver is swapped, the old one is closed and idle."""
    COMPONENTS_WAIT = "A scan or a job is running: the change is made when it ends."
    _pending_components = None       # (choices, rescan) asked for while something ran
    _components_timer = None

    def components_in_use(self):
        """What the window uses that the settings file does not say: the scan mode in the mode box."""
        return {"scan_mode": self.mode_box.currentData()}

    def request_components(self, choices, rescan=False):
        """Make these choices ({point: name}), and scan the plugin folders again if asked: now, or when the capture
        or job in progress ends. Returns what the status line says."""
        if self.file_busy():
            old, again = self._pending_components or ({}, False)
            self._pending_components = (dict(old, **choices), again or rescan)
            if self._components_timer is None:
                self._components_timer = QtCore.QTimer(self)
                self._components_timer.setInterval(300)
                self._components_timer.timeout.connect(self._components_when_idle)
            self._components_timer.start()
            note = self.COMPONENTS_WAIT
        else:
            note = self._apply_components(choices, rescan)
        self.statusBar().showMessage(note, 8000)
        return note

    def _components_when_idle(self):
        """The timer's tick while a change waits: make it once nothing runs."""
        if self._pending_components is None:
            self._components_timer.stop(); return
        if self.file_busy():
            return
        (choices, rescan), self._pending_components = self._pending_components, None
        self._components_timer.stop()
        self.statusBar().showMessage(self._apply_components(choices, rescan), 8000)

    def _apply_components(self, choices, rescan):
        if rescan:
            ext.rescan()
        try:
            ext.choose(choices)
        except ValueError as e:
            return str(e)
        PL.reset_stages()
        note = self._refresh_components(choices.get("scan_mode"))
        titles = ext.points()
        made = ", ".join(titles[p] for p in choices)
        return " ".join(filter(None, ["Plugin folders read again." if rescan else "", f"Changed: {made}." if made else "", note]))

    def _refresh_components(self, mode=None):
        """Show what is in use now: the modes the driver can run, the modeller and exporter boxes, the buttons
        that need the model. Returns a note when the scan mode asked for is not one the driver runs."""
        note = ""
        self._fill_mode_box(mode)
        if mode and self.mode_box.currentData() != mode:
            note = "The scanner in use does not run that scan mode."
        self._fill_choice_box(self.modeller_box, "modeller")
        self._fill_choice_box(self.exporter_box, "exporter")
        self._refresh_model_buttons()
        return note

    def _fill_mode_box(self, want=None):
        """The modes the driver in use supports, in the registry's order; `want` (else the one showing, else the
        handheld scan) is selected."""
        want = want or self.mode_box.currentData()
        supported = get_driver().supported_modes()
        self.mode_box.blockSignals(True)
        self.mode_box.clear()
        for key, m in MODES.modes().items():
            if key in supported:
                self.mode_box.addItem(m.name, key)
        idx = self.mode_box.findData(want)
        self.mode_box.setCurrentIndex(idx if idx >= 0 else max(self.mode_box.findData("handheld"), 0))
        self.mode_box.blockSignals(False)

    @staticmethod
    def _fill_choice_box(box, point):
        """The working implementations of a point in a box, the one in use selected."""
        box.blockSignals(True)
        box.clear()
        for e in ext.list_implementations(point):
            if not e["broken"]:
                box.addItem(e["display"], e["name"])
        box.setCurrentIndex(max(box.findData(ext.chosen(point)), 0))
        box.blockSignals(False)

    def flush_components(self):
        """The window is closing: save a change that was still waiting, so it is in use at the next start."""
        if self._pending_components is not None:
            (choices, _), self._pending_components = self._pending_components, None
            try:
                ext.choose(choices)
            except ValueError:
                pass
