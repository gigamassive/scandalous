# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os

import numpy as np

from scandalous.files import notes as N


from app.dialogs.settings import SettingsDialog, model_key_in_force
from app.widgets.scan_view import TintMesh
from app.workers.cad_model import CadModelWorker


class Model:
    """The CAD model: which modeller and exporter, the settings window, making and updating the model. A part of the
    main window (app.window.main.Main): `self` is the window."""

    # --- the modeller: which way the scan becomes a CAD model
    def _populate_modeller_box(self):
        """Fill the modeller box from the installed modellers on the `modeller` point, in the registry's display
        order. A broken entry is skipped. The chosen one is selected; changing the selection persists the choice."""
        self._fill_choice_box(self.modeller_box, "modeller")
        self.modeller_box.currentIndexChanged.connect(self._on_modeller_changed)

    def _on_modeller_changed(self, _):
        """Persist the chosen modeller to the extensions settings file."""
        from scandalous import ext
        name = self.modeller_box.currentData()
        if name:
            settings = ext.load_settings()
            settings["modeller"] = name
            ext.save_settings(settings)

    def _chosen_modeller(self):
        """The Modeller the user has chosen in the modeller box, built."""
        from scandalous import ext
        return ext.get("modeller")

    def _populate_exporter_box(self):
        """Fill the exporter box from the installed exporters on the `exporter` point, in the registry's display
        order. A broken entry is skipped. The chosen one is selected; changing the selection persists the choice."""
        self._fill_choice_box(self.exporter_box, "exporter")
        self.exporter_box.currentIndexChanged.connect(self._on_exporter_changed)

    def _on_exporter_changed(self, _):
        """Persist the chosen exporter to the extensions settings file."""
        from scandalous import ext
        name = self.exporter_box.currentData()
        if name:
            settings = ext.load_settings()
            settings["exporter"] = name
            ext.save_settings(settings)

    def _chosen_exporter(self):
        """The Exporter the user has chosen in the exporter box, built."""
        from scandalous import ext
        return ext.get("exporter")

    # --- the model provider: which features are on, and the Settings window
    def model_ready(self):
        """Whether the model features are on: a key in the environment, or one saved in Settings."""
        from scandalous.interfaces.provider import default_provider
        return model_key_in_force(default_provider())

    def open_settings(self):
        """The Settings window: the components and the model provider's key. A saved change takes effect without
        restarting: the buttons that need the key are re-checked when the dialog closes, and a changed component
        is swapped now, or when the scan or job in progress ends (app.window.components)."""
        dlg = SettingsDialog(self, apply_components=self.request_components, current_components=self.components_in_use)
        dlg.changed.connect(self._refresh_model_buttons)
        dlg.exec()
        self._refresh_model_buttons()

    def _refresh_model_buttons(self):
        """Re-check the buttons that need the model provider's key: a key saved in Settings turns them on
        without a restart."""
        ready = self.model_ready()
        self.claude_btn.setEnabled(ready)
        self.claude_btn.setToolTip("" if ready else
                                   "Open Settings (under Options) and save the model provider's API key to enable AI-guided cleanup")
        if not self.cad_model_btn.isHidden():
            has_board = self._cad_scan is not None and np.asarray(self._cad_scan.get("board", ())).size >= 6
            self.cad_model_btn.setEnabled(has_board and ready)
            self.cad_model_btn.setToolTip("" if has_board and ready else
                                          "Open Settings (under Options) and save the model provider's API key to turn this on" if has_board else
                                          "A CAD model needs the part scanned lying on the marker board")

    # --- the CAD model: described by the agent, corrected by the user in words
    def offer_cad_model(self, scan, base):
        """A scan has been meshed: it can now be turned into a CAD model."""
        self._cad_scan, self._cad_base, self._cad_result = scan, base, None
        self.drop_result("model")                       # it was made from an earlier mesh
        self.close_note()
        again = self.session is not None and self.session is self._notes_session    # the same scan, meshed again
        self._notes_session = self.session
        if not again:
            self.notes = []
        if base and os.path.exists(base + "_notes.json"):             # notes are kept beside the scan
            try:
                self.notes = N.load(base + "_notes.json")
            except (OSError, ValueError, TypeError):
                pass
        has_board = scan is not None and np.asarray(scan.get("board", ())).size >= 6
        has_key = self.model_ready()
        self.cad_model_btn.setVisible(True)
        self.cad_model_btn.setEnabled(has_board and has_key)
        self.cad_model_btn.setToolTip("" if has_board and has_key else
                                      "Open Settings (under Options) and save the model provider's API key to turn this on" if has_board else
                                      "A CAD model needs the part scanned lying on the marker board")
        for w in (self.cad_text, self.cad_box, self.cad_update_btn):
            w.setVisible(False)
        self.cad_card.setVisible(False)
        self.show_notes()
        self.update_bar()

    def _start_cad_model(self, previous=None):
        if self.job_running(self._cad_model_worker):
            return
        self.close_note()
        self.cad_model_btn.setEnabled(False); self.cad_update_btn.setEnabled(False)
        self._cad_model_worker = CadModelWorker(self._cad_scan, self._cad_base, previous, notes=self.notes)
        self._cad_model_worker.log.connect(self.say)
        self._cad_model_worker.done.connect(self.on_cad_model)
        self.watch(self._cad_model_worker)
        self._cad_model_worker.start()

    def make_cad_model(self):
        if self._cad_scan is None:
            self.statusBar().showMessage("Scan and mesh something first", 5000); return
        # with a model on show and notes it has not seen, the notes are applied to it; otherwise it is made afresh
        self._start_cad_model(self._cad_result if any(n.open() for n in self.notes) else None)

    def update_cad_model(self):
        """The card's button: what is typed there becomes a note about the whole part, and every note the agent has
        not seen yet is applied to the model."""
        words = self.cad_box.toPlainText().strip()
        if self._cad_result is None:
            return
        if words:
            self.notes.append(N.Note(N.next_id(self.notes), words))
            self.cad_box.clear()
            self.show_notes()
        if not any(n.open() for n in self.notes):
            self.statusBar().showMessage("Type a note about the part, or pin one on the model, first", 5000); return
        self._start_cad_model(self._cad_result)

    def on_cad_model(self, result, msg):
        self.cad_model_btn.setEnabled(True)
        self.say(msg.replace(os.path.expanduser("~"), "~"))
        if result is None:
            return
        self._cad_result = result
        self.keep_cad_in_file(result)
        self.take_answers(result)
        self.cad_box.clear()
        # A modeller that cannot be revised with words turns the Update box off and says why.
        revisable = result.get("revisable", True)
        if revisable:
            self.cad_update_btn.setEnabled(True)
            self.cad_update_btn.setToolTip("")
            for w in (self.cad_text, self.cad_box, self.cad_update_btn):
                w.setVisible(True)
        else:
            self.cad_update_btn.setEnabled(False)
            self.cad_update_btn.setToolTip("This modeller cannot be revised with words")
            self.cad_box.setVisible(False)
            self.cad_update_btn.setVisible(False)
            self.cad_text.setVisible(True)
        self.cad_card.setVisible(True)
        from scandalous.geometry.pick import refine
        V = np.asarray(result["V"], float)                      # in triangles small enough for the brush to shade
        V, F = refine(V, result["F"], max(float(np.linalg.norm(np.ptp(V, axis=0))) / 200, 0.4) if len(V) else 1.0, most=400_000)
        colors = None
        if result.get("scan_seen") is not None:                 # the model in the colours of its miss against the scan
            from scandalous.cad import describe as D
            colors = D.miss_colours(V, F, result["scan_seen"])[1]
        self.show_mesh(self._to_gl(V), F, colors if self.miss_shown else None)
        self._shown = (V, F)
        self.keep_result("model", V, F, colors)
        self.show_notes()
        self.say(self.agent.text() + "  " + self.PIN_HINT)

    def show_mesh(self, G, F, colors=None):
        self._lap_shown = None                  # a new result: the view is on it, not on one scan
        for v in self.lap_views:
            v["btn"].setChecked(False)
        if self.mesh_item is not None:
            self.view3d.removeItem(self.mesh_item)
        # Vertex colours always, the plain grey too: the brush paints by changing them. pyqtgraph's "shaded" shader
        # lights the side its normals face away from the camera, so the (correctly outward-wound) mesh is drawn with
        # reversed winding; the saved STL is unaffected.
        vc = np.empty((len(G), 4), np.uint8)
        vc[:, :3] = (191, 199, 209) if colors is None else np.asarray(colors, np.uint8)
        vc[:, 3] = 255
        self._mesh_base, self._tinted = vc, 0
        self.mesh_item = TintMesh(vertexes=G.astype(np.float32), faces=F[:, [0, 2, 1]], vertexColors=vc, smooth=True,
                                  shader="shaded")
        self.view3d.addItem(self.mesh_item)
        self.cloud_visible(False)
