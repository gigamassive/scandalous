# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from scandalous.scanning.live_shade import UNLIT

from app.view_helpers import lap_thumb


class Thumbs:
    """The thumbnails down the left: one for each scan, then the mesh and the CAD model, and what a click on one puts
    on show. A part of the main window (app.window.main.Main): `self` is the window."""

    # --- one thumbnail for each finished scan
    def keep_lap(self):
        """The scan on show is finished: keep its cloud as drawn and add its thumbnail to the stack on the left."""
        P = self.shown_points()
        if not len(P):
            return
        G, col = self._to_gl(P), self.cloud_colors()
        if len(col) != len(G):                                                  # a draw in between: plain colours
            col = np.tile(UNLIT, (len(G), 1))
        G, col = G.astype(np.float32), col.astype(np.float32)
        self.add_lap(G, col, self.dots())

    def thumb_button(self, image, tip):
        btn = QtWidgets.QPushButton(self.lap_pips); btn.setCheckable(True); btn.setFlat(True)
        btn.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
        btn.setIconSize(QtCore.QSize(112, 84)); btn.setFixedSize(120, 92)
        btn.setStyleSheet("QPushButton{padding:0;border:2px solid #55555e;border-radius:8px;background:#202024}"
                          "QPushButton:hover{border-color:#8a8a96}QPushButton:checked{border-color:#3d8be8}")
        btn.setToolTip(tip)
        return btn

    def miss_switch(self, thumb):
        """The switch in the corner of the model's thumbnail: on, the model is drawn in the colours of its miss
        against the scan; off, plain."""
        sw = QtWidgets.QToolButton(thumb); sw.setCheckable(True); sw.setFixedSize(22, 22)
        sw.move(thumb.width() - 28, thumb.height() - 28)
        sw.setCursor(QtCore.Qt.PointingHandCursor)
        sw.setToolTip("Colour the model by how far it is from the scan (red and blue). Off: the model alone.")
        sw.setStyleSheet("QToolButton{border:2px solid #d8d8e0;border-radius:11px;background:#6c6c76}"
                         "QToolButton:hover{border-color:#ffffff}"
                         "QToolButton:checked{background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #e0483c,"
                         "stop:0.49 #e0483c,stop:0.51 #3c6ee0,stop:1 #3c6ee0)}")
        sw.toggled.connect(self.set_miss_shown)
        return sw

    def set_miss_shown(self, on):
        """Whether the CAD model is drawn in its miss colours. The model on show is drawn again; the choice stays
        for later models."""
        if on == self.miss_shown:
            return
        self.miss_shown = bool(on)
        if self._result_shown == "model" and self._lap_shown is None and self.source is None and "model" in self.results:
            r = self.results["model"]
            self.show_mesh(self._to_gl(r["V"]), r["F"], self.result_colours("model"))
            self.mark_result("model")
            self.show_notes()

    def result_colours(self, kind):
        """The vertex colours a result is drawn in: the model's are left out while its miss colours are off."""
        return None if kind == "model" and not self.miss_shown else self.results[kind]["colors"]

    def stack_thumbs(self):
        """The thumbnails down the left, in order: each scan, then the mesh made of them, then the CAD model."""
        lay = self.lap_pips.layout()
        btns = [v["btn"] for v in self.lap_views] + [self.results[k]["btn"] for k in ("mesh", "model") if k in self.results]
        for b in btns:
            lay.removeWidget(b)
        for b in btns:
            lay.addWidget(b)
        n = len(btns)                                   # sized here: the layout only works it out at the next event,
        self.lap_pips.setFixedSize(120, max(92 * n + 6 * (n - 1), 1))     # and until then the pictures lay on top of each other
        lay.activate()
        self.lap_pips.setVisible(n > 0)
        self.place()

    def add_lap(self, G, col, dots):
        """One scan's cloud (GL coordinates) gets its thumbnail in the stack on the left."""
        i = len(self.lap_views)
        btn = self.thumb_button(lap_thumb(G, col, number=i + 1),
                                f"Scan {i + 1}. After STOP, click to see this scan alone; click again for the result.")
        btn.clicked.connect(lambda _=False, k=i: self.show_lap(k))
        self.lap_views.append({"G": G, "col": col, "btn": btn, "dots": dots})
        self.stack_thumbs()

    def clear_laps(self):
        for v in self.lap_views + list(self.results.values()):
            v["btn"].hide(); v["btn"].setParent(None); v["btn"].deleteLater()
        self.lap_views, self._lap_shown, self.results, self._result_shown = [], None, {}, None
        self.lap_pips.setVisible(False)

    RESULTS = {"mesh": ("Mesh", (191, 199, 209), "The mesh made of the scans. Click to look at it."),
               "model": ("Model", (236, 190, 120), "The CAD model. Click to look at it.")}

    def keep_result(self, kind, V, F, colors=None):
        """The mesh ("mesh") or the CAD model ("model") just put on show gets a thumbnail under the scans', so the
        view can go back and forth between the scans, the mesh and the model. `V` as for `_shown` (not GL)."""
        label, tint, tip = self.RESULTS[kind]
        V, F = np.asarray(V, float), np.asarray(F)
        G = np.asarray(self._to_gl(V), float)
        i = np.linspace(0, len(G) - 1, min(len(G), 200_000)).astype(int) if len(G) else np.zeros(0, int)
        if colors is not None:
            col = np.asarray(colors, float)[i, :3] / 255.0
        else:                                           # plain: lighter towards the top, so the shape reads
            z = G[i, 2] if len(i) else np.zeros(0)
            col = np.outer(0.55 + 0.45 * (z - z.min()) / max(float(np.ptp(z)), 1e-6) if len(z) else z, np.array(tint) / 255.0)
        image = lap_thumb(G[i], col, number=label)
        if kind in self.results:
            self.results[kind]["btn"].setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
            self.results[kind].update(V=V, F=F, colors=colors)
        else:
            btn = self.thumb_button(image, tip)
            btn.clicked.connect(lambda _=False, k=kind: self.show_result(k))
            self.results[kind] = {"V": V, "F": F, "colors": colors, "btn": btn}
        if kind == "model":                             # its miss colours can be switched off, to see it clean
            if "miss_btn" not in self.results[kind]:
                self.results[kind]["miss_btn"] = self.miss_switch(self.results[kind]["btn"])
            sw = self.results[kind]["miss_btn"]
            sw.setChecked(self.miss_shown)
            sw.setVisible(colors is not None)
        self.stack_thumbs()
        self.mark_result(kind)

    def drop_result(self, kind):
        r = self.results.pop(kind, None)
        if r is not None:
            r["btn"].hide(); r["btn"].setParent(None); r["btn"].deleteLater()
            if self._result_shown == kind:
                self._result_shown = None
            self.stack_thumbs()

    def mark_result(self, kind):
        self._result_shown = kind
        for k, r in self.results.items():
            r["btn"].setChecked(k == kind and self._lap_shown is None)

    def show_result(self, kind):
        """A click on the mesh's or the model's thumbnail puts it on show."""
        r = self.results[kind]
        if self.source is not None:
            r["btn"].setChecked(False); return
        self.close_note()
        self.show_mesh(self._to_gl(r["V"]), r["F"], self.result_colours(kind))
        self._shown = (r["V"], r["F"])
        self.mark_result(kind)
        self.show_notes()
        self.brush(False)

    def show_lap(self, i):
        """A click on a scan's thumbnail: after STOP it shows that scan's cloud alone; a click on the one on show goes
        back to the result. While scanning the view stays on the scan under way."""
        if self.source is not None:
            self.lap_views[i]["btn"].setChecked(False)
            self.say("The scans can be looked at one by one after STOP."); return
        back = i == self._lap_shown
        self._lap_shown = None if back else i
        for k, v in enumerate(self.lap_views):
            v["btn"].setChecked(k == self._lap_shown)
        self.mark_result(self._result_shown)
        if self.mesh_item is not None:
            self.mesh_item.setVisible(back)
        if back:
            self.cloud_visible(self.mesh_item is None)
            self.draw_cloud()
            G = None if self._shown is None else self._to_gl(self._shown[0])
        else:
            G = self.lap_views[i]["G"]
            self.cloud_visible(False)                       # the live cloud's settled blocks stay out of the way
            self.cloud.setData(pos=G, color=self.lap_views[i]["col"], **self.lap_views[i]["dots"])
            self.cloud.setVisible(True)
        if G is not None and len(G):
            self.view3d.opts["center"] = QtGui.QVector3D(*(float(v) for v in np.median(G, 0)))
            self.view3d.update()
        self.brush(False)
