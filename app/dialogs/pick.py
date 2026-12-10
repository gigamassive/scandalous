# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dialog for picking matching points on two scans."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph.opengl as gl

from scandalous import pipeline as PL


from app.view_helpers import _pick_point
from app.widgets.scan_view import ScanView


# ---------------------------------------------------------------------------
# Point-pick merge dialog
# ---------------------------------------------------------------------------

# Cycling colours for successive pick markers
_PICK_COLORS = [
    (1.0, 0.3, 0.3, 1.0),  # red
    (0.3, 1.0, 0.3, 1.0),  # green
    (0.4, 0.6, 1.0, 1.0),  # blue
    (1.0, 1.0, 0.3, 1.0),  # yellow
    (1.0, 0.4, 1.0, 1.0),  # magenta
    (0.3, 1.0, 1.0, 1.0),  # cyan
]


class PickView(ScanView):
    """ScanView that emits a ``picked`` signal on Shift+click (instead of panning)."""

    picked = QtCore.Signal(float, float)   # screen x, y

    def mousePressEvent(self, ev):
        shift = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        left = ev.button() == QtCore.Qt.MouseButton.LeftButton
        if shift and left:
            pos = ev.position()
            self.picked.emit(float(pos.x()), float(pos.y()))
        else:
            super().mousePressEvent(ev)


class PointPickDialog(QtWidgets.QDialog):
    """Pick matching points on a fixed and a moving scan to seed alignment.

    Usage::

        dlg = PointPickDialog(fixed_scan, moving_scan, parent=win)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            spec = dlg.pair_spec()   # {"fixed": (n,3), "moving": (n,3)}
    """

    MIN_PAIRS = 3

    def __init__(self, fixed_scan, moving_scan, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pick Matching Points")
        self.resize(1200, 700)

        self._fixed_pts = np.asarray(fixed_scan["points"], float)
        self._moving_pts = np.asarray(moving_scan["points"], float)
        self._fixed_scan = fixed_scan
        self._moving_scan = moving_scan

        # Picks
        self._fixed_picks = []    # list of (3,) float arrays
        self._moving_picks = []
        self._last_added_side = None   # "fixed" or "moving" – for undo tie-breaking
        # GL marker items (grouped per pick so undo can remove them cleanly)
        self._fixed_marker_groups = []    # list[list[GLItem]]
        self._moving_marker_groups = []

        # Alignment result
        self._R = None
        self._t = None
        self._overlay_item = None   # GLScatterPlotItem in fixed view showing aligned moving

        self._build_ui()
        self._populate_views()

    # --- building -----------------------------------------------------------

    def _build_ui(self):
        lay = QtWidgets.QVBoxLayout(self)

        views_row = QtWidgets.QHBoxLayout()

        self._view_fixed = PickView()
        self._view_fixed.setCameraPosition(distance=300)
        self._view_fixed.picked.connect(self._on_fixed_pick)

        self._view_moving = PickView()
        self._view_moving.setCameraPosition(distance=300)
        self._view_moving.picked.connect(self._on_moving_pick)

        for label_text, view, layout in (
            ("<b>Fixed scan</b>  (Shift+click to add a point)", self._view_fixed, QtWidgets.QVBoxLayout()),
            ("<b>Moving scan</b>  (Shift+click to add a point)", self._view_moving, QtWidgets.QVBoxLayout()),
        ):
            layout.addWidget(QtWidgets.QLabel(label_text))
            layout.addWidget(view, 1)
            views_row.addLayout(layout)

        lay.addLayout(views_row, 1)

        help_lbl = QtWidgets.QLabel(
            "Shift+click on a matching feature in <b>both</b> views. "
            "Pick at least 3 pairs, then click <b>Align</b> to preview, "
            "and <b>Accept</b> to confirm."
        )
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color:#888;font-size:11px")
        lay.addWidget(help_lbl)

        self._status_lbl = QtWidgets.QLabel()
        self._status_lbl.setWordWrap(True)
        lay.addWidget(self._status_lbl)

        btn_row = QtWidgets.QHBoxLayout()
        self._undo_btn = QtWidgets.QPushButton("Undo last pick")
        self._undo_btn.clicked.connect(self._undo)
        self._align_btn = QtWidgets.QPushButton("Align")
        self._align_btn.clicked.connect(self._align)
        self._accept_btn = QtWidgets.QPushButton("Accept")
        self._accept_btn.clicked.connect(self.accept)
        self._cancel_btn = QtWidgets.QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        for b in (self._undo_btn, self._align_btn, self._accept_btn, self._cancel_btn):
            btn_row.addWidget(b)
        lay.addLayout(btn_row)

        self._refresh_ui()

    def _populate_views(self):
        """Add point-cloud scatter items and grids to both views."""
        for view, pts in ((self._view_fixed, self._fixed_pts), (self._view_moving, self._moving_pts)):
            try:
                cloud = gl.GLScatterPlotItem(pos=pts.astype(np.float32), size=1.5,
                                             color=(0.5, 0.7, 1.0, 1.0))
                view.addItem(cloud)
                grid = gl.GLGridItem()
                grid.setSize(400, 400)
                grid.setSpacing(20, 20)
                view.addItem(grid)
            except Exception:
                pass
            if len(pts):
                c = pts.mean(0)
                view.opts["center"] = QtGui.QVector3D(float(c[0]), float(c[1]), float(c[2]))

    # --- internal state helpers ---------------------------------------------

    def _refresh_ui(self):
        """Update status label and button enabled states from current pick state."""
        nf = len(self._fixed_picks)
        nm = len(self._moving_picks)
        n = min(nf, nm)
        need = max(0, self.MIN_PAIRS - n)
        parts = [f"Fixed: {nf}  Moving: {nm}"]
        if need > 0:
            parts.append(f"— need {need} more pair(s) on <i>each</i> side")
        elif self._R is None:
            parts.append(f"— {n} pair(s) ready. Click <b>Align</b> to preview.")
        else:
            parts.append("— aligned. Click <b>Accept</b> to merge, or pick more pairs and re-align.")
        self._status_lbl.setText(" ".join(parts))

        has_picks = nf + nm > 0
        self._undo_btn.setEnabled(has_picks)
        self._align_btn.setEnabled(n >= self.MIN_PAIRS)
        self._accept_btn.setEnabled(self._R is not None)

    def _add_marker(self, view, picks_list, marker_groups, pt):
        """Append *pt* to *picks_list* and draw a numbered marker in *view*."""
        picks_list.append(np.asarray(pt, float))
        idx = len(picks_list)                     # 1-based number for this pick
        color = _PICK_COLORS[(idx - 1) % len(_PICK_COLORS)]
        items = []
        try:
            dot = gl.GLScatterPlotItem(pos=np.array([pt], dtype=np.float32), size=12, color=color)
            view.addItem(dot)
            items.append(dot)
            try:
                txt = gl.GLTextItem(pos=np.array(pt, dtype=np.float32), text=str(idx), color=color)
                view.addItem(txt)
                items.append(txt)
            except Exception:   # GLTextItem not available or failed
                pass
        except Exception:   # GL not available in headless environment
            pass
        marker_groups.append(items)
        self._R = None      # any new pick invalidates a previous alignment

    def _remove_marker(self, view, picks_list, marker_groups):
        """Remove the last pick and its marker items from *view*."""
        if not picks_list:
            return
        picks_list.pop()
        if marker_groups:
            for item in marker_groups.pop():
                try:
                    view.removeItem(item)
                except Exception:
                    pass

    # --- slots (called by PickView.picked or directly in tests) -------------

    def _add_fixed_pick(self, pt):
        """Add a known world-space point to the fixed picks list."""
        self._add_marker(self._view_fixed, self._fixed_picks, self._fixed_marker_groups, pt)
        self._last_added_side = "fixed"
        self._refresh_ui()

    def _add_moving_pick(self, pt):
        """Add a known world-space point to the moving picks list."""
        self._add_marker(self._view_moving, self._moving_picks, self._moving_marker_groups, pt)
        self._last_added_side = "moving"
        self._refresh_ui()

    def _on_fixed_pick(self, sx, sy):
        pt = _pick_point(self._view_fixed, sx, sy, self._fixed_pts)
        if pt is not None:
            self._add_fixed_pick(pt)
        else:
            self._status_lbl.setText("Pick failed: 3-D ray could not be computed (GL context not ready).")

    def _on_moving_pick(self, sx, sy):
        pt = _pick_point(self._view_moving, sx, sy, self._moving_pts)
        if pt is not None:
            self._add_moving_pick(pt)
        else:
            self._status_lbl.setText("Pick failed: 3-D ray could not be computed (GL context not ready).")

    def _undo(self):
        """Remove the most recently added pick.

        When one list is longer than the other the longer list is shortened.
        When both are equal the last-added side is removed (tracked via
        ``_last_added_side``); "fixed" is the fallback when no side has been
        recorded yet.
        """
        nf, nm = len(self._fixed_picks), len(self._moving_picks)
        if nf == 0 and nm == 0:
            return
        if nf > nm:
            self._remove_marker(self._view_fixed, self._fixed_picks, self._fixed_marker_groups)
        elif nm > nf:
            self._remove_marker(self._view_moving, self._moving_picks, self._moving_marker_groups)
        elif self._last_added_side == "moving" and nm > 0:
            self._remove_marker(self._view_moving, self._moving_picks, self._moving_marker_groups)
        elif nf > 0:
            self._remove_marker(self._view_fixed, self._fixed_picks, self._fixed_marker_groups)
        self._R = None
        self._refresh_ui()

    def _align(self):
        """Run align_from_pairs + ICP and show an overlay of the aligned moving cloud."""
        n = min(len(self._fixed_picks), len(self._moving_picks))
        if n < self.MIN_PAIRS:
            return
        fp = np.array(self._fixed_picks[:n])
        mp = np.array(self._moving_picks[:n])
        try:
            R, t = PL.align_from_pairs(fp, mp)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Alignment failed", str(exc))
            return
        # Refine with ICP using the full clouds
        fixed_origins = np.asarray(self._fixed_scan.get("origins", self._fixed_pts), float)
        moving_origins = np.asarray(self._moving_scan.get("origins", self._moving_pts), float)
        R, t = PL.refine_pairs_icp(
            (self._moving_pts, moving_origins),
            (self._fixed_pts, fixed_origins),
            R, t,
        )
        self._R, self._t = R, t

        # Show overlay of aligned moving cloud on the fixed view (best-effort: may be a no-op
        # in offscreen/headless environments where the GL context is not fully initialised)
        try:
            aligned = (self._moving_pts @ R.T + t).astype(np.float32)
            if self._overlay_item is not None:
                self._view_fixed.removeItem(self._overlay_item)
                self._overlay_item = None
            self._overlay_item = gl.GLScatterPlotItem(pos=aligned, size=1.5,
                                                       color=(1.0, 0.6, 0.2, 0.8))
            self._view_fixed.addItem(self._overlay_item)
        except Exception:
            pass
        self._refresh_ui()

    # --- public API ---------------------------------------------------------

    def pair_spec(self):
        """Return the pair-spec dict for the merge stage (scandalous.pipeline.merge_scans), or ``None``."""
        if self._R is None:
            return None
        n = min(len(self._fixed_picks), len(self._moving_picks))
        return {
            "fixed": np.array(self._fixed_picks[:n]),
            "moving": np.array(self._moving_picks[:n]),
        }
