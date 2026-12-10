# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D view and the tinted mesh item."""

from PySide6 import QtCore
import pyqtgraph.opengl as gl




class ScanView(gl.GLViewWidget):
    """3D view: left-drag or right-drag rotates, middle-drag or Shift + left-drag pans, the wheel zooms. A left click
    that is not a drag is `clicked`; the pointer moving with no button down is `hovered`; any change of the camera
    is `moved`.

    Where `paintable(x, y)` says so (on the model, when notes can be made), a left press starts a brush stroke
    instead: `painted` at the press and at each move, `stroked` at the release, and the view does not turn. The view
    is then turned by a left-drag that starts off the model, or by a right-drag anywhere."""
    moved = QtCore.Signal()
    clicked = QtCore.Signal(float, float)       # view x, y
    hovered = QtCore.Signal(float, float)
    painted = QtCore.Signal(float, float)       # view x, y under the brush
    stroked = QtCore.Signal()                   # the brush was lifted
    paintable = None                            # callable(x, y) -> bool, or None: nothing can be painted
    user_zoomed = False                         # the user zoomed or panned by hand (app.window.fit reads and clears it)

    def wheelEvent(self, ev):
        self.user_zoomed = True
        super().wheelEvent(ev)

    def update(self, *a):
        super().update(*a)
        try:
            self.moved.emit()
        except RuntimeError:                    # while the view is being built or torn down
            pass

    def mousePressEvent(self, ev):
        left = ev.button() == QtCore.Qt.MouseButton.LeftButton
        self._press = ev.position() if left else None
        plain = not (ev.modifiers() & (QtCore.Qt.KeyboardModifier.ShiftModifier | QtCore.Qt.KeyboardModifier.ControlModifier))
        self._painting = bool(left and plain and self.paintable is not None
                              and self.paintable(float(ev.position().x()), float(ev.position().y())))
        super().mousePressEvent(ev)
        if self._painting:
            self.painted.emit(float(ev.position().x()), float(ev.position().y()))

    def mouseReleaseEvent(self, ev):
        at, self._press = getattr(self, "_press", None), None
        painting, self._painting = getattr(self, "_painting", False), False
        super().mouseReleaseEvent(ev)
        if painting:
            self.stroked.emit(); return
        shift = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        if at is not None and not shift and (ev.position() - at).manhattanLength() < 5:
            self.clicked.emit(float(at.x()), float(at.y()))

    def mouseMoveEvent(self, ev):
        if ev.buttons() == QtCore.Qt.MouseButton.NoButton:
            self.hovered.emit(float(ev.position().x()), float(ev.position().y())); return
        if getattr(self, "_painting", False):
            self.painted.emit(float(ev.position().x()), float(ev.position().y())); return
        left, right, middle = (QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton,
                               QtCore.Qt.MouseButton.MiddleButton)
        shift = bool(ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        pos = ev.position()
        diff = pos - getattr(self, "mousePos", pos)
        if ev.buttons() == middle or (ev.buttons() == left and shift):
            self.mousePos = pos
            self.user_zoomed = True
            self.pan(diff.x(), diff.y(), 0, relative="view")
        elif ev.buttons() == right:             # turns the view from anywhere, also over the model
            self.mousePos = pos
            self.orbit(-diff.x(), diff.y())
        else:
            super().mouseMoveEvent(ev)


class TintMesh(gl.GLMeshItem):
    """A mesh whose vertex colours can be changed while it is on show: `recolour` sends the colours alone to the
    graphics card at the next draw. Setting the mesh data again would send its vertices, normals and triangles too,
    at every move of a brush."""
    _pending = None

    def recolour(self, colours):
        """colours: (vertices, 4) uint8."""
        self.opts["meshdata"].setVertexColors(colours)      # a later parse of the mesh data reads the same colours
        self._pending = colours
        self.update()

    def paint(self):
        if self._pending is not None and self.vertexes is not None:
            try:
                from pyqtgraph.opengl.items.GLMeshItem import DirtyFlag
                self.colors = self._pending
                self.upload_vertex_buffers(DirtyFlag.COLOR)
            except Exception:                   # another pyqtgraph: send the whole mesh again, slower but right
                self.vertexes = None
        self._pending = None
        super().paint()
