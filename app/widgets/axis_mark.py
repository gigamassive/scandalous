# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The axis mark in the corner of the 3D view."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets




class AxisMark(QtWidgets.QWidget):
    """Which way x, y and z point as the view is turned: three short arrows in a corner of the view, always the same
    size and never in the way of the model. Drawn over the view; clicks pass through."""
    SIZE = 84
    COLOURS = (("x", "#e5534b"), ("y", "#3fb950"), ("z", "#4c8dff"))

    def __init__(self, parent, view):
        super().__init__(parent)
        self.view = view
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setFixedSize(self.SIZE, self.SIZE)
        view.moved.connect(self.update)

    def arrows(self):
        """[(name, colour, dx, dy, depth)]: each axis as seen now, in units of its length (dy down the screen, depth
        towards the eye), the farthest first."""
        m = self.view.viewMatrix()
        out = []
        for i, (name, colour) in enumerate(self.COLOURS):
            v = m.mapVector(QtGui.QVector3D(*np.eye(3)[i]))
            n = max(v.length(), 1e-9)
            out.append((name, colour, v.x() / n, -v.y() / n, v.z() / n))
        return sorted(out, key=lambda a: a[4])

    def paintEvent(self, e):
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.Antialiasing)
        c, r = self.SIZE / 2, self.SIZE / 2 - 14
        p.setPen(QtCore.Qt.NoPen); p.setBrush(QtGui.QColor(32, 32, 36, 150))
        p.drawEllipse(QtCore.QPointF(c, c), c - 1, c - 1)
        f = p.font(); f.setPixelSize(11); f.setBold(True); p.setFont(f)
        for name, colour, dx, dy, depth in self.arrows():
            col = QtGui.QColor(colour)
            col.setAlphaF(0.55 if depth < -0.3 else 1.0)                        # pointing away: fainter
            end = QtCore.QPointF(c + r * dx, c + r * dy)
            p.setPen(QtGui.QPen(col, 2.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap)); p.drawLine(QtCore.QPointF(c, c), end)
            p.setPen(QtCore.Qt.NoPen); p.setBrush(col); p.drawEllipse(end, 7.5, 7.5)
            p.setPen(QtGui.QColor("white"))
            p.drawText(QtCore.QRectF(end.x() - 8, end.y() - 8, 16, 16), QtCore.Qt.AlignCenter, name)
