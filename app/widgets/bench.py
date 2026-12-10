# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The bench line and the pips of a series."""

from PySide6 import QtCore, QtWidgets




class Bench(QtWidgets.QWidget):
    """The window: the 3D view fills it and everything else floats over it. `place` lays the floating things out."""
    def __init__(self, view):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(view)
        self.place = None

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.place:
            self.place()


class Pips(QtWidgets.QFrame):
    """The camera pictures, small in a corner: a sign that the scanner is working. A click makes them large or small."""
    SMALL, LARGE = (96, 120), (320, 400)
    toggled = QtCore.Signal()

    def __init__(self, views):
        super().__init__()
        self.views, self.large = views, False
        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(4, 4, 4, 4); lay.setSpacing(4)
        for v in views:
            v.setMinimumSize(0, 0)
            lay.addWidget(v)
        self.setStyleSheet("Pips{background:rgba(20,20,22,200);border-radius:8px}")
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("The scanner's cameras. Click to enlarge.")
        self._size()

    def _size(self):
        for v in self.views:
            v.setFixedSize(*(self.LARGE if self.large else self.SMALL))
        self.adjustSize()

    def mousePressEvent(self, e):
        self.large = not self.large
        self._size()
        self.toggled.emit()
