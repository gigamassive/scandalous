# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera pictures in the window."""

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets




def to_qimage(a):
    a = np.ascontiguousarray(a)
    if a.ndim == 2:
        return QtGui.QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QtGui.QImage.Format_Grayscale8).copy()
    return QtGui.QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QtGui.QImage.Format_RGB888).copy()


class ImageView(QtWidgets.QLabel):
    def __init__(self, title):
        super().__init__(title)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(320, 256)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background:#111;color:#888")
        self._img = None

    ROTATE = 1          # quarter turns counter-clockwise: the HX's cameras are mounted sideways

    def show_array(self, a):
        self._img = to_qimage(np.rot90(a, self.ROTATE))       # display only; processing uses the raw images
        self._rescale()

    def resizeEvent(self, e):
        self._rescale()
        super().resizeEvent(e)

    def _rescale(self):
        if self._img is not None:
            self.setPixmap(QtGui.QPixmap.fromImage(self._img).scaled(
                self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
