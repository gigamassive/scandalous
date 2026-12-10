# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The card that names the file on show, and its icons."""
import os

from PySide6 import QtCore, QtGui, QtWidgets




def line_icon(kind, colour="#dcdce2", px=18):
    """A small drawn icon for the file card: "open" (a folder), "save" (a disk) or "options" (a gear)."""
    pm = QtGui.QPixmap(px * 2, px * 2); pm.setDevicePixelRatio(2); pm.fill(QtCore.Qt.transparent)
    q = QtGui.QPainter(pm); q.setRenderHint(QtGui.QPainter.Antialiasing)
    q.scale(px / 18, px / 18)
    col = QtGui.QColor(colour)
    q.setPen(QtGui.QPen(col, 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)); q.setBrush(QtCore.Qt.NoBrush)
    P = QtCore.QPointF
    if kind == "open":
        q.drawPolyline([P(2.5, 14.5), P(2.5, 3.5), P(7, 3.5), P(8.5, 5.5), P(14.5, 5.5), P(14.5, 8)])
        q.drawPolygon([P(2.5, 14.5), P(5, 8), P(16.5, 8), P(14, 14.5)])
    elif kind == "save":
        q.drawPolygon([P(2.5, 2.5), P(12.5, 2.5), P(15.5, 5.5), P(15.5, 15.5), P(2.5, 15.5)])
        q.drawPolyline([P(5.5, 2.5), P(5.5, 6.5), P(11.5, 6.5), P(11.5, 2.5)])
        q.drawRect(QtCore.QRectF(5.5, 10, 7, 5.5))
    else:
        q.translate(9, 9)
        q.drawEllipse(P(0, 0), 2.4, 2.4)
        q.drawEllipse(P(0, 0), 5.2, 5.2)
        q.setPen(QtGui.QPen(col, 2.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap))
        for i in range(8):
            q.drawLine(P(0, 5.6), P(0, 7.2)); q.rotate(45)
    q.end()
    return QtGui.QIcon(pm)


class FileCard(QtWidgets.QFrame):
    """Where the scan is kept: the first thing in the window, top left. It names the scan file that is open, or
    where the next scan will be saved; the three icons beside the name open another, choose the place, and show the
    options."""
    open_clicked = QtCore.Signal()
    save_clicked = QtCore.Signal()
    WIDTH = 320

    def __init__(self, parent, options_btn=None):
        super().__init__(parent)
        self.setFixedWidth(self.WIDTH)
        self.setStyleSheet(
            "FileCard{background:rgba(32,32,36,235);border-radius:10px}"
            "QLabel{color:#e6e6e6;background:transparent}"
            "QToolButton{padding:5px;border-radius:7px;background:transparent;border:none}"
            "QToolButton:hover{background:#4a4a55}QToolButton:checked{background:#2f6fde}")
        self.head = QtWidgets.QLabel(""); self.head.setStyleSheet("font-size:10px;font-weight:bold;color:#9aa")
        self.name = QtWidgets.QLabel(""); self.name.setStyleSheet("font-size:13px;font-weight:bold")
        self.where = QtWidgets.QLabel(""); self.where.setStyleSheet("font-size:11px;color:#aab")
        self.open_btn, self.save_btn = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        self.options_btn = options_btn or QtWidgets.QToolButton()
        self.open_btn.clicked.connect(self.open_clicked.emit); self.save_btn.clicked.connect(self.save_clicked.emit)
        self.open_btn.setToolTip("Open a saved scan file (.scandalous), or a scan saved by an older version of "
                                 "Scandalous (.hxscan, _scan.npz)")
        self.options_btn.setToolTip("Options")
        icons = QtWidgets.QHBoxLayout(); icons.setSpacing(2)
        for b, kind, name in ((self.open_btn, "open", "Open"), (self.save_btn, "save", "Save as"),
                              (self.options_btn, "options", "Options")):
            b.setIcon(line_icon(kind)); b.setIconSize(QtCore.QSize(18, 18)); b.setText("")
            b.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly); b.setArrowType(QtCore.Qt.NoArrow)
            b.setAccessibleName(name); b.setCursor(QtCore.Qt.PointingHandCursor); b.setStyleSheet("")
            icons.addWidget(b)
        text = QtWidgets.QVBoxLayout(); text.setSpacing(1)
        for w in (self.head, self.name, self.where):
            text.addWidget(w)
        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(12, 8, 8, 8); lay.setSpacing(6)
        lay.addLayout(text, 1); lay.addLayout(icons)
        self.text_width = self.WIDTH - 12 - 8 - 6 - 3 * 28 - 2 * 2        # what is left of the card beside the icons

    def show_file(self, head, path, can_save_copy):
        """`path` is the scan file open, or where the next one goes."""
        home = os.path.expanduser("~")
        folder = os.path.dirname(path)
        folder = "~" + folder[len(home):] if folder.startswith(home) else folder
        w = self.text_width
        self.head.setText(self.head.fontMetrics().elidedText(head, QtCore.Qt.ElideRight, w))
        self.head.setToolTip(head)
        self.name.setText(self.name.fontMetrics().elidedText(os.path.basename(path), QtCore.Qt.ElideMiddle, w))
        self.where.setText(self.where.fontMetrics().elidedText("in " + folder, QtCore.Qt.ElideMiddle, w))
        for lab in (self.name, self.where):
            lab.setToolTip(path)
        self.save_btn.setToolTip("Save this scan under another name or in another place" if can_save_copy else
                                 "Choose where the next scan is saved, and its name")
        self.adjustSize()
