# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One named group of the options panel."""
from PySide6 import QtCore, QtWidgets


def caption(text):
    """A small grey line: what the control under it is for, or how to use the ones above."""
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#777;font-size:11px")
    return label


class Section(QtWidgets.QWidget):
    """A group of options under its name. One that is `folded` starts closed: its name is a button that opens it, for
    the options few people need."""

    def __init__(self, title, widgets, folded=False, parent=None):
        super().__init__(parent)
        self.title = title
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        self.body = QtWidgets.QWidget()
        inner = QtWidgets.QVBoxLayout(self.body)
        inner.setContentsMargins(0, 0, 0, 0)
        for w in widgets:
            inner.addWidget(w)
        if folded:
            self.header = QtWidgets.QToolButton()
            self.header.setText(title)
            self.header.setCheckable(True)
            self.header.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            self.header.setStyleSheet("QToolButton{border:none;font-weight:bold;padding:2px 0}")
            self.header.toggled.connect(self.set_open)
            self.set_open(False)
        else:
            self.header = QtWidgets.QLabel(f"<b>{title}</b>")
        lay.addWidget(self.header)
        lay.addWidget(self.body)

    def set_open(self, on):
        self.body.setVisible(on)
        self.header.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
