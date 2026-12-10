# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The notes drawn over the 3D view: leaders, balloons and the card."""

from PySide6 import QtCore, QtGui, QtWidgets




class Leaders(QtWidgets.QWidget):
    """The thin lines from each note's balloon to its dot on the model. Drawn over the view; clicks pass through."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.lines = []                                   # (dot x, dot y, balloon x, balloon y, colour)

    def paintEvent(self, e):
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.Antialiasing)
        for x0, y0, x1, y1, col in self.lines:
            p.setPen(QtGui.QPen(QtGui.QColor(col), 1.5)); p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))
            p.setPen(QtGui.QPen(QtGui.QColor("white"), 1)); p.setBrush(QtGui.QColor(col))
            p.drawEllipse(QtCore.QPointF(x0, y0), 4, 4)


class Balloon(QtWidgets.QPushButton):
    """A note on the model: a numbered circle. Blue = the user's, amber '?' = the agent asks, green ring = the
    agent has taken it into the model."""
    D = 30
    BLUE, AMBER, GREEN = "#2f6fd0", "#d08a1f", "#3fbf5f"

    def __init__(self, parent, note):
        super().__init__(parent)
        self.setFixedSize(self.D, self.D); self.setCursor(QtCore.Qt.PointingHandCursor)
        self.show_note(note)

    @classmethod
    def colour(cls, note):
        return cls.AMBER if note.kind == "question" and not note.said() else cls.BLUE

    def show_note(self, note):
        asks = note.kind == "question" and not note.said()
        self.setText("?" if asks else str(note.id))
        self.setToolTip(note.text if asks else note.said())
        self.setStyleSheet("QPushButton{background:%s;color:white;font-weight:bold;font-size:13px;border-radius:%dpx;"
                           "border:%s}" % (self.colour(note), self.D // 2,
                                           "3px solid " + self.GREEN if note.used else "1px solid white"))


class NoteCard(QtWidgets.QFrame):
    """The one open note: its words, or the agent's question and where to answer it. Enter saves, Escape closes."""
    saved = QtCore.Signal(str)
    removed = QtCore.Signal()
    closed = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedWidth(280)
        self.setStyleSheet(
            "NoteCard{background:rgba(32,32,36,245);border-radius:10px;border:1px solid #55555e}"
            "QLabel{color:#e6e6e6;background:transparent}"
            "QPlainTextEdit{background:#17171a;color:#f0f0f0;border:1px solid #55555e;border-radius:6px;padding:4px}"
            "QPushButton{font-weight:bold;padding:6px 12px;border-radius:8px;background:#1f5fa8;color:white;border:none}"
            "QPushButton#remove{background:#3a3a42}")
        lay = QtWidgets.QVBoxLayout(self)
        self.head = QtWidgets.QLabel(""); self.head.setStyleSheet("font-size:11px;font-weight:bold;color:#9aa")
        self.ask = QtWidgets.QLabel(""); self.ask.setWordWrap(True)
        self.box = QtWidgets.QPlainTextEdit(); self.box.setFixedHeight(64); self.box.installEventFilter(self)
        self.save_btn = QtWidgets.QPushButton("Save"); self.save_btn.clicked.connect(self.save)
        self.remove_btn = QtWidgets.QPushButton("Remove"); self.remove_btn.setObjectName("remove")
        self.remove_btn.clicked.connect(self.removed.emit)
        row = QtWidgets.QHBoxLayout(); row.addWidget(self.remove_btn); row.addStretch(1); row.addWidget(self.save_btn)
        for w in (self.head, self.ask, self.box):
            lay.addWidget(w)
        lay.addLayout(row)
        self.setVisible(False)

    def open(self, note):
        asks = note.kind == "question"
        self.head.setText(("THE AGENT ASKS" if asks else "YOUR NOTE") + ("  ·  in the model" if note.used else ""))
        self.ask.setText(note.text if asks else ""); self.ask.setVisible(asks)
        self.box.setPlainText(note.said())
        self.box.setPlaceholderText("Type your answer…" if asks else "Say what this is, in your own words…")
        self.save_btn.setText("Answer" if asks else "Save")
        self.remove_btn.setVisible(not asks)
        self.adjustSize(); self.setVisible(True); self.raise_(); self.box.setFocus()

    def save(self):
        self.saved.emit(self.box.toPlainText().strip())

    def eventFilter(self, obj, ev):
        if obj is self.box and ev.type() == QtCore.QEvent.KeyPress:
            if ev.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and not ev.modifiers() & QtCore.Qt.ShiftModifier:
                self.save(); return True
            if ev.key() == QtCore.Qt.Key_Escape:
                self.closed.emit(); return True
        return super().eventFilter(obj, ev)
