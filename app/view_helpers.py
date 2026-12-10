# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawing helpers: thumbnails, the brush cursor and the GL matrices for picking."""

import numpy as np
from PySide6 import QtCore, QtGui

from scandalous import pipeline as PL



def lap_thumb(G, col, w=112, h=84, number=None):
    """A small picture of one scan's cloud for its thumbnail: the points (GL coordinates, z up) in their colours, seen
    from the view's starting angle. -> QImage."""
    img = np.full((h, w, 3), (36, 32, 32), np.uint8)
    if len(G):
        az, el = np.radians(-60.0), np.radians(35.0)
        eye = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])     # towards the camera
        right = np.cross([0.0, 0.0, 1.0], eye); right /= np.linalg.norm(right)
        up = np.cross(eye, right)
        Q = np.asarray(G, float) - np.median(G, 0)
        x, y, d = Q @ right, Q @ up, Q @ eye
        k = 0.92 * min(w / max(np.ptp(x), 1e-6), h / max(np.ptp(y), 1e-6))
        px = np.clip(((x - (x.min() + x.max()) / 2) * k + w / 2).astype(int), 0, w - 1)
        py = np.clip((h / 2 - (y - (y.min() + y.max()) / 2) * k).astype(int), 0, h - 1)
        o = np.argsort(d)                                                       # the nearest point is drawn last
        img[py[o], px[o]] = (np.asarray(col, float)[o, :3] * 255).astype(np.uint8)
    q = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
    if number is not None:
        p = QtGui.QPainter(q)
        p.setPen(QtGui.QColor("white")); f = p.font(); f.setBold(True); f.setPixelSize(15); p.setFont(f)
        p.drawText(6, 18, str(number))
        p.end()
    return q


def part_view(part, most=300_000):
    """One scan of an opened file as its thumbnail and its cloud are drawn: (points lying on its own board, z up,
    colours, how the dots are drawn)."""
    P = np.asarray(part["points"], np.float32)
    i = np.linspace(0, len(P) - 1, min(len(P), most)).astype(int) if len(P) else np.zeros(0, int)
    G = np.asarray(PL.level_on_board(P[i], part.get("board", ())), np.float32)
    if len(G) > 100:                                # a few far strays would shrink the scan to a speck in its picture
        lo, hi = np.percentile(G, [1, 99], axis=0)
        pad = 0.25 * (hi - lo) + 2.0
        keep = np.all((G > lo - pad) & (G < hi + pad), axis=1)
        G, i = G[keep], i[keep]
    if "colors" in part and len(part["colors"]) == len(P):
        col = np.asarray(part["colors"], np.float32)[i, :3]
        col = col / 255.0 if col.size and col.max() > 1.0 else col
    else:
        z = G[:, 2] if len(G) else np.zeros(0, np.float32)
        col = np.outer(0.45 + 0.55 * (z - z.min()) / max(float(np.ptp(z)), 1e-6) if len(z) else z,
                       (0.62, 0.72, 0.86)).astype(np.float32)
    col = np.c_[col, np.ones(len(col), np.float32)]
    return G, col, {"size": 2.0, "pxMode": True}


def brush_cursor():
    """The pointer over a model a note can be painted on: a small paint brush, its tip where the paint goes."""
    pm = QtGui.QPixmap(32, 32)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    for colour, width in (("#101014", 7.0), ("#e8e8ec", 4.0)):                 # the handle, with a dark edge
        p.setPen(QtGui.QPen(QtGui.QColor(colour), width, QtCore.Qt.PenStyle.SolidLine, QtCore.Qt.PenCapStyle.RoundCap))
        p.drawLine(QtCore.QPointF(14.0, 17.0), QtCore.QPointF(27.0, 4.0))
    p.setPen(QtGui.QPen(QtGui.QColor("#101014"), 1.2))
    p.setBrush(QtGui.QColor("#ff40c8"))                                        # the bristles, in the paint's colour
    p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(2.0, 29.0), QtCore.QPointF(8.0, 17.5), QtCore.QPointF(14.5, 24.0)]))
    p.end()
    return QtGui.QCursor(pm, 2, 29)


def _gl_mvp(view):
    """Return the row-major (4, 4) MVP matrix for a GLViewWidget, or None on failure."""
    try:
        vp = view.getViewport()
        return np.array((view.projectionMatrix(vp, vp) * view.viewMatrix()).data(), float).reshape(4, 4).T
    except Exception:
        return None


def _gl_mvp_inv(view):
    """Return the row-major (4, 4) inverse MVP matrix for a GLViewWidget, or None on failure. Inverted in double
    precision: the far plane is a thousand times the viewing distance, which Qt's single-precision inverse loses."""
    M = _gl_mvp(view)
    try:
        return None if M is None else np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return None


def _pick_point(view, screen_x, screen_y, points):
    """Find the nearest point in *points* to a Shift+click at *(screen_x, screen_y)*.

    Returns the (3,) world-space point, or None if the inverse MVP is unavailable.
    """
    from scandalous.geometry.pick import nearest_on_ray, unproject_ray
    M = _gl_mvp_inv(view)
    if M is None:
        return None
    W, H = max(view.width(), 1), max(view.height(), 1)
    origin, direction = unproject_ray(screen_x, screen_y, W, H, M)
    idx, _ = nearest_on_ray(origin, direction, points)
    if idx < 0:
        return None
    return np.asarray(points, float)[idx]
