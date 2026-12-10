# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""

import numpy as np

from scandalous.files import notes as N


from app.view_helpers import _gl_mvp, _gl_mvp_inv
from app.widgets.notes import Balloon
from app.workers.cad_model import cad_report


class Notes:
    """Where things sit over the 3D view, the brush, and the notes pinned on the model. A part of the main window
    (app.window.main.Main): `self` is the window."""

    def show_options(self, on):
        self.options_panel.setVisible(on)
        self.place()

    FRAME = 8           # px: the coloured edge of the view

    def place(self):
        """Lay the floating things out over the 3D view."""
        W, H, t, m = self.bench.width(), self.bench.height(), self.FRAME, 16
        for b, g in zip(self.frame_bars, ((0, 0, W, t), (0, H - t, W, t), (0, 0, t, H), (W - t, 0, t, H))):
            b.setGeometry(*g); b.raise_()
        self.dist.adjustSize()
        self.pips.adjustSize()
        self.pips.move(W - self.pips.width() - m, m); self.pips.raise_()
        self.dist.move((W - self.dist.width()) // 2, 0); self.dist.raise_()         # the pill hangs from the top edge
        self.bar.adjustSize()
        self.bar.move((W - self.bar.width()) // 2, H - self.bar.height() - m - t); self.bar.raise_()
        aw = max(200, min(760, W - 4 * m))
        self.agent.setFixedWidth(aw); self.agent.adjustSize()
        self.agent.move((W - aw) // 2, self.bar.y() - self.agent.height() - 10); self.agent.raise_()
        self.progress.setGeometry(self.agent.x() + 6, self.agent.y() + self.agent.height() + 2, aw - 12, 6)
        self.progress.raise_()
        self.file_card.adjustSize(); self.file_card.move(m, m); self.file_card.raise_()
        top = m + self.file_card.height() + 8                                   # the options open below the file
        self.options_panel.setGeometry(m, top, 280, max(120, self.agent.y() - top - 8)); self.options_panel.raise_()
        self.lap_pips.adjustSize()                                              # beside the options when they are open
        self.lap_pips.move(m + (288 if not self.options_panel.isHidden() else 0), top); self.lap_pips.raise_()
        cw = 320
        ctop = m if self.pips.isHidden() else self.pips.y() + self.pips.height() + 8
        self.cad_card.setFixedWidth(cw); self.cad_card.adjustSize()
        need = self.cad_card.layout().totalHeightForWidth(cw)      # the wrapped text's real height at this width
        self.cad_card.setGeometry(W - cw - m, ctop, cw, min(max(need, self.cad_card.sizeHint().height()),
                                                            max(120, self.agent.y() - ctop - 8)))
        self.cad_card.raise_()
        self.leaders.setGeometry(0, 0, W, H)
        self.axis_mark.move(W - self.axis_mark.width() - m, H - self.axis_mark.height() - m - t); self.axis_mark.raise_()
        self.place_notes()

    # --- notes pinned on the model
    PIN_HINT = ("Paint on the model where a note applies, then write it. Click a note to read or answer it. "
                "Drag beside the model, or with the right button, to turn it; the middle button moves it.")

    BRUSH_PX = 9                    # the brush's radius on the screen: zoom in to paint finer

    def _shown_gl(self):
        """The mesh on show, in GL coordinates, and its triangles; None when there is none to pin a note on."""
        if self._shown is None:
            return None
        return self._to_gl(self._shown[0]), self._shown[1]

    def _ray(self, x, y):
        from scandalous.geometry.pick import unproject_ray
        M = _gl_mvp_inv(self.view3d)
        return None if M is None else unproject_ray(x, y, max(self.view3d.width(), 1), max(self.view3d.height(), 1), M)

    def surface(self):
        """The mesh on show prepared for the pointer and the brush (scandalous.geometry.pick.Surface, GL coordinates); one per mesh."""
        from scandalous.geometry.pick import Surface
        if self._surface is None or self._surface[0] is not self._shown[0]:
            self._surface = (self._shown[0], Surface(self._to_gl(self._shown[0]), self._shown[1]))
        return self._surface[1]

    def hit(self, x, y):
        """The point of the shown mesh under view pixel (x, y), in the scan's own frame; None off the model."""
        ray = self._ray(x, y)
        if self._shown is None or ray is None:
            return None
        h = self.surface().hit(*ray)
        if h is None:
            return None
        i, u, v = h
        a, b, c = self._shown[0][self._shown[1][i]]
        return a * (1 - u - v) + b * u + c * v

    # --- the brush: paint where a note applies
    def can_paint(self, x, y):
        """A left press at this view pixel starts a brush stroke: a model is on show and the pixel is on it."""
        return (self._cad_scan is not None and self.source is None and self._lap_shown is None
                and self.hit(x, y) is not None)

    def brush(self, on):
        """The pointer over the model is a paint brush; elsewhere it is the usual arrow."""
        if on != self._brushing:
            self._brushing = on
            self.view3d.setCursor(self._brush) if on else self.view3d.unsetCursor()

    def on_paint(self, x, y):
        """The brush is down at view pixel (x, y): paint from where it last was to here."""
        last = self._stroke_at or (x, y)
        self._stroke_at = (x, y)
        n = max(int(np.hypot(x - last[0], y - last[1]) / (0.6 * self.BRUSH_PX)), 1)
        for t in np.arange(1, n + 1) / n:
            px, py = last[0] + t * (x - last[0]), last[1] + t * (y - last[1])
            p = self.hit(px, py)
            if p is None:
                continue
            if not self._stroke_r:                                              # the brush's size on the model, in mm
                o, d = self._ray(px + self.BRUSH_PX, py)
                v = self._to_gl(p[None])[0] - o
                self._stroke_r = float(np.linalg.norm(v - (v @ d) * d))
            self._stroke.append(tuple(float(v) for v in p))
        self.show_paint()

    def on_stroke(self):
        """The brush was lifted: what it painted is where the open note applies, or a new note is opened for it."""
        pts, r = self._stroke, self._stroke_r
        self._stroke, self._stroke_at, self._stroke_r = [], None, 0.0
        if not pts:
            return self.show_paint()
        n = self._open_note
        if n is None:
            n = N.Note(N.next_id(self.notes), at=pts[len(pts) // 2])
            self.notes.append(n)
        elif n.at is None:
            n.at = pts[len(pts) // 2]
        n.region, n.r = N.thin((n.region or []) + pts, r), max(n.r, r)
        if n.said():
            n.used = False                                                      # painted further: the agent has not seen this
        self.show_notes()
        if self._open_note is None:
            self.open_note(n.id)
        self.show_paint()

    PAINT = np.array([255, 64, 200], float)     # what the brush leaves on the surface

    def show_paint(self):
        """Shade the surface where it has been painted: every note's region, the open note's and the stroke under way
        strongest. The paint is the mesh's own points in another colour, nothing drawn on top of it."""
        base = self._mesh_base
        if self.mesh_item is None or base is None or self._shown is None or len(base) != len(self._shown[0]):
            self._tinted = 0
            return
        marks = [(n.region, n.r, 0.8 if n is self._open_note else 0.5) for n in self.notes if n.region]
        marks.sort(key=lambda m: m[2])                                          # the open note's paint lies on top
        if self._stroke:
            marks.append((self._stroke, self._stroke_r or 1.0, 0.8))
        if not marks and not self._tinted:
            return                                                              # nothing painted, nothing to wipe
        col, hit = base.copy(), np.zeros(len(base), bool)
        for region, r, strength in marks:
            i = self.surface().near(self._to_gl(np.array(region, float)), r)
            col[i, :3] = ((1 - strength) * base[i, :3] + strength * self.PAINT).astype(np.uint8)
            hit[i] = True
        self._tinted = int(hit.sum())
        self.mesh_item.recolour(col)

    def place_notes(self):
        """Put each pinned note's balloon beside its dot on the model, held clear of the part, as the view turns."""
        if not self.balloons and not self.leaders.lines:
            return
        from scandalous.geometry.pick import project
        pinned = [n for n in self.notes if n.at is not None]
        M = _gl_mvp(self.view3d)
        lines = []
        if pinned and M is not None:
            W, H, r = max(self.view3d.width(), 1), max(self.view3d.height(), 1), Balloon.D // 2
            mid = np.mean(self._shown[0], 0) if self._shown is not None else np.mean([n.at for n in pinned], 0)
            xy, front = project(self._to_gl(np.array([n.at for n in pinned] + [mid], float)), M, W, H)
            for n, (x, y), ok in zip(pinned, xy, front):
                away = np.array([x, y]) - xy[-1]
                away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1 else np.array([0.6, -0.8])
                bx, by = np.clip(np.array([x, y]) + 64 * away, [r + 2, r + 2], [W - r - 2, H - r - 2])
                b = self.balloons[n.id]
                b.setVisible(bool(ok)); b.move(int(bx) - r, int(by) - r); b.raise_()
                if ok:
                    lines.append((x, y, bx, by, Balloon.colour(n)))
        self.leaders.lines = lines
        self.leaders.raise_()
        for b in self.balloons.values():
            b.raise_()
        if self._open_note is not None:
            b = self.balloons.get(self._open_note.id)
            if b is not None:                                     # the card sits beside its balloon, inside the window
                c, W, H = self.note_card, self.bench.width(), self.bench.height()
                x = b.x() + b.width() + 8 if b.x() + b.width() + 8 + c.width() < W - 8 else b.x() - c.width() - 8
                c.move(max(8, x), max(8, min(b.y(), H - c.height() - 8)))
            self.note_card.raise_()
        self.leaders.update()

    def show_notes(self):
        """Make the balloons match the notes, save the notes beside the scan, and bring the card's text up to date."""
        for i in [i for i in self.balloons if i not in {n.id for n in self.notes if n.at is not None}]:
            b = self.balloons.pop(i)
            b.hide(); b.setParent(None); b.deleteLater()               # gone now, not when Qt gets round to it
        for n in self.notes:
            if n.at is None:
                continue
            if n.id in self.balloons:
                self.balloons[n.id].show_note(n)
            else:
                b = self.balloons[n.id] = Balloon(self.bench, n)
                b.clicked.connect(lambda _=False, i=n.id: self.open_note(i))
                b.show()
        if not self.balloons:
            self.leaders.lines = []; self.leaders.update()
        if self._cad_base and any(n.said() or n.kind == "question" for n in self.notes):
            try:
                N.save(self._cad_base + "_notes.json", [n for n in self.notes if n.said() or n.kind == "question"])
            except OSError as exc:
                self.statusBar().showMessage(f"Could not save the notes: {exc}", 8000)
        self.keep_notes_in_file()
        if self._cad_result is not None:
            self.cad_text.setText(cad_report(self._cad_result, self.notes))
        self.place()
        self.show_paint()

    def on_view_click(self, x, y):
        """A click off the model closes the open note. On the model it is one dab of the brush: a new note there."""
        if self._open_note is not None:
            return self.close_note()
        if not self.can_paint(x, y):
            return
        self.on_paint(x, y)
        self.on_stroke()

    def on_view_hover(self, x, y):
        """Over the model the pointer is a paint brush: a note can be painted here."""
        if self._cad_scan is None or self._shown is None or self.source is not None:
            return self.brush(False)
        self.brush(self.hit(x, y) is not None)

    def open_note(self, note_id):
        self.close_note(keep=note_id)
        n = next((n for n in self.notes if n.id == note_id), None)
        if n is None:
            return
        self._open_note = n
        self.note_card.open(n)
        self.place_notes()
        self.show_paint()

    def close_note(self, keep=None):
        """Close the card. A note that was never given any words is dropped (but not `keep`, about to be opened)."""
        self._open_note = None
        self.note_card.setVisible(False)
        if any(n.kind == "note" and not n.said() and n.id != keep for n in self.notes):
            self.notes = [n for n in self.notes if n.kind == "question" or n.said() or n.id == keep]
            self.show_notes()
        self.show_paint()

    def save_note(self, text):
        n = self._open_note
        if n is None:
            return
        if n.kind == "question":
            n.answer = text
        else:
            n.text = text
        n.used = False                                            # changed: the agent has not seen this yet
        self.close_note()
        self.show_notes()
        if text:
            self.say("Note %d is %s. Press Model to take it into the model." % (n.id, "painted" if n.region else "pinned"))

    def remove_note(self):
        n, self._open_note = self._open_note, None
        self.note_card.setVisible(False)
        self.notes = [m for m in self.notes if m is not n]
        self.show_notes()
        self.show_paint()

    def take_answers(self, result):
        """After a model: mark the notes the agent acted on, and pin its new questions where they are about.
        A modeller that does not produce a description (e.g. surface fitting) has no notes to mark and no
        questions to pin: the description and frame keys are absent in that case."""
        desc = result.get("description")
        if desc is not None:
            used = set(desc.get("_notes_used", []))
            for n in self.notes:
                n.used = n.used or (n.id in used and bool(n.said()))
        self.notes = [n for n in self.notes if n.said()]          # unanswered questions are asked again, or dropped
        if desc is not None and result.get("frame") is not None:
            for text, at in N.questions(result, result["frame"]):
                self.notes.append(N.Note(N.next_id(self.notes), text, at, kind="question"))

    def frame(self, colour):
        """Colour the edge of the view (None: no edge)."""
        for b in self.frame_bars:
            b.setVisible(bool(colour))
            if colour:
                b.setStyleSheet(f"background:{colour}")

    PILL = ("font-size:18px;font-weight:bold;padding:6px 22px;color:white;"
            "border-bottom-left-radius:14px;border-bottom-right-radius:14px;background:%s")

    def banner(self, text, bg, frame=False):
        """The pill at the top of the view says the state in words. frame=True also colours the whole edge of the
        view: that is the distance cue while scanning, green when the distance is good and red when it is not."""
        self.dist.setText(text)
        self.dist.setVisible(bool(text and bg))
        self.dist.setStyleSheet(self.PILL % bg if bg else "")
        self.frame(bg if text and frame else None)
        self.place()

    def show_distance(self, info):
        d = info.get("distance", float("nan"))
        if not info["tracked"]:
            if self.session is not None and len(self.session.map.pts) == 0:
                txt = f"Aim at the markers ({info['markers']} of {self.session.map.MIN_SEED} seen)"
            else:
                txt = "Not tracking: show more markers" if info["markers"] < 4 else "Not tracking: return to scanned area"
            col = "#a33"
        elif d != d:
            txt, col = "Tracking", "#555"
        elif info.get("range", "ok") != "ok":
            # The light that went off is the mode's own: the laser, or the projector in the structured-light scan.
            off = self.source.mode.emitter_off.lower() if self.source is not None else "laser off"
            txt, col = f"{d:.0f} mm  {info['range']}: {off}", "#a33"            # the whole edge: green is good, red is not
            if getattr(self.source, "color_pass", False):                       # a colour pass has no laser to go off
                txt = f"{d:.0f} mm  {info['range']}"
        else:
            txt, col = f"{d:.0f} mm  good", "#2a7a2a"
        self.banner(txt, col, frame=col != "#555")
