# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os
import time

import numpy as np
from PySide6 import QtGui, QtWidgets

from scandalous.scanning.live_shade import UNLIT, lit
from scandalous.scanning.tracking import board_axes


from app.widgets.cull_scatter import CullScatter
from app.workers.mesh import MeshWorker


class Cloud:
    """The points on show while scanning, their shading, and the mesh made from them. A part of the main window
    (app.window.main.Main): `self` is the window."""

    def _to_gl(self, P):
        """World/camera points -> GL coordinates (z up). Handheld scans use the marker board as the floor."""
        if self.session is not None:
            if time.time() - self.last_board > 2.0:
                self.last_board = time.time()
                b = self.session.board()
                if b is not None:
                    c, n = b
                    self.board_xf = (c, board_axes(n, None if self.board_xf is None else self.board_xf[1][:, 0]))
            if self.board_xf is not None:
                c, B = self.board_xf
                return (P - c) @ B
        elif self._level_view:                  # the result of a series, shown as saved: already lying flat, z up
            return np.asarray(P)
        # camera frame (x right, y down, z forward) -> GL (x right, y forward, z up)
        return np.c_[P[:, 0], P[:, 2], -P[:, 1]]

    def shown_points(self):
        """The live cloud as drawn: without 'Show unconfirmed points', only points other passes have confirmed."""
        if not self.cloud_chunks:
            return np.zeros((0, 3), np.float32)
        P = np.vstack(self.cloud_chunks)
        if self.support is None or self.unconfirmed_box.isChecked():
            return P
        keep = np.concatenate([np.ones(len(C), bool) if r is None else self.support.confirmed(r)
                               for C, r in zip(self.cloud_chunks, self.cloud_rows)])
        return P[keep]

    def dots(self):
        """How the cloud's points are drawn: a handheld scan as dots the size of the cells they stand for (so they
        close up into a surface at any zoom), anything else as 2-pixel points."""
        if self.support is None:
            return {"size": 2.0, "pxMode": True}
        return {"size": 1.3 * self.support.dot, "pxMode": False}

    SETTLE_AFTER = 200        # frames whose colours are final, waiting to become a settled block
    OLD_BLOCKS = 64           # more settled blocks than this are joined two by two
    OLD_BUDGET = 150_000      # points of settled blocks drawn again at one redraw

    def old_blocks(self):
        """The settled blocks, which are the first chunks of the cloud, each with its own picture in the view. One
        that is no longer at its place (the cloud was cleared or replaced) loses its picture."""
        keep = []
        for i, b in enumerate(self._old):
            if len(keep) == i and i < len(self.cloud_chunks) and self.cloud_chunks[i] is b["P"]:
                keep.append(b)
            else:
                self.view3d.removeItem(b["item"])
        self._old = keep
        return keep

    THIN_TO = 0.7             # thinning leaves at most this share of the limit, so it is not due again at once

    def thin_cloud(self):
        """The view holds more points than it may: thin it. A handheld cloud is drawn one point to a small cell, so
        the cell grows and each larger cell keeps one point, a confirmed one when it has one: the surface thins
        evenly, and later frames are drawn to the same cell. Any other cloud loses every other point."""
        old, rows = self.cloud_chunks, self.cloud_rows
        if self.support is not None and len(rows) == len(old):
            sure = [None if r is None else self.support.confirmed(r) for r in rows]
            keeps = self.support.coarsen(old, prefer=sure)
            for _ in range(8):          # a sparse cloud loses less than half at a step: on, until there is room again
                if sum(int(k.sum()) for k in keeps) <= self.THIN_TO * self.max_points:
                    break
                again = self.support.coarsen([C[k] for C, k in zip(old, keeps)],
                                             prefer=[None if s is None else s[k] for s, k in zip(sure, keeps)])
                for k, a in zip(keeps, again):
                    k[k] = a
        else:
            keeps = [np.arange(len(C)) % 2 == 0 for C in old]
        self.cloud_chunks = [C[k] for C, k in zip(old, keeps)]
        self.cloud_shading = {id(n): [None if v[0] is None else v[0][k], v[1], v[2],
                                     v[3][k] if np.ndim(v[3]) == 2 else v[3],
                                     v[4][k] if isinstance(v[4], np.ndarray) else v[4], v[5]]
                              for o, n, k in zip(old, self.cloud_chunks, keeps) if (v := self.cloud_shading.get(id(o)))}
        for b, C in zip(self._old, self.cloud_chunks):          # the settled blocks are the first chunks
            b["P"], b["dirty"] = C, True
        if len(rows) == len(old):
            self.cloud_rows = [None if r is None else r[k] for r, k in zip(rows, keeps)]
        self.cloud_n = sum(len(C) for C in self.cloud_chunks)

    def set_cull(self, on):
        """'Hide points facing away' under View: the live cloud's far side no longer shows through its near side."""
        for item in [self.cloud] + [b["item"] for b in self._old]:
            item.set_cull(on)

    def cloud_visible(self, on):
        """Show or hide the live cloud: its recent points and its settled blocks."""
        self.cloud.setVisible(on)
        for b in self._old:
            b["item"].setVisible(on)

    def _join(self, start, end):
        """Chunks start..end-1 become one chunk, in order: points, colours, cell rows, and the scanner's place for
        every point (for lighting them again when the board frame changes). -> the new chunk."""
        chunks, rows, shading = self.cloud_chunks, self.cloud_rows, self.cloud_shading
        parts = [shading[id(C)] for C in chunks[start:end]]
        at = [np.broadcast_to(np.asarray(v[3], np.float32), (len(C), 3)) if np.ndim(v[3]) == 1 else v[3]
              for C, v in zip(chunks[start:end], parts)]
        P = np.vstack(chunks[start:end])
        norms = [v[4] if isinstance(v[4], np.ndarray) and len(v[4]) == len(C) else np.zeros((len(C), 3), np.float32)
                 for C, v in zip(chunks[start:end], parts)]
        entry = [np.vstack([v[0] for v in parts]), 3, time.time(), np.vstack(at).astype(np.float32), np.vstack(norms), 0.0]
        R = np.concatenate(rows[start:end])
        for C in chunks[start:end]:
            shading.pop(id(C), None)
        chunks[start:end], rows[start:end] = [P], [R]
        shading[id(P)] = entry
        return P

    def _final(self, i):
        C = self.cloud_chunks[i]
        v = self.cloud_shading.get(id(C))
        return v is not None and v[1] >= 3 and v[0] is not None and len(v[0]) == len(C) and self.cloud_rows[i] is not None

    def settle_cloud(self):
        """Frames whose colours are final become a settled block, so a redraw touches only the recent frames.

        Each frame arrives as its own chunk of points, with its colours, cell rows and scanner position, and a redraw
        used to work through the whole cloud five times a second: stacking every point, asking which are confirmed,
        turning them into the view's frame and handing them all to the view. On a large object that held the window
        for a quarter of a second at a million points. A chunk is lit for the last time a few seconds after it
        arrives. The oldest such chunks are joined, SETTLE_AFTER frames at a time, into a block with its own picture
        in the view, which is drawn again only when it has to be (draw_cloud). When there are many blocks they are
        joined two by two, so their number stays small on a scan of any length."""
        chunks = self.cloud_chunks
        blocks = self.old_blocks()
        if self.support is None or len(self.cloud_rows) != len(chunks) or len(chunks) - len(blocks) < self.SETTLE_AFTER:
            return
        start = end = len(blocks)
        while end < len(chunks) and self._final(end):
            end += 1
        if end - start < self.SETTLE_AFTER:
            return
        self._add_block(self._join(start, end), start)
        if len(self._old) > self.OLD_BLOCKS and all(self._final(i) for i in range(len(self._old))):
            old, self._old = self._old, []
            for k in range(0, len(old) - 1, 2):             # joined from the front: the places of the rest move up
                self.view3d.removeItem(old[k]["item"]); self.view3d.removeItem(old[k + 1]["item"])
                self._add_block(self._join(k // 2, k // 2 + 2), k // 2)
            if len(old) % 2:
                self._old.append(old[-1])

    def _add_block(self, P, at):
        item = CullScatter(pos=np.zeros((1, 3)), size=2.0, color=(0, 0, 0, 0))
        item.cull = self.cull_box.isChecked()
        item.setGLOptions("opaque")
        item.setVisible(self.cloud.visible())
        self.view3d.addItem(item)
        self._old.insert(at, {"P": P, "item": item, "dirty": True})

    def _drawn(self, chunks, rows):
        """Points, colours and normals of some chunks as drawn: without 'Show unconfirmed points', the confirmed
        ones. A point not lit yet has no normal (zeros): the view draws it whichever way it faces."""
        if not chunks:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32), np.zeros((0, 3), np.float32)
        norms = [v[4] if (v := self.cloud_shading.get(id(C))) is not None and isinstance(v[4], np.ndarray)
                 and len(v[4]) == len(C) else np.zeros((len(C), 3), np.float32) for C in chunks]
        N = norms[0] if len(norms) == 1 else np.vstack(norms)
        P = chunks[0] if len(chunks) == 1 else np.vstack(chunks)
        cols = [v[0] if (v := self.cloud_shading.get(id(C))) is not None and v[0] is not None and len(v[0]) == len(C)
                else np.tile(UNLIT, (len(C), 1)) for C in chunks]
        col = cols[0] if len(cols) == 1 else np.vstack(cols)
        if self.support is None or self.unconfirmed_box.isChecked():
            return P, col, N
        keep = np.concatenate([np.ones(len(C), bool) if r is None else self.support.confirmed(r)
                               for C, r in zip(chunks, rows)])
        return P[keep], col[keep], N[keep]

    def draw_block(self, b, i):
        P, col, N = self._drawn([b["P"]], self.cloud_rows[i:i + 1])
        if len(P):
            b["item"].setData(pos=self._to_gl(P), color=col, normal=N, **self.dots())
        else:
            b["item"].setData(pos=np.zeros((1, 3)), color=(0, 0, 0, 0))
        b["dirty"] = False

    def draw_cloud(self):
        """Draw the live cloud. The recent frames are drawn whole. A settled block is drawn again when its colours
        or the view's frame changed, and otherwise in its turn, a few blocks a redraw, because later passes still
        confirm or take away some of its points. So the work of a redraw does not grow with the scan."""
        if self._lap_shown is not None:         # one finished scan is on show: the live cloud stays out of its way
            return
        self.settle_cloud()
        blocks = self.old_blocks()
        if not self.cloud_chunks:
            self.cloud.setData(pos=np.zeros((1, 3)), color=(0, 0, 0, 0)); return
        self.light_due()
        key = (id(self.cloud_shading_frame), self.unconfirmed_box.isChecked(), self.support is None)
        if key != self._old_key:                # every block is drawn again, a few at each redraw
            self._old_key = key
            for b in blocks:
                b["dirty"] = True
        due = [(b, i) for i, b in enumerate(blocks) if b["dirty"]]
        if not due and blocks:                  # in turn
            k = self._old_turn % len(blocks)
            due = [(blocks[j], j) for j in list(range(k, len(blocks))) + list(range(k))]
        n = 0
        for b, i in due:
            if n and n + len(b["P"]) > self.OLD_BUDGET:
                break
            self.draw_block(b, i)
            n += len(b["P"])
            self._old_turn = i + 1
        rows = self.cloud_rows[len(blocks):] if len(self.cloud_rows) == len(self.cloud_chunks) else []
        P, col, N = self._drawn(self.cloud_chunks[len(blocks):], rows)
        if len(P):
            self.cloud.setData(pos=self._to_gl(P), color=col, normal=N, **self.dots())
        else:
            self.cloud.setData(pos=np.zeros((1, 3)), color=(0, 0, 0, 0))
        if not self.cloud_centered or (self.board_xf is not None and self.cloud_centered == "camera"):
            G = self._to_gl(self.shown_points())
            if len(G):
                self.reset_view(G)

    RELIGHT_TURN = 0.02       # a change in the board's axes this large (about a degree) lights the cloud again
    LIGHT_BUDGET = 250_000    # points lit in one job off the UI thread
    SHADE_AGAIN_S = 1.0       # light each chunk again once later passes have filled in around it

    SHADE_LAST_S = 8.0        # and a last time: lighting them over and over made the cloud shimmer as it was scanned

    def cloud_colors(self, wait=False):
        """Colours of the shown points of the whole cloud (see light_due for when a chunk is lit)."""
        self.light_due(wait)
        return self._drawn(self.cloud_chunks, self.cloud_rows)[1]

    def light_due(self, wait=False):
        """Light the chunks that are due: each from normals estimated against the cloud so far. A chunk is lit
        when it arrives, a second later and a last time a few seconds after that, once later sweeps have filled in
        around it (a stripe is first lit when its only neighbours are its own line); everything is relit when the
        board frame changes. The lighting is worked out
        off the UI thread and shows at a later draw: until then a new chunk is drawn plain, and a chunk being relit
        keeps its old colours. wait=True works it out here and now."""
        # The light falls in the view's frame, so the colours depend on how the board's axes lie, not on where its
        # centre is. The board is fitted again every two seconds and moves a hair each time: lighting a million
        # points again for that took every core for seconds. Only a turn that could be seen lights them again.
        axes = None if self.board_xf is None else np.asarray(self.board_xf[1], float)
        was = self.cloud_shading_frame
        if (axes is None) != (was is None) or (axes is not None and np.abs(axes - was).max() > self.RELIGHT_TURN):
            self.cloud_shading_frame = axes
            for v in self.cloud_shading.values():
                v[1] = 0
        frame = self.cloud_shading_frame
        live = {id(C) for C in self.cloud_chunks}
        self.cloud_shading = {k: v for k, v in self.cloud_shading.items() if k in live}
        now = time.time()
        todo = [C for C in self.cloud_chunks
                if (v := self.cloud_shading.setdefault(id(C), [None, 0, now, np.zeros(3), 0, 0.0]))[1] == 0
                or (v[1] == 1 and now - v[2] > self.SHADE_AGAIN_S) or (v[1] == 2 and now - v[2] > self.SHADE_LAST_S)]
        if todo and not wait:                   # new frames first, and no more at once than LIGHT_BUDGET points
            todo.sort(key=lambda C: self.cloud_shading[id(C)][0] is not None)
            n, k = 0, 0
            while k < len(todo) and (k == 0 or n + len(todo[k]) <= self.LIGHT_BUDGET):
                n += len(todo[k]); k += 1
            todo = todo[:k]
        if todo and (wait or not self._shading):    # one neighbour search for every chunk that needs light
            step = max(1, sum(len(C) for C in self.cloud_chunks) // 150_000)          # a thinned copy of the cloud, without stacking all of it
            job = (frame, [id(C) for C in todo], [self._to_gl(C) for C in todo],
                   # where the scanner stood: one place for a frame, one for each point of the settled block
                   [self._to_gl(at[None])[0] if np.ndim(at := self.cloud_shading[id(C)][3]) == 1 else self._to_gl(at)
                    for C in todo],
                   self._to_gl(np.vstack([C[::step] for C in self.cloud_chunks])))
            if wait:
                self._take_light((frame, job[1], *lit(*job[2:])))
            else:
                self._shading = True
                self._shade_pool.submit(self._light, job)

    def _light(self, job):
        """On the shading thread: light the chunks of a job and hand the colours back to the UI thread."""
        try:
            out = (job[0], job[1], *lit(*job[2:]))
        except Exception:
            out = None
        self.shaded.emit(out)

    def _take_light(self, out):
        if out is None or out[0] is not self.cloud_shading_frame:  # lit in a frame the view has since left: again
            return
        for i, col, norm in zip(out[1], out[2], out[3]):
            v = self.cloud_shading.get(i)
            if v is not None:
                v[0], v[4] = col, norm
                v[1] += 1
        for b in self._old:                     # a settled block with new colours is drawn again
            if id(b["P"]) in out[1]:
                b["dirty"] = True

    def on_shaded(self, out):
        self._shading = False
        self._take_light(out)
        if self.cloud_chunks:
            self.last_cloud_draw = time.time()
            self.draw_cloud()

    def reset_view(self, G=None):
        """Centre on the scan at the starting zoom and angle, undoing any pan. G = the cloud in GL coordinates, if known."""
        if G is None and self.cloud_chunks:
            G = self._to_gl(np.vstack(self.cloud_chunks))
        c = np.zeros(3) if G is None else np.median(G, 0)
        self.view3d.opts["center"] = QtGui.QVector3D(*c)
        if G is None or self.board_xf is not None:
            self.view3d.setCameraPosition(distance=450, elevation=35, azimuth=-60)
            self.cloud_centered = False if G is None else "board"
        else:
            self.view3d.setCameraPosition(distance=float(np.linalg.norm(c)) * 0.9, elevation=15, azimuth=-90)
            self.cloud_centered = "camera"

    def clear_cloud(self):
        self._lap_shown, self._level_view = None, False
        self.file_path = self._file_doc = self._file_notes = None      # the model goes: no file is on show
        if self.source is None:                 # not between two scans of one press of SCAN: their thumbnails go too
            self.clear_laps()
        self.cloud_chunks, self.cloud_n, self.cloud_centered = [], 0, False
        self.cloud_rows, self.support = [], None
        self._shown = None
        self._kept_laps = []
        self.close_note(); self.brush(False)
        self.notes = []; self.show_notes()
        if self.source is None or self.source.session is None:
            self.session, self.board_xf = None, None        # next handheld start begins a new scan
        if self.mesh_item is not None:
            self.view3d.removeItem(self.mesh_item); self.mesh_item = None
        self.cloud_visible(True)
        self.draw_cloud(); self.laser_info.setText("cloud cleared"); self.dist.setText(""); self.dist.setStyleSheet("")
        self.show_file()
        self.update_reset()

    def make_mesh(self, auto=False):
        if self.session is None or self.session.n_points == 0:
            self.statusBar().showMessage("Scan something in 'Laser scan (handheld, markers)' first", 5000); return
        if self.job_running(getattr(self, "mesher", None)):
            return
        if len(getattr(self, "_kept_laps", ())) > 1:    # several scans whose putting together was cancelled: again
            return self.merge_laps(self._kept_laps)
        default = self.next_base() + ".stl"
        os.makedirs(os.path.dirname(default), exist_ok=True)
        path = default if auto else QtWidgets.QFileDialog.getSaveFileName(self, "Save mesh", default, "STL (*.stl)")[0]
        if not path:
            return
        self.mesh_btn.setEnabled(False)
        self.mesher = MeshWorker(self.session, path, self.res_box.currentData())
        self.mesher.log.connect(lambda m: self.statusBar().showMessage(m))
        self.mesher.done.connect(self.on_mesh)
        self.watch(self.mesher)
        self.banner("Building the model…", "#555")
        self.say("Working out what is the object, removing stray points and building the mesh…")
        self.start_btn.setEnabled(False)
        self.mesher.start()

    def on_mesh(self, V, F, scan, msg):
        self.mesh_btn.setEnabled(True)
        self.start_btn.setEnabled(not self.series_busy())
        self.statusBar().showMessage(msg, 10000)
        self.say(msg.replace(os.path.expanduser("~"), "~"))
        self.banner("Done" if V is not None else "", "#2a7a2a" if V is not None else None)
        if V is None:
            return
        self._last_mesh = (V, F)        # store before GL transform for the bridge
        self._level_view = False
        self.show_mesh(self._to_gl(V), F, getattr(self.mesher, "vertex_colors", None))
        self.keep_result("mesh", V, F, getattr(self.mesher, "vertex_colors", None))
        self._update_bridge_snapshot()
        self.built_file(self.mesher.scan_file)
        self.offer_cad_model(scan, os.path.splitext(self.mesher.path)[0])
        self._shown = (np.asarray(V, float), np.asarray(F))
        self.say(self.agent.text() + "  " + self.PIN_HINT)
        self.update_reset()
