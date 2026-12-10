# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that merges a series of scans into one."""
import os
import time

import numpy as np
from PySide6 import QtCore

from scandalous import pipeline as PL


from app.workers.job import Cancelled, Job, MESH_STEPS, gpu_for_job
from app.workers.series_add import colour_scan, levelled_scan


class SeriesMergeWorker(Job):
    """Align the scans of a series, mesh them together and save the result. `sessions` are scans straight from the
    scanner (the laps of one press of SCAN): they are cleaned first and join the series. A series of one scan is
    meshed as it stands."""
    done = QtCore.Signal(object, object, object, str)   # levelled V, F, merge result (None: one scan), message
    log = QtCore.Signal(str)
    STEPS = (("clean", MESH_STEPS[0][1]), ("align", 20.0), ("mesh", 21.0), ("write", 2.0))
    CANCELLED = (None, None, None)
    CANCEL_NOTE = "Cancelled: the scans were not put together. They are kept: Mesh + save STL… under the gear builds the model."

    def __init__(self, parts, path, resolution, picks, cache, pairs=None, sessions=()):
        super().__init__()
        self.parts, self.path, self.resolution, self.picks, self.cache = list(parts), path, resolution, picks, cache
        self.pairs = pairs   # optional list of pair-specs for align_from_pairs
        self.sessions = list(sessions)
        self.cleanups = []   # what the clean-up did to each scan, one line each
        self.cad_scan = None  # the result as a scan lying on its board, in the saved mesh's frame: for the CAD model
        self.scan_file = None  # the one file that holds all of it (scandalous.files.scanfile)

    def run(self):
        try:
            t0 = time.time()
            where = gpu_for_job()
            base = os.path.splitext(self.path)[0]
            self.step("clean", sum(x.n_points for x in self.sessions) / 1e6)
            for i, session in enumerate(self.sessions):
                self.tell(f"cleaning scan {i + 1} of {len(self.sessions)}…")
                scan = session.cleaned(log=self.tell)
                scan, report = PL.clean(scan, log=self.tell)   # as for a single scan: the agent decides what is stray
                self.cleanups.append(f"scan {i + 1}: " + report["summary"])
                colour_scan(scan, session, self.tell)   # each scan's own colour pass, taken in the same pose
                if len(scan["points"]) >= 1000:             # a lap with next to nothing in it is left out
                    self.parts.append(scan)
                    np.savez_compressed(f"{base}_part{len(self.parts):02d}_scan.npz", **scan)
            if not self.parts:
                self.done.emit(None, None, None, "Not enough points to mesh"); return
            result, level = None, "board"
            scan = self.parts[0]
            if len(self.parts) > 1:
                self.step("align", len(self.parts) - 1)
                result = PL.merge_scans(self.parts, picks=self.picks, cache=self.cache, pairs=self.pairs, log=self.tell)
                scan, level = result["scan"], "level"
            self.check()
            np.savez_compressed(base + "_scan.npz", **scan)
            if self.resolution is None:
                self.resolution = PL.auto_resolution(scan)[1]
            self.tell(f"meshing {len(scan['points']):,} points from {len(self.parts)} scan(s) on {where}…")
            self.step("mesh", len(scan["points"]) / 7e5)
            V, F = PL.mesh_scan(scan, voxel=self.resolution[0], normal_radius=self.resolution[1], log=self.tell)
            self.step("write")
            self.vertex_colors = None
            if "colors" in scan and np.any(scan["colored"]):
                from scandalous.interfaces.driver import get_driver
                vc = get_driver().vertex_colors(V, scan["points"], scan["colors"], scan["colored"])
                self.vertex_colors = vc if vc is not None else None
            world = V
            V = PL.level_on_board(V, scan[level])
            self.cad_scan = levelled_scan(scan, scan[level], world, V)
            PL.write_stl(self.path, V, F); PL.write_ply_mesh(base + "_mesh.ply", V, F, self.vertex_colors)
            from scandalous.files import scanfile as SF
            self.scan_file = SF.save(base + SF.EXT, parts=self.parts, scan=scan, mesh=(V, F, self.vertex_colors),
                                     placement=SF.placement(world, V), board=scan[level])
            self.done.emit(V, F, result, f"Saved {len(F):,} triangles from {len(self.parts)} scan(s) to {self.path} "
                           f"({time.time() - t0:.0f} s)" + "".join(". Cleanup, " + c for c in self.cleanups
                                                                 if "Nothing to clean" not in c))
        except Cancelled:
            pass
        except Exception as e:
            self.done.emit(None, None, None, f"Merge failed: {type(e).__name__}: {e}")
