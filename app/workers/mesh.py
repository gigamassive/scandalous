# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that turns a finished scan into a mesh."""
import os
import time

import numpy as np
from PySide6 import QtCore

from scandalous import pipeline as PL


from app.workers.job import Cancelled, Job, MESH_STEPS, gpu_for_job
from app.workers.series_add import colour_scan


class MeshWorker(Job):
    """Cleanup + meshing off the UI thread."""
    done = QtCore.Signal(object, object, object, str)   # V, F, scan dict, message
    log = QtCore.Signal(str)
    STEPS = MESH_STEPS
    CANCELLED = (None, None, None)
    CANCEL_NOTE = "Cancelled: no mesh was built. The scan is kept: Mesh + save STL… under the gear builds it."

    def __init__(self, session, path, resolution=None):
        super().__init__()
        self.session, self.path, self.resolution = session, path, resolution
        self.scan_file = None

    def run(self):
        try:
            t0 = time.time()
            where = gpu_for_job()
            self.step("clean", self.session.n_points / 1e6)
            scan = self.session.cleaned(log=self.tell)
            if len(scan["points"]) < 1000:
                self.done.emit(None, None, scan, "Not enough points to mesh yet"); return
            size = len(scan["points"]) / 7e5            # the steps' times were measured on a scan of 700,000 points
            self.step("sort", size)
            scan, report = PL.clean(scan, log=self.tell)      # the agent decides what is object and what is stray
            self.tell(report["summary"])
            res_note = ""
            if self.resolution is None:                             # as fine as the object's size allows
                name, self.resolution = PL.auto_resolution(scan)
                res_note = f" Mesh resolution: {name}."
            base = os.path.splitext(self.path)[0]
            colors = (scan["points"], scan["colors"], scan["colored"]) if colour_scan(scan, self.session, self.tell) else None
            self.step("save", size)
            np.savez_compressed(base + "_scan.npz", **scan)     # first, so a failed mesh never loses the scan
            whole = scan
            self.step("cloud", size)
            cloud = PL.fuse_scan(scan, cell=max(self.resolution[0], 0.3), return_index=True)   # the fused cloud: one point per cell
            PL.write_cloud(base + "_cloud.ply", cloud, scan["board"])
            n_all = len(scan["points"])
            scan = PL.backed_scan(scan, cloud)                         # floating measurements stay out of the mesh too
            self.tell(f"fused {n_all:,} measurements into {len(cloud['points']):,} points "
                          f"({n_all - len(scan['points']):,} floating or unsupported left out)")
            self.tell(f"meshing {len(scan['points']):,} points on {where}…")
            self.step("mesh", size)
            V, F = PL.mesh_scan(scan, voxel=self.resolution[0], normal_radius=self.resolution[1], log=self.tell)
            self.step("write", size)
            level = PL.level_on_board(V, scan["board"])        # saved files lie flat; the 3D view keeps world coordinates
            self.vertex_colors = None
            if colors is not None:
                from scandalous.interfaces.driver import get_driver
                vc = get_driver().vertex_colors(V, *colors)
                self.vertex_colors = vc if vc is not None else None
            PL.write_stl(self.path, level, F); PL.write_ply_mesh(base + "_mesh.ply", level, F, self.vertex_colors)
            from scandalous.files import scanfile as SF
            self.scan_file = SF.save(base + SF.EXT, parts=[whole], scan=whole, mesh=(level, F, self.vertex_colors),
                                     placement=SF.placement(V, level), board=whole["board"])
            note = getattr(self.session, "board_note", "")
            self.done.emit(V, F, scan, f"Saved {len(F):,} triangles to {self.path} ({time.time() - t0:.0f} s).{res_note} "
                           + report["summary"] + (f". Note: {note}" if note else ""))
        except Cancelled:
            pass
        except Exception as e:
            self.done.emit(None, None, None, f"Meshing failed: {type(e).__name__}: {e}")
