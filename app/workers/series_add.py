# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that adds a scan to a series, and what a scan needs before it joins one."""
import os

import numpy as np
from PySide6 import QtCore



from app.workers.job import Cancelled, Job, MESH_STEPS


class SeriesAddWorker(Job):
    """Clean the current scan and keep it on disk as one part of a series."""
    done = QtCore.Signal(object, str)
    log = QtCore.Signal(str)

    def __init__(self, session, path):
        super().__init__()
        self.session, self.path = session, path

    STEPS = (("clean", 1.0),)
    CANCELLED = (None,)
    CANCEL_NOTE = "Cancelled: the scan was not added to the series."

    def run(self):
        try:
            self.step("clean", MESH_STEPS[0][1] * self.session.n_points / 1e6)
            scan = self.session.cleaned(log=self.tell)
            self.check()
            if len(scan["points"]) < 1000:
                self.done.emit(None, "Not enough points in this scan to add it"); return
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            np.savez_compressed(self.path, **scan)
            self.done.emit(scan, f"Added {len(scan['points']):,} points to the series")
        except Cancelled:
            pass
        except Exception as e:
            self.done.emit(None, f"Could not add the scan: {type(e).__name__}: {e}")


def colour_scan(scan, session, log=lambda m: None):
    """Give a cleaned scan the colours of its session's colour pass, if it had one: scan["colors"] (RGB per point) and
    scan["colored"] (which points a colour frame saw). -> True when it was coloured."""
    if not getattr(session, "color_frames", None):
        return False
    from scandalous.scanning.scan import SCALE
    from scandalous.interfaces.driver import get_driver
    log(f"coloring from {len(session.color_frames)} color frames…")
    driver = get_driver()
    if driver.color_camera() is None:
        return False          # this driver has no colour camera: the scan is left uncoloured
    rgb, seen = driver.color_points(scan["points"], session.color_frames, session.poses, scale=SCALE)
    scan["colors"], scan["colored"] = rgb, seen
    return True


def levelled_scan(scan, board, world, level):
    """The scan moved into the frame its mesh was saved in (`world` -> `level`: the same vertices before and after
    scandalous.scanning.scan.level_on_board), with the board it lay on: what the CAD model is made from when the result of a series is
    on show. None when there was no board to lie on."""
    from scandalous.files import scanfile as SF
    if len(world) < 3:
        return None
    return SF.placed(scan, board, SF.placement(world, level))
