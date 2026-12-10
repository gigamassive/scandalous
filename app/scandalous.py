#!/usr/bin/env python3
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scandalous: native Linux application for the EinScan HX (original, type E3).

This file is the entry point (`bin/scandalous`, `python app/scandalous.py`). The application itself is the `app` package
beside it: app/source.py (the capture thread), app/workers/ (one module per background worker), app/widgets/ (one per
widget), app/dialogs/, app/view_helpers.py, app/bridge_server.py, and app/window/ (the main window: main.py builds
it, the other modules are its parts). Everything those modules define is also a name here, so code and tests that
load this file find what they found when it was one file."""
import collections  # noqa: F401
import os  # noqa: F401
import socket as _socket  # noqa: F401
import sys  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401

import numpy as np  # noqa: F401
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: F401
import pyqtgraph.opengl as gl  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scandalous.scanning.frames import FRAME_BYTES, FrameKind, split_frame, stereo_left_right  # noqa: E402,F401
from scandalous.scanning import brightness as BRIGHTNESS  # noqa: E402,F401
from scandalous.files import notes as N  # noqa: E402,F401
from scandalous import paths  # noqa: E402,F401
from scandalous.interfaces.driver import get_driver  # noqa: E402,F401    the chosen scanner driver: the app asks it, by name, for its modes
from scandalous.agent.bridge import BridgeError, default_socket_path, handle_connection  # noqa: E402,F401
from scandalous.scanning.live_shade import UNLIT, light, lit  # noqa: E402,F401
from scandalous.scanning.live_support import LiveSupport  # noqa: E402,F401
from scandalous import pipeline as PL  # noqa: E402,F401    the pipeline stages: the workers run these and name no stage module
from scandalous.interfaces import mode as MODES  # noqa: E402,F401    the scan modes: one object answers everything the app asks by name
from scandalous import settings as SETTINGS  # noqa: E402,F401
from scandalous.scanning.scan import RESOLUTIONS  # noqa: E402,F401
from scandalous.scanning.tracking import board_axes, view_angles  # noqa: E402,F401
import scandalous.interfaces.modeller  # noqa: E402,F401    the modeller extension point: how a scan becomes a CAD model
import scandalous.interfaces.exporter  # noqa: E402,F401    the exporter extension point: how a model result becomes a file

import cv2  # noqa: E402,F401

from app.bridge_server import _kind_of, BridgeServer  # noqa: E402,F401
from app.consts import HANDHELD_REPLAY_DEFAULT, IMAGE_HZ, LASER_REPLAY_DEFAULT, LIVE_GAP, REPLAY_DEFAULT  # noqa: E402,F401
from app.dialogs.cleanup import ClaudeCleanupDialog, DROPPED  # noqa: E402,F401
from app.stall import STALL_BEAT_MS, STALL_LIMIT, STALL_LOG_MOST, StallWatch, watch_window, where  # noqa: E402,F401
from app.dialogs.pick import _PICK_COLORS, PickView, PointPickDialog  # noqa: E402,F401
from app.dialogs.settings import (  # noqa: E402,F401
    apply_components, ComponentsPage, model_key_in_force, provider_page, SettingsDialog, TestProviderWorker)
from app.source import Source  # noqa: E402,F401
from app.view_helpers import _gl_mvp, _gl_mvp_inv, _pick_point, brush_cursor, lap_thumb, part_view  # noqa: E402,F401
from app.widgets.axis_mark import AxisMark  # noqa: E402,F401
from app.widgets.bench import Bench, Pips  # noqa: E402,F401
from app.widgets.cull_scatter import CullScatter, EDGE, FRAGMENT, VERTEX, shader_sources  # noqa: E402,F401
from app.widgets.file_card import FileCard, line_icon  # noqa: E402,F401
from app.widgets.section import Section, caption  # noqa: E402,F401
from app.widgets.image import ImageView, to_qimage  # noqa: E402,F401
from app.widgets.notes import Balloon, Leaders, NoteCard  # noqa: E402,F401
from app.widgets.scan_view import ScanView, TintMesh  # noqa: E402,F401
from app.window.cloud import Cloud  # noqa: E402,F401
from app.window.components import Components  # noqa: E402,F401
from app.window.files import Files  # noqa: E402,F401
from app.window.fit import Fit  # noqa: E402,F401
from app.window.main import Main  # noqa: E402,F401
from app.window.model import Model  # noqa: E402,F401
from app.window.notes import Notes  # noqa: E402,F401
from app.window.output import Output  # noqa: E402,F401
from app.window.scanning import Scanning  # noqa: E402,F401
from app.window.series import Series  # noqa: E402,F401
from app.window.thumbs import Thumbs  # noqa: E402,F401
from app.workers.cad_export import CadExportWorker  # noqa: E402,F401
from app.workers.cad_model import _count_surfaces, cad_report, CadModelWorker  # noqa: E402,F401
from app.workers.cleanup import ClaudeCleanupWorker  # noqa: E402,F401
from app.workers.job import Cancelled, gpu_for_job, gpu_warning, Job, MESH_STEPS  # noqa: E402,F401
from app.workers.mesh import MeshWorker  # noqa: E402,F401
from app.workers.series_add import colour_scan, levelled_scan, SeriesAddWorker  # noqa: E402,F401
from app.workers.series_merge import SeriesMergeWorker  # noqa: E402,F401

def limit_memory(fraction=0.25):
    """Cap the memory this process can hold. Past the cap an allocation fails inside the app (meshing reports an error)
    instead of starving the desktop, where systemd-oomd may kill the desktop shell and log the user out. The cap is on
    data, not on address space: the GPU's libraries reserve tens of GB of addresses they never fill, which under an
    address-space cap would leave the mesher too little room."""
    import resource
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    resource.setrlimit(resource.RLIMIT_DATA, (int(total * fraction), resource.getrlimit(resource.RLIMIT_DATA)[1]))


def main():
    limit_memory()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", help="a scan file (.scandalous, or .hxscan from an older version) to open")
    ap.add_argument("--replay", nargs="?", const="")
    ap.add_argument("--laser", action="store_true", help="start in 'Laser scan (static)' mode")
    ap.add_argument("--handheld", action="store_true", help="the default; kept so old command lines still work")
    args = ap.parse_args()
    from scandalous import ext, keys
    key_note = keys.load_api_key()          # before the window: it enables the agent features from the key
    ext_notes = "; ".join(n for n in (ext.broken_notes(p) for p in ext._POINTS) if n)
    # No working scanner driver (only the fake): the app still runs — it opens scan files and replays with the
    # fake driver — but it says so, so the user knows a live capture is not available.
    driver_impls = ext.list_implementations("driver")
    no_driver_note = ""
    if not any(e["name"] != "fake" and e["broken"] is None for e in driver_impls):
        no_driver_note = "no scanner driver is installed: the app runs with the fake driver (replay only)"
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    replay = args.replay
    if replay == "":
        replay = LASER_REPLAY_DEFAULT if args.laser else HANDHELD_REPLAY_DEFAULT
    w = Main(replay)
    if args.laser:
        w.mode_box.setCurrentIndex(w.mode_box.findData("laser"))
    w.show()
    if os.environ.get("SCANDALOUS_STALL_LOG", "1") != "0" and isinstance(w, QtWidgets.QWidget):        # what made the window stop answering, and for how long
        from scandalous import paths
        watch_window(w, os.path.join(paths.DATA, "ui_stalls.log"))
    if key_note:
        w.statusBar().showMessage(key_note, 15000)
    if ext_notes:
        w.statusBar().showMessage(ext_notes, 15000)
    if no_driver_note:
        w.statusBar().showMessage(no_driver_note, 15000)
    if args.replay:
        QtCore.QTimer.singleShot(200, w.toggle)
    elif args.file:
        QtCore.QTimer.singleShot(200, lambda: w.open_file(args.file))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
