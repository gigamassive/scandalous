# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The main window: it builds the interface and wires the parts together."""
import threading
import time

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph.opengl as gl

from scandalous.scanning import brightness as BRIGHTNESS
from scandalous import paths
from scandalous.interfaces.driver import get_driver
from scandalous.agent.bridge import default_socket_path
from scandalous.scanning.scan import RESOLUTIONS

import cv2

import scandalous.interfaces.modeller  # noqa: F401    the modeller extension point: how a scan becomes a CAD model
import scandalous.interfaces.exporter  # noqa: F401    the exporter extension point: how a model result becomes a file

from app.bridge_server import BridgeServer
from app.view_helpers import brush_cursor
from app.widgets.axis_mark import AxisMark
from app.widgets.bench import Bench, Pips
from app.widgets.cull_scatter import CullScatter
from app.widgets.file_card import FileCard
from app.widgets.image import ImageView
from app.widgets.notes import Leaders, NoteCard
from app.widgets.scan_view import ScanView
from app.widgets.section import Section, caption
from app.window.cloud import Cloud
from app.window.components import Components
from app.window.files import Files
from app.window.fit import Fit
from app.window.model import Model
from app.window.notes import Notes
from app.window.output import Output
from app.window.scanning import Scanning
from app.window.thumbs import Thumbs
from app.window.series import Series


class Main(Fit, Scanning, Thumbs, Notes, Cloud, Model, Files, Series, Components, Output, QtWidgets.QMainWindow):
    BAYER = [("BG", cv2.COLOR_BayerBG2RGB), ("GB", cv2.COLOR_BayerGB2RGB),
             ("RG", cv2.COLOR_BayerRG2RGB), ("GR", cv2.COLOR_BayerGR2RGB)]

    READY = "Put the object on the marker board (or stick markers around it) and press SCAN."

    shaded = QtCore.Signal(object)      # the live cloud's lighting, from its thread: (frame, chunk ids, colours) | None

    @staticmethod
    def _presets():
        """The scan modes of the chosen driver, from the registry (the built-in fake driver when no plugin is
        installed)."""
        return get_driver().modes()

    def __init__(self, replay=None, bridge_path=None):
        super().__init__()
        self.setWindowTitle("Scandalous")
        self.resize(1400, 900)
        self.replay_path, self.source, self.bayer = replay, None, 1     # GB: the HX colour sensor's pattern
        self.n, self.t0, self.mono, self.color = 0, time.time(), None, None
        # Bridge state
        self._last_scan = None        # last cleaned scan dict (for bridge publishing)
        self._last_mesh = None        # (V, F) of the last mesh, pre-GL-transform

        # --- left panel
        self.src_box = QtWidgets.QComboBox(); self.src_box.addItems(["Scanner", "Replay file"])
        if replay:
            self.src_box.setCurrentIndex(1)
        self.mode_box = QtWidgets.QComboBox()
        # The modes the connected driver supports, in the registry's display order: a mode a plugin registers and the
        # driver supports shows up here with no edit to this app.
        from scandalous import ext
        self._fill_mode_box(ext.load_settings().get("scan_mode", "handheld"))
        self.setup_box = QtWidgets.QComboBox()
        self.setup_box.addItem("On the marker board (found by itself)", True)
        self.setup_box.addItem("In place (markers on the object)", False)
        self.setup_box.setToolTip("On the board: the board is cut away and the saved mesh gets a flat base.\n"
                                  "In place: nothing is cut and the saved mesh is an open surface.")
        self.setup_box.currentIndexChanged.connect(self.on_setup_changed)
        self.start_btn = QtWidgets.QPushButton("SCAN"); self.start_btn.clicked.connect(self.toggle)
        self.start_btn.setMinimumHeight(72)
        self.start_btn.setStyleSheet("font-size:26px;font-weight:bold")
        self.agent = QtWidgets.QLabel(self.READY); self.agent.setWordWrap(True)   # what the app is doing, in words
        self.agent.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.scan_dir, self.record_dir = paths.SCANS, paths.AUTO_RECORDINGS
        self._closing = False
        self.laps, self._lap_recordings = [], []     # the scans before this one in the same press of SCAN
        self.color_btn = QtWidgets.QPushButton("Colour pass"); self.color_btn.setCheckable(True); self.color_btn.setEnabled(False)
        self.color_btn.setToolTip("After the laser scan: lasers off, white LEDs on. Sweep the object again so the saved "
                                  "mesh gets its colors. Click again to go back to laser scanning.")
        self.color_btn.toggled.connect(self.toggle_color_pass)
        self.snap_btn = QtWidgets.QPushButton("Save the camera pictures…"); self.snap_btn.clicked.connect(self.snapshot)
        self.rec_btn = QtWidgets.QPushButton("Keep the raw recording"); self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip("Every live scan is recorded and only the newest few recordings are kept.\n"
                                "Checked: this one is written to the capture folder and never removed.")
        self.rec_btn.toggled.connect(self.record)
        self.bayer_btn = QtWidgets.QPushButton("Colour pattern: GB"); self.bayer_btn.clicked.connect(self.next_bayer)
        self.clear_btn = QtWidgets.QPushButton("Clear the view"); self.clear_btn.clicked.connect(self.clear_cloud)
        self.follow_box = QtWidgets.QCheckBox("3D view follows scanner"); self.follow_box.setChecked(True)
        self.unconfirmed_box = QtWidgets.QCheckBox("Show unconfirmed points")
        self.unconfirmed_box.setToolTip("Off: a point appears once 3 separate passes have hit the same spot, and goes again if "
                                        "the scanner keeps looking through it at a surface behind. That hides stray laser "
                                        "lines. Display only: the saved scan is cleaned the same way either way.")
        self.unconfirmed_box.toggled.connect(lambda _: self.draw_cloud())
        self.cull_box = QtWidgets.QCheckBox("Hide points facing away"); self.cull_box.setChecked(True)
        self.cull_box.setToolTip("On: while scanning, a point on the far side of the part is not drawn through the near "
                                 "side. Turn the view and it shows again. Display only.")
        self.cull_box.toggled.connect(lambda on: self.set_cull(on))
        self.last_follow = 0.0
        self.reset_view_btn = QtWidgets.QPushButton("Reset view"); self.reset_view_btn.clicked.connect(lambda: self.reset_view())
        self.view_help = QtWidgets.QLabel("Drag: rotate. Right-drag or Shift + drag: pan. Wheel: zoom.")
        self.view_help.setWordWrap(True); self.view_help.setStyleSheet("color:#777;font-size:11px")
        self.ply_btn = QtWidgets.QPushButton("Export PLY…"); self.ply_btn.clicked.connect(self.export_ply)
        self.cad_btn = QtWidgets.QPushButton("Export CAD…"); self.cad_btn.clicked.connect(self.export_cad)
        self.cad_btn.setToolTip("Fit exact CAD surfaces (planes, cylinders, cones, spheres) to the current mesh,\n"
                                "build a STEP solid and write NAME.step, NAME_cad.json and NAME_cad.stl")
        self.claude_btn = QtWidgets.QPushButton("Clean up with AI…")
        self.claude_btn.clicked.connect(self.cleanup_with_claude)
        self.undo_ai_btn = QtWidgets.QPushButton("Undo AI cleanup")
        self.undo_ai_btn.setEnabled(False)
        self.undo_ai_btn.clicked.connect(self.undo_ai_cleanup)
        self.mesh_btn = QtWidgets.QPushButton("Mesh + save STL…"); self.mesh_btn.clicked.connect(lambda: self.make_mesh())
        self.res_box = QtWidgets.QComboBox()
        self.res_box.addItem("Mesh resolution: automatic", None)
        self.res_box.setToolTip("Automatic: from the object's size")
        for name, value in RESOLUTIONS.items():
            self.res_box.addItem(f"Mesh resolution: {name}", value)
        self.series, self.series_dir, self.series_path, self.series_worker = [], None, None, None
        self.series_picks, self.series_cache, self.series_fits = [], {}, None
        self._series_pair_spec = None    # pair-spec from the last PointPickDialog (or None)
        self.series_info = QtWidgets.QLabel("Scan the object, add it, reposition it, then scan and add it again.")
        self.series_info.setWordWrap(True); self.series_info.setStyleSheet("color:#777;font-size:11px")
        self.series_add_btn = QtWidgets.QPushButton("Add scan to series"); self.series_add_btn.clicked.connect(self.add_to_series)
        self.series_add_saved_btn = QtWidgets.QPushButton("Add saved scans to series…"); self.series_add_saved_btn.clicked.connect(self.add_saved_scans_to_series)
        self.series_pick_btn = QtWidgets.QPushButton("Pick points to align…")
        self.series_pick_btn.setToolTip("Open a side-by-side dialog to Shift+click matching points on the last two scans; "
                                        "the picks seed the alignment instead of the full rotation search.")
        self.series_pick_btn.clicked.connect(self.open_pick_dialog)
        self.series_merge_btn = QtWidgets.QPushButton("Merge series + save STL…")
        self.series_merge_btn.clicked.connect(self.merge_series)
        self.series_next_btn = QtWidgets.QPushButton("Try next alignment"); self.series_next_btn.clicked.connect(self.next_alignment)
        self.series_clear_btn = QtWidgets.QPushButton("Clear series"); self.series_clear_btn.clicked.connect(self.clear_series)
        self.bright = QtWidgets.QComboBox()
        for level, power in BRIGHTNESS.LEVELS.items():
            self.bright.addItem(f"Laser brightness: {power}%" + ("  (default)" if level == BRIGHTNESS.DEFAULT else ""), level)
        self.bright.setCurrentIndex(self.bright.findData(BRIGHTNESS.DEFAULT))
        self.bright.currentIndexChanged.connect(lambda _: self.set_brightness(self.bright.currentData()))
        self.buttons_info = QtWidgets.QLabel("Scanner buttons: trigger = pause/resume, left/right = brightness, "
                                             "up/down = zoom, double = reset view, long = mesh + save")
        self.buttons_info.setWordWrap(True); self.buttons_info.setStyleSheet("color:#777;font-size:11px")
        self.dist = QtWidgets.QLabel(""); self.dist.setAlignment(QtCore.Qt.AlignCenter); self.dist.setWordWrap(True)
        self.dist.setStyleSheet("font-size:20px;font-weight:bold;padding:6px;border-radius:6px")
        self.laser_info = QtWidgets.QLabel(""); self.laser_info.setWordWrap(True)
        self.info = QtWidgets.QLabel("Not connected"); self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        # One button. Everything else is inferred, and stays reachable under Options while the inference earns trust.
        self.options_btn = QtWidgets.QToolButton(); self.options_btn.setText("Options"); self.options_btn.setCheckable(True)
        self.options_btn.toggled.connect(self.show_options)
        self.settings_btn = QtWidgets.QPushButton("Settings…")
        self.settings_btn.setToolTip("The AI model's key, and which plugin does each job")
        self.settings_btn.clicked.connect(self.open_settings)
        # The modeller: which way the scan becomes a CAD model (the installed modellers on the `modeller` point).
        self.modeller_box = QtWidgets.QComboBox()
        self.modeller_box.setToolTip("How the scan becomes a CAD model: the installed modellers")
        self._populate_modeller_box()
        # The exporter: which file the CAD model is written as (the installed exporters on the `exporter` point).
        self.exporter_box = QtWidgets.QComboBox()
        self.exporter_box.setToolTip("The file the CAD model is written as: the installed exporters")
        self._populate_exporter_box()
        # The CAD model: the agent describes the scan, the model is built from that, and the user corrects in words.
        self.cad_model_btn = QtWidgets.QPushButton("Model")
        self.cad_model_btn.setToolTip("The agent looks at the scan, says what the part is, and a CAD model (STEP) is built from that")
        self.cad_model_btn.clicked.connect(self.make_cad_model)
        self.cad_text = QtWidgets.QLabel(""); self.cad_text.setWordWrap(True)
        self.cad_text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.cad_box = QtWidgets.QPlainTextEdit(); self.cad_box.setFixedHeight(64)
        self.cad_box.setPlaceholderText("About the whole part, in your own words, e.g. \"the edges are chamfered\". "
                                        "For one place on it, paint that place on the model and write a note.")
        self.cad_update_btn = QtWidgets.QPushButton("Update model"); self.cad_update_btn.clicked.connect(self.update_cad_model)
        self._cad_scan = self._cad_base = self._cad_result = self._cad_model_worker = None
        self._level_view = False
        self._refresh_model_buttons()
        for w in (self.cad_model_btn, self.cad_text, self.cad_box, self.cad_update_btn):
            w.setVisible(False)
        self.color_scan_btn = QtWidgets.QPushButton("Scan colour")
        self.color_scan_btn.setToolTip("Sweep the finished scan again with the white LEDs on, so the model gets its colours")
        self.color_scan_btn.clicked.connect(self.scan_colour)
        self.color_scan_btn.setVisible(False)
        # The options, in groups named for what the user is doing, the common first. What few people need is folded
        # away under Advanced, and Settings stays in reach at the foot of the panel however far the groups scroll.
        self.sections = [
            Section("Scanning", (self.mode_box, self.setup_box, self.bright, self.color_btn)),
            Section("View", (self.follow_box, self.unconfirmed_box, self.cull_box, self.reset_view_btn, self.clear_btn, self.view_help)),
            Section("Mesh", (self.res_box, self.mesh_btn, self.claude_btn, self.undo_ai_btn, self.ply_btn)),
            Section("CAD model", (caption("How the model is made"), self.modeller_box,
                                  caption("The file it is saved as"), self.exporter_box, self.cad_btn)),
            Section("Several scans of one object", (self.series_info, self.series_add_btn, self.series_add_saved_btn,
                                                    self.series_pick_btn, self.series_merge_btn, self.series_next_btn,
                                                    self.series_clear_btn)),
            Section("Scanner", (self.info, self.laser_info, self.buttons_info)),
            Section("Advanced", (caption("Where the frames come from"), self.src_box, self.rec_btn, self.snap_btn,
                                 self.bayer_btn), folded=True)]
        self.options = QtWidgets.QWidget(); opts = QtWidgets.QVBoxLayout(self.options)
        for section in self.sections:
            opts.addWidget(section)
        opts.addStretch(1)
        self.options.setFixedWidth(260)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(self.options); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.options_panel = QtWidgets.QFrame(); self.options_panel.setObjectName("options_panel")
        self.options_panel.setStyleSheet("#options_panel{background:rgba(32,32,36,235);border-radius:10px}")
        foot = QtWidgets.QVBoxLayout(self.options_panel); foot.setContentsMargins(0, 0, 0, 8); foot.setSpacing(6)
        foot.addWidget(scroll)
        foot.addWidget(self.settings_btn, 0, QtCore.Qt.AlignHCenter)
        self.settings_btn.setFixedWidth(240)

        # --- the bench: the 3D view is the whole window; the cameras, the bar and the notes float over it
        self.views = [ImageView("Left"), ImageView("Right"), ImageView("Colour")]
        self.view3d = ScanView(); self.view3d.setCameraPosition(distance=600)
        grid = gl.GLGridItem(); grid.setSize(400, 400); grid.setSpacing(20, 20); self.view3d.addItem(grid)
        self.cloud = CullScatter(pos=np.zeros((1, 3)), size=2.0, color=(0.6, 0.8, 1, 1))
        self.cloud.setGLOptions("opaque")        # the default additive blending sums a dense scan to a white blob
        self.view3d.addItem(self.cloud)
        self._old, self._old_key, self._old_turn = [], None, 0    # settled blocks of the live cloud (app.window.cloud)
        self.mesh_item = None
        self.session, self.board_xf, self.last_board = None, None, 0.0
        self.bench = Bench(self.view3d)
        self.setCentralWidget(self.bench)
        # the frame: the whole view's edge goes green or red with the scanning distance, its words in a pill at the top
        self.frame_bars = [QtWidgets.QFrame(self.bench) for _ in range(4)]
        for b in self.frame_bars:
            b.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents); b.setVisible(False)
        self.dist.setParent(self.bench); self.dist.setWordWrap(False); self.dist.setVisible(False)
        self.dist.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.pips = Pips(self.views); self.pips.setParent(self.bench)
        self.pips.toggled.connect(self.place)
        # the bar: what can be done now, and above it the app's one line of words
        self.bar = QtWidgets.QFrame(self.bench); row = QtWidgets.QHBoxLayout(self.bar)
        row.setContentsMargins(14, 10, 14, 10); row.setSpacing(10)
        self.bar.setStyleSheet("QFrame{background:rgba(32,32,36,235);border-radius:22px}"
                               "QPushButton{font-size:17px;font-weight:bold;padding:10px 22px;border-radius:14px;"
                               "background:#3a3a42;color:white;border:none}"
                               "QPushButton:hover{background:#4a4a55}QPushButton:disabled{color:#888;background:#2c2c31}")
        self.start_btn.setMinimumHeight(0); self.start_btn.setStyleSheet("background:#1f5fa8")
        self.stop_btn = QtWidgets.QPushButton("STOP"); self.stop_btn.setStyleSheet("background:#a33")
        self.stop_btn.clicked.connect(self.stop_scan); self.stop_btn.setVisible(False)
        # RESET, left of SCAN: back to the beginning, after a warning. On while there is something to lose: a scan
        # running, scans of a series kept, or a scan or model on show.
        self.reset_btn = QtWidgets.QPushButton("RESET")
        self.reset_btn.setToolTip("Back to the beginning: a scan running is stopped and nothing of it is saved; the "
                                  "kept scans, the cloud, the model, the notes and the file on show are cleared. "
                                  "Scans already saved stay in their files.")
        self.reset_btn.clicked.connect(self.reset)
        # each scan of a series can have its own colour sweep: lasers off, white LEDs on, in the pose it was scanned in
        self.lap_colour_btn = QtWidgets.QPushButton("COLOUR"); self.lap_colour_btn.setCheckable(True)
        self.lap_colour_btn.setStyleSheet("QPushButton{background:#5a3f80}QPushButton:checked{background:#9a5fd8}")
        self.lap_colour_btn.setToolTip("Sweep this scan again with the lasers off and the white LEDs on, so it gets its "
                                       "colours. Press it again to go back to the laser. Every scan of a series can "
                                       "have its own colour sweep.")
        self.lap_colour_btn.clicked.connect(lambda on: self.color_btn.setChecked(on))
        self.lap_colour_btn.setVisible(False)
        self._colour_only, self._colour_ok = False, False
        # one small picture for each finished scan of this press of SCAN, stacked down the left of the view; after
        # STOP a click on one shows that scan's cloud, and a second click goes back to the result
        self.lap_views, self._lap_shown = [], None      # [{"G": points in GL coordinates, "col": colours, "btn": ...}]
        self.results, self._result_shown = {}, None     # "mesh" / "model" -> {"V", "F", "colors", "btn"}; the one on show
        self.lap_pips = QtWidgets.QWidget(self.bench)
        lay = QtWidgets.QVBoxLayout(self.lap_pips); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(6)
        self.lap_pips.setVisible(False)
        # CANCEL, while a job runs (meshing, putting scans together, the CAD model, an export): it stops the job
        self.cancel_btn = QtWidgets.QPushButton("CANCEL"); self.cancel_btn.setStyleSheet("background:#a33")
        self.cancel_btn.setToolTip("Stop what is being worked out. Nothing is changed and the scan is kept.")
        self.cancel_btn.clicked.connect(self.cancel_job); self.cancel_btn.setVisible(False)
        self._job, self._abandoned = None, []           # the job on show; cancelled jobs whose threads are ending
        for w in (self.reset_btn, self.start_btn, self.lap_colour_btn, self.stop_btn, self.color_scan_btn, self.cad_model_btn,
                  self.cancel_btn):
            row.addWidget(w)
        self.agent.setParent(self.bench); self.agent.setAlignment(QtCore.Qt.AlignCenter)
        # how far along a long job is: a thin bar under the app's line
        self.progress = QtWidgets.QProgressBar(self.bench); self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False); self.progress.setFixedHeight(6); self.progress.setVisible(False)
        self.progress.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.progress.setStyleSheet("QProgressBar{background:rgba(20,20,22,190);border:none;border-radius:3px}"
                                    "QProgressBar::chunk{background:#2f6fd0;border-radius:3px}")
        self._step = None                        # (from, to, seconds, started) of the job step under way
        self._progress_timer = QtCore.QTimer(self); self._progress_timer.setInterval(100)
        self._progress_timer.timeout.connect(self.show_progress)
        self.agent.setStyleSheet("color:#e6e6e6;background:rgba(20,20,22,190);border-radius:10px;padding:8px 12px;font-size:13px")
        # the notes on the model: what the agent saw and asks, and where the user answers in words
        self.cad_card = QtWidgets.QFrame(self.bench); card = QtWidgets.QVBoxLayout(self.cad_card)
        self.cad_card.setStyleSheet(
            "QFrame{background:rgba(32,32,36,235);border-radius:10px}QLabel{color:#e6e6e6;background:transparent}"
            "QPlainTextEdit{background:#17171a;color:#f0f0f0;border:1px solid #55555e;border-radius:6px;padding:4px}"
            "QPushButton{font-weight:bold;padding:8px;border-radius:8px;background:#1f5fa8;color:white;border:none}"
            "QPushButton:disabled{color:#888;background:#2c2c31}")
        for w in (self.cad_text, self.cad_box, self.cad_update_btn):
            card.addWidget(w)
        self.cad_card.setVisible(False)
        # notes pinned on the model: a balloon on a thin line to a dot on the surface; one card open at a time
        self.notes, self.balloons, self._shown, self._open_note, self._last_hover = [], {}, None, None, 0.0
        self._notes_session = None
        self.leaders = Leaders(self.bench)
        self.axis_mark = AxisMark(self.bench, self.view3d)     # x, y, z in the corner, not drawn at the origin
        # the brush: over the model the pointer is a paint brush, and what it paints is where a note applies
        self._brush, self._brushing = brush_cursor(), False
        self._stroke, self._stroke_at, self._stroke_r, self._surface = [], None, 0.0, None
        self.miss_shown = True                          # the CAD model is drawn in the colours of its miss against the scan
        self._mesh_base, self._tinted = None, 0         # the shown mesh's own vertex colours; how many are painted over
        self.note_card = NoteCard(self.bench)
        self.note_card.saved.connect(self.save_note); self.note_card.removed.connect(self.remove_note)
        self.note_card.closed.connect(self.close_note)
        self.view3d.setMouseTracking(True)
        self.view3d.clicked.connect(self.on_view_click); self.view3d.hovered.connect(self.on_view_hover)
        self.view3d.paintable = self.can_paint
        self.view3d.painted.connect(self.on_paint); self.view3d.stroked.connect(self.on_stroke)
        self.view3d.moved.connect(self.place_notes)
        # the scan file: top left, with the options' gear beside its name
        self.file_path = None           # the scan file on show (built or opened)
        self.file_next = None           # where the user said the next scan goes (None: a dated name in scan_dir)
        self._file_doc = None           # a scan opened from an older version's loose files: not in one file yet
        self._file_notes = None         # the notes as last written into the file
        self.file_card = FileCard(self.bench, self.options_btn)
        self.file_card.open_clicked.connect(lambda: self.open_file())
        self.file_card.save_clicked.connect(lambda: self.save_file_as())
        self.show_file()
        self.options_panel.setParent(self.bench); self.options_panel.setVisible(False)
        self.bench.place = self.place
        from scandalous import gpu                      # find the GPU now, off the UI thread: the first look takes a moment
        self._gpu_look = threading.Thread(target=gpu.room, daemon=True)
        self._gpu_look.start()
        self.cloud_chunks, self.cloud_n, self.cloud_centered, self.last_cloud_draw = [], 0, False, 0.0
        self.cloud_rows, self.support = [], None    # live multi-frame support of the handheld cloud (display only)
        self.cloud_shading = {}                    # id(chunk) -> [colours, passes, time added, scanner position]
        from concurrent.futures import ThreadPoolExecutor
        self._shade_pool, self._shading = ThreadPoolExecutor(1), False     # the lighting: its own thread, one job at a time
        self.shaded.connect(self.on_shaded)
        self.cloud_shading_frame = None            # the board frame the colours were lit in
        self._ai_preview_item = None               # GLScatterPlotItem for AI remove preview (red dots)
        self._ai_undo_data = None                  # previous _last_scan for undoing an AI cleanup
        self.max_points = 1_500_000
        self.cloud_total = 0                       # points ever added to the live cloud: tells a chunk's light is stale
        self.update_series()
        self.update_reset()

        # --- live bridge
        sock_path = bridge_path or default_socket_path()
        self._bridge = BridgeServer(sock_path, lambda: self.source is not None)
        self._bridge.update_received.connect(self._on_bridge_update)
        self._bridge.start()
