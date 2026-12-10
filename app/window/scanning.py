# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""One part of the main window (see app/window/main.py)."""
import os
import time

import numpy as np
from PySide6 import QtWidgets

from scandalous.scanning.frames import FrameKind, stereo_left_right
from scandalous.scanning.live_support import LiveSupport
from scandalous import pipeline as PL
from scandalous.interfaces import mode as MODES
from scandalous.scanning.tracking import view_angles

import cv2

from app.consts import HANDHELD_REPLAY_DEFAULT, LASER_REPLAY_DEFAULT, LIVE_GAP, REPLAY_DEFAULT
from app.source import Source
from app.workers.job import gpu_warning


class Scanning:
    """Starting and stopping a scan, the laps of a scan, what the scanner sends while it runs, and the status line.
    A part of the main window (app.window.main.Main): `self` is the window."""

    # --- actions
    def lapping(self):
        """Scanning by hand with the laser: the scan button ends this scan of the object and starts the next."""
        src = self.source
        return src is not None and src.session is not None and not self._colour_only

    def toggle(self):
        """The scan button. SCAN starts; while scanning by hand it is NEXT SCAN, the lap button, and STOP has its own
        button; in the other modes it is STOP."""
        if self.source:
            return self.next_scan() if self.lapping() else self.stop_scan()
        if self._shown is not None and QtWidgets.QMessageBox.question(
                self, "New scan", "A new scan clears the model on show.\n\nIt stays in its scan file and can be opened "
                "again with the folder icon beside the file name.\n\nStart a new scan?") != QtWidgets.QMessageBox.Yes:
            return
        mode = MODES.get_mode(self.mode_box.currentData())
        handheld = mode.handheld   # marker board + world-frame points; the emitter is the laser or the projector
        replay = None
        if self.src_box.currentIndex() == 1:
            start = (HANDHELD_REPLAY_DEFAULT if (handheld and mode.emitter == "laser")
                     else LASER_REPLAY_DEFAULT if mode.emitter == "laser" else REPLAY_DEFAULT)
            replay = self.replay_path or QtWidgets.QFileDialog.getOpenFileName(
                self, "Raw frames", os.path.dirname(start), "Raw (*.raw)")[0]
            if not replay:
                return
        elif mode.emitter != "none" and not handheld:   # handheld: the emitters wait for the scanner's trigger
            if QtWidgets.QMessageBox.question(self, "Lights on",
                                              f"{mode.name}\n\n{mode.note}\n\nContinue?") != QtWidgets.QMessageBox.Yes:
                return
        if handheld:
            self.session = None                 # SCAN is always a new scan; the trigger pauses and resumes it
            self.laps = []
            self.clear_laps()
            self._colour_only = self._colour_ok = False
            self.clear_cloud()
            recon = PL.reconstruct(mode) if mode.reconstructor is not None else None
            self.session = PL.session(recon=recon, board_mode=bool(self.setup_box.currentData()))
        self._new_source(mode, replay, mode.reconstructor is not None, self.session if handheld else None)
        if handheld and not replay:              # the scanner's trigger starts the scan
            self.source.paused = True
            self.banner("Pull trigger to start", "#1f5fa8")
            warn = gpu_warning() if not self._gpu_look.is_alive() else None
            self.say(("<span style='color:#f0b040'><b>%s</b></span><br>" % warn if warn else "") +
                     "Pull the scanner's trigger and sweep slowly around the object, about 45 cm away. Pull it again "
                     "to pause. To scan the side it is lying on, press NEXT SCAN and turn it over. Press STOP when "
                     "every side has been seen.")
        elif handheld:
            self.say(f"Replaying {os.path.basename(replay)}…")
        self.n, self.t0 = 0, time.time()
        if self.rec_btn.isChecked():
            self._open_recording(self.source)
        elif handheld and not replay:
            self._open_auto_recording(self.source)
        self.source.start()
        self.start_btn.setText("NEXT SCAN" if self.lapping() else "STOP")
        self.cad_btn.setEnabled(False)
        self.color_btn.setEnabled(handheld and mode.emitter == "laser")   # the colour pass turns the lasers off; the LED scan has none
        self.update_bar()
        self.update_reset()

    def _new_source(self, mode, replay, reconstruct, session):
        self.source = Source(mode, replay, reconstruct=reconstruct, session=session)
        self.source.frame.connect(self.on_frame)
        self.source.points.connect(self.on_points)
        self.source.info.connect(self.on_info)
        self.source.error.connect(self.on_error)
        self.source.finished.connect(self.on_finished)
        self.source.button.connect(self.on_button)
        if hasattr(self.source, "trigger"):
            self.source.trigger.connect(self.on_trigger)
        self.source.note.connect(lambda m: self.statusBar().showMessage(m, 4000))
        self.source.brightness = self.bright.currentData()

    def scan_colour(self):
        """The scan is finished; sweep it once more with the white LEDs on, tracked in the same markers, so the model
        gets its colours. The lasers stay off for the whole pass. Stopping builds the model again, coloured."""
        if self.source is not None or self.session is None or not self.session.n_points:
            return
        if self.src_box.currentIndex() == 1:
            self.say("Colour needs the scanner: a replayed recording has no colour pass to add."); return
        if QtWidgets.QMessageBox.question(
                self, "Lights on", "Scan colour\n\nThe lasers stay off and the scanner's white LEDs turn on. Sweep the "
                "object again, keeping markers in view, then press STOP.\n\nContinue?") != QtWidgets.QMessageBox.Yes:
            return
        self._new_source(MODES.get_mode("handheld"), None, True, self.session)
        self._colour_only = True                  # no laser in this pass: the scan button is STOP, not NEXT SCAN
        self.source.color_pass = True             # the scanner thread turns the LEDs on once the scanner is open
        self._open_auto_recording(self.source)
        self.n, self.t0 = 0, time.time()
        self.source.start()
        self.start_btn.setText("STOP")
        self.banner("Colour: sweep the object again", "#7a4fa8")
        self.say("Sweep slowly around the object again, markers in view. Press STOP when every side has been seen.")
        self.update_bar()
        self.update_reset()

    def update_bar(self):
        """The bar holds what can be done now: SCAN; while scanning, NEXT SCAN and STOP; after a scan, colour and the
        CAD model."""
        scanning = self.source is not None
        self.stop_btn.setVisible(self.lapping())
        self.lap_colour_btn.setVisible(self.lapping() and self.source.replay is None)
        self.lap_colour_btn.setChecked(self.color_btn.isChecked())
        scanned = not scanning and self.session is not None and self.session.n_points > 0
        self.color_scan_btn.setVisible(scanned)
        self.cad_model_btn.setVisible(not scanning and self._cad_scan is not None)
        self.pips.setVisible(scanning)                  # the cameras' pictures: only while there is something in them
        self.place()

    def next_scan(self):
        """The lap button: this scan of the object is done and the next begins, in the same press of SCAN. The laser
        goes off while the object is turned over, and the trigger starts the next scan. STOP puts the scans together."""
        src = self.source
        if not self.lapping():
            return
        if self.session is None or self.session.n_points == 0:
            self.say(f"Scan {len(self.laps) + 1} has nothing in it yet: pull the trigger and sweep the object first.")
            return
        if self.color_btn.isChecked():                  # this scan's colour sweep ends with it: LEDs off, back to the laser
            self.color_btn.setChecked(False)
        self.banner(f"Scan {len(self.laps) + 2}: turn the object, then pull trigger", "#1f5fa8")
        self.dist.repaint()                             # the words first: keeping the scan takes a moment
        if src.replay is None:
            src.paused = True                           # nothing more is added from here; the lights follow
            self.device(src.set_paused, True)
        self.keep_lap()                                 # its thumbnail joins the stack on the left
        self.laps.append(self.session)
        # The next scan reads its frames as this one did: the same reconstructor when the mode keeps it, otherwise a
        # fresh one of the same mode. A session with none cannot read a frame.
        recon = (self.session.recon if src.mode.keeps_reconstructor
                 else PL.reconstruct(src.mode) if src.mode.reconstructor is not None else None)
        self.session = src.session = PL.session(recon=recon, board_mode=bool(self.setup_box.currentData()))
        if getattr(src, "auto_recording", False):       # each scan is its own recording: it replays as one scan
            self._lap_recordings.append(src.recording)  # closed when the scanner stops: a frame may still be on its way
            self._open_auto_recording(src)
        self.clear_cloud()
        self.board_xf = None
        n = len(self.laps) + 1
        self.banner(f"Scan {n}: turn the object, then pull trigger", "#1f5fa8")
        self.say(f"Scan {n - 1} is kept. Turn the object to show a side not yet seen, then pull the trigger and sweep "
                 "it. Press NEXT SCAN for another side, or STOP to put the scans together.")

    def stop(self):
        """Stop the scanner and wait for it (closing the app, or a job that needs the scan whole)."""
        if self.source:
            self.source.running = False
            self.source.wait(3000)

    def stop_scan(self):
        """STOP as the user presses it (the button, or a long hold of the trigger): the scanner is told to stop and
        the window does not wait for it. What follows a finished scan happens when the scanner has stopped."""
        src = self.source
        if src is None:
            return
        src.running = False
        self.start_btn.setEnabled(False); self.stop_btn.setEnabled(False)
        self.banner("Stopping…", "#555")
        self.dist.repaint()

    def device(self, command, *args):
        """Ask the scanner thread for a device command without waiting for the scanner to answer."""
        post = getattr(self.source, "post", None)
        post(command, *args) if post is not None else command(*args)

    # --- RESET: back to the beginning, after a warning
    def something_to_reset(self):
        """There is something to lose: a scan running, scans of a series kept, or a scan or model on show."""
        return (self.source is not None or len(self.series) > 0
                or (self.session is not None and self.session.n_points > 0) or self._shown is not None)

    def update_reset(self):
        self.reset_btn.setEnabled(self.something_to_reset())

    def reset(self):
        """RESET, left of SCAN: back to the beginning. It asks first; on Yes a scan running is stopped through the
        normal stop path (so the emitters end in safe idle) and nothing of it is meshed or saved, and the kept scans,
        the cloud, the model, the notes and the file on show are cleared. On No nothing changes. Files already written
        stay."""
        if not self.something_to_reset():
            return
        if QtWidgets.QMessageBox.question(
                self, "Reset", "This clears the scan on show. Scans already saved stay in their files. Reset?") != QtWidgets.QMessageBox.Yes:
            return
        if self.source is not None:
            # The scan on show is gone before the source stops: the normal stop path ends in safe idle, but the
            # finished-scan handler finds nothing to mesh or save.
            self.session = None
            self.laps = []
            self._shown = None
            self.stop_scan()
        self.clear_series()
        self.clear_cloud()
        self._shown = None
        self.notes = []
        self.show_notes()
        self._cad_scan = self._cad_base = self._cad_result = None
        self.file_path = None
        self.show_file()
        self.start_btn.setText("SCAN")
        self.start_btn.setEnabled(self.source is None)  # a scanner still stopping: SCAN comes back when it has
        self.color_btn.setChecked(False)
        self._colour_only = False
        self.banner("", None)
        self.say(self.READY)
        self.update_bar()
        self.update_reset()

    def on_finished(self):
        # Keep a reference until the thread has fully exited; dropping a running QThread aborts the process.
        src, self.source = self.source, None
        if src is not None:
            if src.recording:
                src.recording.close()
                src.recording = None
            src.wait()
            self._old_sources = getattr(self, "_old_sources", [])[-4:] + [src]
        for f in self._lap_recordings:
            f.close()
        self._lap_recordings = []
        self.start_btn.setText("SCAN")
        self.start_btn.setEnabled(True); self.stop_btn.setEnabled(True)
        if self.dist.text() == "Stopping…":
            self.banner("", None)
        self.cad_btn.setEnabled(True)
        self.update_bar()
        self.update_reset()
        if src is not None and getattr(src, "auto_recording", False):
            from scandalous.files.recordings import prune
            prune(self.record_dir)
        if src is not None and src.session is not None and src.session is self.session and not self._closing:
            if not self._colour_only and self.session.n_points:
                self.keep_lap()                 # the last scan's thumbnail
            scans, self.laps = [x for x in self.laps + [self.session] if x.n_points], []
            if len(scans) > 1:                  # several scans of the object: put them together, mesh and save
                self.merge_laps(scans)
            elif scans:                         # stopping is the whole instruction: clean up, mesh and save
                self.session = scans[0]
                self.make_mesh(auto=True)
            else:
                self.banner("", None)
                self.say("Nothing was scanned: the scanner never saw the object in range with markers in view. "
                         "Press SCAN to try again.")
        self.rec_btn.setChecked(False)
        self.color_btn.blockSignals(True); self.color_btn.setChecked(False); self.color_btn.blockSignals(False)
        self.color_btn.setEnabled(False)
        self._colour_only = False
        self.update_bar()
        if getattr(self, "_source_error", None):        # the scan ended on an error, not on STOP: the line keeps saying so
            if "The scanner stopped by itself" not in self.agent.text():
                self.say(self.stopped_note() + self.agent.text())
            self._source_error = None

    def on_setup_changed(self, _):
        if self.session is not None:            # takes effect when the scan is saved
            self.session.board_mode = bool(self.setup_box.currentData())

    def toggle_color_pass(self, on):
        src = self.source
        if src is None or src.session is None:
            self.color_btn.blockSignals(True); self.color_btn.setChecked(False); self.color_btn.blockSignals(False)
            return
        if on and src.replay is None and not self._colour_ok and QtWidgets.QMessageBox.question(
                self, "Lights on", "Colour\n\nThe lasers turn off and the scanner's white LEDs turn on. Sweep the "
                "object again, keeping markers in view, then press COLOUR again to go back to the laser.\n\n"
                "This is asked once for each press of SCAN.\n\nContinue?"
        ) != QtWidgets.QMessageBox.Yes:
            self.color_btn.blockSignals(True); self.color_btn.setChecked(False); self.color_btn.blockSignals(False)
            self.lap_colour_btn.setChecked(False)
            return
        self._colour_ok = self._colour_ok or on
        self.device(src.set_color_pass, on)
        self.lap_colour_btn.setChecked(on)
        if on:
            self.banner("Colour: sweep the object again", "#7a4fa8")
            self.say("Lasers off, white LEDs on. Sweep slowly around the object, markers in view. Press COLOUR again "
                     "to go back to the laser, NEXT SCAN to turn the object, or STOP to finish.")
        else:
            n = len(src.session.color_frames)
            self.banner(f"{src.mode.emitter_off}: pull trigger to resume" if src.paused else "Scanning…",
                        "#555" if src.paused else "#2a7a2a")
            self.say(f"Colour kept for this scan ({n} colour frames).")

    def on_info(self, d):
        self.info.setText("<br>".join(f"{k}: {v}" for k, v in d.items()))

    def on_error(self, msg):
        """The scanner thread failed and is ending. What it had scanned is finished as after STOP; the app's line
        says why the scan ended, so it is not taken for a press of STOP."""
        self.info.setText(f"<span style='color:#c33'>{msg}</span>")
        self._source_error = msg
        self.say(self.stopped_note() + self.agent.text())

    def stopped_note(self):
        msg = getattr(self, "_source_error", None)
        return f"<span style='color:#f0b040'><b>The scanner stopped by itself:</b> {msg}</span><br>" if msg else ""

    def on_frame(self, kind, imgs):
        self.n += 1
        if kind is FrameKind.MONO:
            self.mono = tuple(np.ascontiguousarray(i) for i in stereo_left_right(imgs))
            self.views[0].show_array(self.mono[0]); self.views[1].show_array(self.mono[1])
        else:
            # The colour sensor is mounted upside down: turned here as the colour pipeline turns it, after the
            # demosaic (turning the raw frame would change its Bayer pattern).
            self.color = np.ascontiguousarray(cv2.cvtColor(imgs[0], self.BAYER[self.bayer][1])[::-1, ::-1])
            self.views[2].show_array(self.color)
        fps = self.n / max(time.time() - self.t0, 1e-6)
        self.statusBar().showMessage(f"{fps:.1f} frames/s")

    def on_points(self, P, info):
        if len(P):
            rows, C = None, P.astype(np.float32)
            if "frame" in info:                         # handheld: count which spots other passes confirm
                if self.support is None:
                    self.support = LiveSupport(min_gap=LIVE_GAP)
                rows = self.support.add(P, info["frame"], info["scanner"] if info.get("tracked") else None)
                fresh = self.support.fresh(P)           # drawn: one dot for each small cell, so sweeps fill the surface in
                rows, C = rows[fresh], C[fresh]
            if len(C):                                  # a frame over ground already drawn adds nothing to draw
                self.cloud_chunks.append(C); self.cloud_n += len(C)
                self.cloud_total += len(C)
                scanner = np.asarray(info["scanner"], float) if info.get("tracked") else np.zeros(3)
                self.cloud_shading[id(C)] = [None, 0, time.time(), scanner, 0, 0.0]
                self.cloud_rows.append(rows)
            if self.cloud_n > self.max_points:          # display only (the scan keeps every point): thin it out
                self.thin_cloud()
        if "tracked" in info:
            # A frame still being worked on when the trigger paused the scan arrives after the pause: its points
            # belong to the scan, but its distance must not write "good" over "pull trigger to resume".
            src = self.source
            if src is None or not src.paused or src.color_pass:
                self.show_distance(info)
            if info["tracked"]:
                self.follow_scanner(info["scanner"])
            S = self.session
            self.laser_info.setText(f"markers {info['markers']} (matched {info['matched']}), map {len(S.map.pts)}<br>"
                                    f"{info.get('segments', 0)} lines, {len(P)} pts/frame, {info.get('ms', 0):.0f} ms"
                                    f"{self.frames_used(info)}<br>"
                                    f"tracked {S.n_tracked}/{S.n_frames} frames, {S.n_points:,} pts")
        else:
            self.laser_info.setText(f"fan {info.get('fan', '-')}, {info.get('segments', 0)} lines, {len(P)} pts/frame, "
                                    f"{info.get('ms', 0):.0f} ms<br>cloud: {self.cloud_n:,} pts")
        if time.time() - self.last_cloud_draw > 0.2:
            self.last_cloud_draw = time.time()
            self.draw_cloud()

    @staticmethod
    def frames_used(info):
        """How many frames a second the scan is using, and how many it had to leave without their laser lines."""
        if "fps" not in info:
            return ""
        seen, skipped = info.get("frames", (0, 0))
        return f", {info['fps']:.0f} frames/s" + (f" ({skipped} of {seen} skipped)" if skipped else "")

    def follow_scanner(self, position):
        """Turn the 3D view to look at the scan from where the scanner is now. Zoom stays under the user's control."""
        now = time.time()
        if not self.follow_box.isChecked() or self.board_xf is None or now - self.last_follow < 0.05:
            return
        self.last_follow = now
        c = self.view3d.opts["center"]
        elevation, azimuth = view_angles(self._to_gl(position[None])[0], (c.x(), c.y(), c.z()))
        turn = (azimuth - self.view3d.opts["azimuth"] + 180) % 360 - 180      # the short way round
        self.view3d.setCameraPosition(elevation=self.view3d.opts["elevation"] + 0.3 * (elevation - self.view3d.opts["elevation"]),
                                      azimuth=self.view3d.opts["azimuth"] + 0.3 * turn)

    def set_brightness(self, level):
        if self.source is not None:
            self.device(self.source.set_brightness, level)

    def on_button(self, name):
        """Physical buttons on the scanner (scandalous_plugins.drivers.einscan_hx.buttons)."""
        if name == "func" and self.source is not None:
            go = self.source.paused
            self.on_trigger(go)             # the words change before the scanner is told
            self.source.set_paused(not go)
        elif name in ("left", "right"):     # left/right step brightness
            step = self.bright.currentIndex() + (1 if name == "right" else -1)
            self.bright.setCurrentIndex(max(0, min(self.bright.count() - 1, step)))      # -> set_brightness
        elif name in ("up", "down"):        # up/down zoom
            d = self.view3d.opts["distance"]
            self.view3d.setCameraPosition(distance=d * (0.8 if name == "up" else 1.25))
        elif name == "func_double":
            self.reset_view()
        elif name == "func_long":           # long press = STOP: the scan is cleaned, meshed and saved
            self.stop_scan() if self.source is not None else self.make_mesh(auto=True)
        self.statusBar().showMessage(f"button: {name}", 2000) if name not in ("func",) else None

    def on_trigger(self, go):
        """The trigger was pulled: the words say so at once. The scanner thread has already switched the laser (a
        live scan), so the window only shows it: switching and the first points both take a moment, and a pull that
        shows nothing gets pulled again."""
        if self.source is None:
            return
        if go:
            self.banner("Starting…", "#b07a1a", frame=True)
        else:
            self.banner(f"{self.source.mode.emitter_off}: pull trigger to resume", "#446")
        self.statusBar().showMessage("scanning" if go else "paused", 3000)
        self.dist.repaint()

    def say(self, text):
        """The app's one line to the user: what it is doing, what it did, what to do next."""
        self.agent.setText(text)
        self.place()

    def watch(self, job):
        """Show a job's progress in the bar until it ends, with CANCEL beside the other buttons."""
        self._job = job
        job.progress.connect(lambda *a, j=job: self.working(*a) if self._job is j else None)
        job.finished.connect(lambda j=job: self.job_over(j))
        self.working(0.0, 0.02, 1.0)
        self.cancel_btn.setVisible(True)
        self.place()

    def job_over(self, job):
        """A job's thread has ended. One that was cancelled ends some time after the window moved on, perhaps with
        another job under way: only the job on show takes the bar and CANCEL away."""
        if job in self._abandoned:
            self._abandoned.remove(job)
        if self._job is job:
            self._job = None
            self.cancel_btn.setVisible(False)
            self.working()

    def job_running(self, job):
        """Whether a job is in the way of starting another of its kind: one that was cancelled is not, though its
        thread may still be on its way out."""
        return job is not None and job.isRunning() and getattr(job, "cancelled", False) is not True

    def cancel_job(self):
        """CANCEL: the job on show is told to stop, and the window goes back to where it was at once, as after a job
        that did not finish (its own handler is given nothing and the job's note). The job stops at its next safe
        point and writes nothing after this; what it sends from here on is not heard."""
        job, self._job = self._job, None
        if job is None:
            return
        job.cancel()
        self._abandoned.append(job)                     # kept until its thread has ended
        self.cancel_btn.setVisible(False)
        self.working()
        job.done.emit(*job.CANCELLED, job.CANCEL_NOTE)  # on this thread: the handler runs here and now
        for signal in (job.done, job.log, job.progress):
            try:
                signal.disconnect()
            except (RuntimeError, TypeError):
                pass
        self.banner("", None)
        self.place()

    def working(self, lo=None, hi=None, seconds=1.0):
        """A job's step runs from lo to hi of the whole job and takes about `seconds`. No arguments: the job is over."""
        if lo is None:
            self._step = None
            self._progress_timer.stop(); self.progress.setVisible(False)
            return
        self._step = (lo, hi, max(seconds, 0.1), time.time())
        self.progress.setVisible(True); self.progress.raise_()
        self._progress_timer.start()
        self.show_progress()

    def progress_now(self, now=None):
        """Where the bar stands: it moves through the step at the pace expected of it and slows towards the step's end,
        so a step that takes longer than expected still moves and never claims to be done."""
        lo, hi, seconds, t0 = self._step
        t = ((time.time() if now is None else now) - t0) / seconds
        return lo + (hi - lo) * (0.9 * t if t < 1 else 1 - 0.1 * np.exp(-(t - 1)))

    def show_progress(self):
        if self._step is not None:
            self.progress.setValue(max(self.progress.value() if self.progress.value() <= 1000 * self._step[1] else 0,
                                       int(1000 * self.progress_now())))
