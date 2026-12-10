# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The capture thread: frames from the scanner or a recording, reconstructed as they arrive."""
import collections
import os
import queue
import threading
import time

import numpy as np
from PySide6 import QtCore

from scandalous.scanning.frames import FRAME_BYTES, FrameKind, split_frame
from scandalous.scanning import brightness as BRIGHTNESS
from scandalous.interfaces.driver import get_driver


from app.consts import IMAGE_HZ


class Source(QtCore.QThread):
    """Produces decoded frames from the scanner or from a raw replay file."""
    frame = QtCore.Signal(object, object)     # kind, tuple of arrays
    points = QtCore.Signal(object, dict)      # Nx3 mm (left camera frame), info
    info = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    button = QtCore.Signal(str)               # scanner button pressed (scandalous_plugins.drivers.einscan_hx.buttons names)
    trigger = QtCore.Signal(bool)             # the trigger was pulled: True = the scan goes on, False = it pauses
    note = QtCore.Signal(str)                 # short status text from the device thread

    def __init__(self, mode, replay=None, reconstruct=False, session=None):
        super().__init__()
        self.mode, self.replay, self.running = mode, replay, True
        self.recording = None
        self.record_paused = True       # False: frames that arrive while paused are not written
        self.auto_recording = False
        self.recon = None
        self.session = session          # scandalous.scanning.scan.HandheldSession: marker tracking + world-frame laser points
        if reconstruct and session is None:
            self.recon = mode.reconstructor
        self._last_img = 0.0
        self.frame_id = 0               # counts every camera frame, including the ones skipped while busy
        self.paused = False             # keep streaming, but do not add to the scan
        self.out_of_range = False       # handheld: too close or too far, laser off until back in range
        self.color_pass = False         # handheld: lasers off, LEDs on, color frames kept for coloring the scan
        self.laser_on = False
        self.projector_on = False
        self.leds_on = False
        self.laser_lock = threading.Lock()
        self.sc = None                  # live scanner driver (for brightness changes from the UI thread)
        self.pool = None                # scandalous.scanning.pool.LaserPool while a handheld scan runs
        self.pending = collections.deque()   # (info, job, future or None, start time, session) of frames not handed on yet
        self.frames_seen = self.frames_skipped = self.lines_lost = 0     # mono frames tracked / left without lines
        self._times = collections.deque(maxlen=60)                       # when the last frames came, for frames a second
        self._commands = queue.Queue()  # device commands asked for by the window, run in order off its thread
        self._commander = None

    BACKLOG = 16         # frames waiting for their laser lines beyond which a live frame is tracked only (0.3 s)

    def run(self):
        try:
            self._start_pool()
            self._replay() if self.replay else self._live()
            self._drain(wait=True)          # the last frames' points belong to the scan
        except Exception as e:  # surface device errors in the UI
            self.error.emit(f"{type(e).__name__}: {e}")
        finally:
            self._end_commands()
            if self.pool is not None:
                self.pool.close()
                self.pool = None

    # ---- nothing that talks to the scanner runs on the window's thread -------------------------------------------

    def post(self, fn, *args):
        """Run a device command (set_paused, set_color_pass, set_brightness) off the caller's thread, in the order
        asked. The window calls this: a command is several exchanges with the scanner, and the window must not wait
        for them. With the capture thread not running there is no scanner to tell, and the command runs at once."""
        if not self.isRunning():
            fn(*args); return
        self._commands.put((fn, args))
        if self._commander is None:
            self._commander = threading.Thread(target=self._run_commands, name="scanner-commands", daemon=True)
            self._commander.start()

    def _run_commands(self):
        while (cmd := self._commands.get()) is not None:
            try:
                cmd[0](*cmd[1])
            except Exception as e:
                self.note.emit(f"{getattr(cmd[0], '__name__', 'command')}: {type(e).__name__}: {e}")

    def _end_commands(self):
        if self._commander is not None:
            self._commands.put(None)
            self._commander.join(2.0)
            self._commander = None

    def pressed(self, name):
        """A button on the scanner, on the poller's thread. The trigger starts and pauses the scan here, at once, so
        the laser does not wait for the window; the window is told (`trigger`) and only changes its words. The
        other buttons are the window's to act on (`button`)."""
        if name == "func":
            go = self.paused
            self.trigger.emit(go)           # the words change while the scanner is being told
            self.set_paused(not go)
        else:
            self.button.emit(name)

    def _start_pool(self):
        """A handheld scan whose reconstructor can use worker processes (it says so: `uses_worker_pool`) finds its
        laser lines on them (scandalous.scanning.pool), so it keeps up with the cameras. Anything else, or no pool to be had, works
        frame by frame on this thread."""
        recon = getattr(self.session, "recon", None)
        if recon is None or not getattr(recon, "uses_worker_pool", False) or not hasattr(self.session, "track"):
            return
        try:
            from scandalous.scanning.pool import LaserPool
            self.pool = LaserPool()
        except Exception as e:
            self.note.emit(f"laser lines on one core ({type(e).__name__}: {e})")

    def _drain(self, wait=False):
        """Hand on the frames whose laser lines are done, oldest first and in order. wait=True: all of them."""
        while self.pending:
            info, job, fut, t0, session = self.pending[0]
            if fut is not None and not wait and not fut.done():
                return
            self.pending.popleft()
            W = np.zeros((0, 3), np.float32)
            if fut is not None:
                try:
                    # the scan the frame was tracked in: NEXT SCAN may have started another since
                    W, info = session.add(*fut.result(timeout=5.0), info, job)
                except Exception as e:      # a lost worker costs its frames, not the scan
                    self.lines_lost += 1
                    if self.lines_lost == 1:
                        self.note.emit(f"laser lines lost: {type(e).__name__}: {e}")
            info["ms"] = (time.time() - t0) * 1000
            info["frames"] = (self.frames_seen, self.frames_skipped)
            self.points.emit(W, info)

    def _ranged(self, info):
        """What a tracked frame's distance changes at once: the laser goes off out of range, and the unit's light."""
        if (info["range"] != "ok") != self.out_of_range:
            self.out_of_range = info["range"] != "ok"
            self.update_laser()
            self.update_projector()
        if not self.paused or self.color_pass:      # a frame that was on its way when the scan paused: the light stays off
            self.update_status_light(info)

    def _emit(self, buf):
        if self.recording and (self.record_paused or not self.paused or self.color_pass):
            self.recording.write(buf)
        kind, imgs = split_frame(buf)
        now = time.time()
        busy = self.recon is not None or self.session is not None
        if now - self._last_img > 1.0 / IMAGE_HZ or not busy:
            self._last_img = now
            self.frame.emit(kind, tuple(np.ascontiguousarray(i) for i in imgs))
        self._drain()
        if self.paused and not self.color_pass:
            return
        if self.session is not None and kind is FrameKind.COLOR:
            if self.color_pass:
                self.session.add_color(imgs[0], self.frame_id)
            return
        if self.session is not None and kind is FrameKind.MONO and self.pool is not None:
            t0 = time.time()
            session = self.session              # one scan for the whole frame: NEXT SCAN swaps it from the window
            info, job = session.track(imgs, self.frame_id, laser=not self.color_pass)
            self._ranged(info)
            self.frames_seen += 1
            self._times.append(t0)
            if len(self._times) > 1:
                info["fps"] = (len(self._times) - 1) / max(self._times[-1] - self._times[0], 1e-6)
            if job is not None and len(self.pending) >= self.BACKLOG:
                if self.replay:
                    self._drain(wait=True)      # a recording is played in full, however long the lines take
                else:
                    job = None                  # live: this frame only tracks, the next ones get their lines again
                    self.frames_skipped += 1
            self.pending.append((info, job, None if job is None else self.pool.submit(buf, job["known"]), t0, session))
            self._drain()
        elif self.session is not None and kind is FrameKind.MONO:
            t0 = time.time()
            W, info = self.session.process(imgs, self.frame_id, laser=not self.color_pass)
            self._ranged(info)
            info["ms"] = (time.time() - t0) * 1000
            self.points.emit(W, info)
        elif self.recon is not None and kind is FrameKind.MONO:
            t0 = time.time()
            P, info = self.recon(imgs)
            info["ms"] = (time.time() - t0) * 1000
            self.points.emit(P, info)

    def _replay(self):
        self.info.emit({"source": f"replay: {os.path.basename(self.replay)}"})
        while self.running:
            with open(self.replay, "rb") as f:
                while self.running and len(buf := f.read(FRAME_BYTES)) == FRAME_BYTES:
                    self._emit(buf)
                    self.frame_id += 1
                    time.sleep(0.005 if (self.recon or self.session) else 0.05)
            if self.session is not None:
                break                   # a handheld recording is one scan: play it once

    def _live(self):
        with get_driver() as sc:
            self.info.emit({"source": "scanner", **sc.info()})
            if self.mode.emitter != "none":
                sc.control.unlock_emitters(yes=True)
            sc.set_up_for_mode(self.mode)   # safe idle first, then the mode's own steps
            self.sc, self.laser_on, self.projector_on, self.leds_on = sc, True, True, True
            self.update_laser()             # waiting for the trigger: the laser stays off until the scan starts
            self.update_projector()         # waiting for the trigger: the projector stays off until the scan starts
            self.update_leds()              # waiting for the trigger: so do the white LEDs
            if self.recon is not None or self.session is not None:
                self.set_brightness(self.brightness)
            cap = sc.frame_source()
            if cap is None:
                self.error.emit("This driver has no live camera; only replay works.")
                return
            cap.start()
            sc.control.trigger_mode(self.mode.trigger_mode)
            if self.color_pass:                 # "Scan colour" on a finished scan: LEDs from the first frame
                self.set_color_pass(True)
            poller = sc.button_poller(sc.control, self.pressed)
            if poller is not None:
                poller.start()
            try:
                self._loop(cap)
            finally:
                if poller is not None:
                    poller.stop(); poller.join(1.0)
                self.update_status_light(None)
                self.sc = None
                sc.stop()               # safe idle before the driver closes (the emitters are off on the way out)
        # the driver's __exit__ -> close

    brightness = BRIGHTNESS.DEFAULT

    def set_brightness(self, level):
        """Laser power step (scandalous.scanning.brightness). Safe to call from the UI thread. A scan without a laser (the LED scan)
        keeps the level but sends nothing: the steps are laser power."""
        from scandalous.scanning import brightness as B
        self.brightness = B.clamp(level)
        if self.sc is not None and self.mode.brightness and (self.recon is not None or self.session is not None):
            try:
                self.note.emit(B.apply(self.sc.control, self.brightness))
            except Exception as e:
                self.note.emit(f"brightness: {type(e).__name__}: {e}")
        return self.brightness

    def set_paused(self, paused):
        """Paused = laser off and nothing added to the scan; the cameras keep streaming. Safe to call from the UI thread."""
        if not paused and self.session is not None:
            self.session.gate.reset()       # judge the distance afresh from the next frames
            self.out_of_range = False
        self.paused = paused
        if not paused:
            self.update_leds()              # the LEDs first: the first frames need the markers lit
        self.update_laser()
        self.update_projector()
        self.update_leds()
        if paused and not self.color_pass:
            self.update_status_light(None)  # the unit's own light goes off with the scan, so the hand can tell

    def set_color_pass(self, on):
        """Color pass on: lasers off, marker LEDs with the mono cameras, color LED with the color camera, 3 mono : 1 color
        frames; tracking continues in the same marker map. Off: back to the laser scan. Safe to call from the UI thread."""
        with self.laser_lock:
            self.color_pass = bool(on)
            if self.sc is None:
                return
            c = self.sc.control
            try:
                if on:
                    self.sc.emitter_off(self.mode)
                    self.laser_on = False
                    c.strobe_luminance(100, 100, 0)
                    c.led_strobe_light_time_us(0, 1500)
                    c.led_strobe_light_time_us(1, 1500)
                    c.mono_strobe_mode(2)
                    c.color_strobe_mode(3)
                    c.trigger_mode(3)
                else:
                    c.color_strobe_mode(1)
                    c.trigger_mode(self.mode.trigger_mode)
            except Exception as e:
                self.note.emit(f"color pass {'on' if on else 'off'} failed: {type(e).__name__}: {e}")
        self.leds_on = True                 # either way the strobes were just set for a running scan
        if not on:
            self.update_laser()
            self.update_leds()              # a colour pass ended while the scan is paused: dark again

    LIGHT_OFF, LIGHT_RED, LIGHT_BLUE, LIGHT_GREEN = 0, 1, 2, 3      # the unit's status light (HID Indication)
    status_light = None

    @staticmethod
    def light_for(info):
        """Status light for a handheld frame: green in range, red when out of range or not tracking, blue while
        tracking with no distance yet."""
        if not info.get("tracked"):
            return Source.LIGHT_RED
        if info.get("distance", float("nan")) != info.get("distance", float("nan")):
            return Source.LIGHT_BLUE
        return Source.LIGHT_GREEN if info.get("range", "ok") == "ok" else Source.LIGHT_RED

    def update_status_light(self, info):
        """Show the scanning state on the unit's own light, so the hand can follow it without the screen. Sent only
        on a change; off again when the scan stops."""
        want = self.LIGHT_OFF if info is None else self.light_for(info)
        if self.sc is None or want == self.status_light:
            return
        try:
            self.sc.control.indication(want)
            self.status_light = want
        except Exception as e:
            self.note.emit(f"status light failed: {type(e).__name__}: {e}")

    def update_laser(self):
        """The laser is on only while scanning in range, never in a color pass. Called from the UI thread (trigger) and the
        capture thread (range)."""
        with self.laser_lock:
            if self.mode.emitter != "laser":
                return
            want = not self.paused and not self.out_of_range and not self.color_pass
            if self.sc is None or want == self.laser_on:
                return
            try:
                self.sc.emitter_on(self.mode) if want else self.sc.emitter_off(self.mode)
                self.laser_on = want
            except Exception as e:
                self.note.emit(f"laser {'on' if want else 'off'} failed: {type(e).__name__}: {e}")

    def update_leds(self):
        """The white LEDs are on while the scan runs and off while the trigger has paused it, so a paused scanner
        is dark. Out of range they stay on: they light the markers the distance is found by. Called from the UI
        thread (trigger)."""
        with self.laser_lock:
            want = not self.paused or self.color_pass
            if self.sc is None or want == self.leds_on:
                return
            try:
                self.sc.leds_on(self.mode) if want else self.sc.leds_off(self.mode)
                self.leds_on = want
            except Exception as e:
                self.note.emit(f"LEDs {'on' if want else 'off'} failed: {type(e).__name__}: {e}")

    def update_projector(self):
        """The projector is on only while scanning in range, never in a color pass. Called from the UI thread
        (trigger) and the capture thread (range)."""
        with self.laser_lock:
            if self.mode.emitter != "projector":
                return
            want = not self.paused and not self.out_of_range and not self.color_pass
            if self.sc is None or want == self.projector_on:
                return
            try:
                self.sc.emitter_on(self.mode) if want else self.sc.emitter_off(self.mode)
                self.projector_on = want
            except Exception as e:
                self.note.emit(f"projector {'on' if want else 'off'} failed: {type(e).__name__}: {e}")

    def _loop(self, cap):
            while self.running:
                r = cap.read(1.0)
                if r and (self.recon is not None or (self.session is not None and self.pool is None)):
                    # reconstruction is slower than the camera: always work on the newest frame. A handheld scan
                    # with a pool tracks every frame instead; one without (the LED scan's speckle matching takes
                    # 0.1-0.2 s a frame against 33 ms between frames) would fall ever further behind the hand.
                    while True:
                        nxt = cap.read(0.0)
                        if not nxt:
                            break
                        if self.recording:
                            self.recording.write(r[2])
                        r = nxt
                        self.frame_id += 1
                if r:
                    self._emit(r[2])
                    self.frame_id += 1
