# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fake driver: a scanner with no hardware, playing synthetic frames.

It serves tests and anyone without a scanner: it implements the whole ScannerDriver interface, its frames are valid HX
frames, and it keeps the emitter safety contract like the real driver: emitters locked until
`control.unlock_emitters(yes=True)`, and every path that starts them ends in safe idle, including on errors.

It is the `driver` point's default, so the app starts, opens scan files and replays with no real driver installed.
"""
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from scandalous.scanning.frames import COLOR_MARK, FRAME_BYTES, W, H, split_frame
from scandalous.interfaces import mode as scan_mode
from scandalous.interfaces.driver import EmitterLocked, ScannerDriver


# --- mode presets -----------------------------------------------------------
# The fake's modes: the same names and the same `emits` flags the app and the tests rely on, with no real HID steps
# (the fake's control records every call as a no-op, so the steps are just what would be sent).

@dataclass
class Preset:
    name: str
    steps: list = field(default_factory=list)
    trigger_mode: int = 2
    emits: bool = False
    ready: bool = True
    note: str = ""


PRESETS = {
    "preview": Preset("Preview (no lights)", [("scan_trigger_period_us", (33000,))], trigger_mode=2),
    "preview_led": Preset("Preview + mono LEDs", [
        ("scan_trigger_period_us", (33000,)),
        ("led_strobe_light_time_us", (0, 1500)),
        ("mono_strobe_mode", (2,)),
    ], trigger_mode=2, emits=True, note="White strobe LEDs flash with the mono cameras. No lasers, no projector."),
    "laser": Preset("Laser scan (static)", [
        ("device_light_time_us", (1, 10000)),
        ("device_luminance", (1, 100)),
        ("laser_work_mode", (4,)),
        ("mono_strobe_mode", (2,)),
        ("scan_trigger_period_us", (18000,)),
    ], trigger_mode=1, emits=True, ready=True, note="Lasers on (class 2 line lasers): keep them away from eyes."),
    "handheld": Preset("Laser scan (handheld, markers)", [
        ("device_light_time_us", (1, 10000)),
        ("device_luminance", (1, 100)),
        ("laser_work_mode", (4,)),
        ("mono_strobe_mode", (2,)),
        ("scan_trigger_period_us", (18000,)),
    ], trigger_mode=1, emits=True, ready=True, note="Lasers on (class 2 line lasers): keep them away from eyes."),
    "led_scan": Preset("LED structured-light scan", [
        ("strobe_luminance", (100, 100, 0)),
        ("device_light_time_us", (2, 1800)),
        ("projector_brightness", (3,)),
        ("projector_control", (3,)),
        ("color_strobe_mode", (3,)),
        ("device_luminance", (2, 100)),
        ("led_strobe_light_time_us", (0, 1500)),
        ("mono_strobe_mode", (2,)),
    ], trigger_mode=3, emits=True, ready=True, note="Projector on (structured-light speckle)."),
}


def apply(ctl, preset):
    for method, args in preset.steps:
        getattr(ctl, method)(*args)


def set_laser(ctl, preset, on):
    """Pause/resume: only LaserWorkMode changes (off <-> the preset's mode). Laser-free presets are untouched."""
    mode = next((args[0] for method, args in preset.steps if method == "laser_work_mode"), None)
    if mode is not None:
        ctl.laser_work_mode(mode if on else 1)


def set_projector(ctl, preset, on):
    """Pause/resume for the LED structured-light scan: only ProjectorControl changes (off <-> the preset's mode).
    Projector-free presets are untouched."""
    mode = next((args[0] for method, args in preset.steps if method == "projector_control"), None)
    if mode is not None:
        ctl.projector_control(mode if on else 1)


def has_laser(preset):
    """True for presets that switch a laser on (the brightness steps are laser power)."""
    return any(method == "laser_work_mode" for method, _ in preset.steps)


def _synth(color=False):
    """One packed frame: a valid FRAME_BYTES buffer of the interleaved stereo layout (the pattern of
    tests/test_frames.py). A mono frame carries slot A (flat) and slot B (ramp); a colour frame marks the first
    4 bytes with COLOR_MARK so split_frame reads it as colour (slot B = the Bayer image)."""
    A = np.full((H, W), 10, np.uint8)
    B = np.arange(H * W, dtype=np.uint32).astype(np.uint8).reshape(H, W)
    slots = np.empty((H, W // 4, 2, 4), np.uint8)
    slots[:, :, 0, :] = A.reshape(H, W // 4, 4)[:, :, ::-1]
    slots[:, :, 1, :] = B.reshape(H, W // 4, 4)[:, :, ::-1]
    buf = slots.tobytes()
    if color:
        buf = COLOR_MARK + buf[4:]
    return buf


class FakeControl:
    """The fake's emitter control: the same contract as the HX's HxControl — locked until unlocked, safe_idle always
    allowed, forbidden opcodes refused, everything else a no-op recorded in `calls`."""

    FORBIDDEN = {0xEE, 0xEF, 0xF3, 0xF6}

    def __init__(self):
        self.emitters_unlocked = False
        self.calls = []
        self._lock = threading.Lock()

    def unlock_emitters(self, yes=False):
        if not yes:
            raise EmitterLocked("unlock_emitters(yes=True) is required")
        self.emitters_unlocked = True

    def transact(self, op, args=()):
        if op in self.FORBIDDEN:
            raise RuntimeError(f"opcode {op:02X} is forbidden in this driver")
        with self._lock:
            self.calls.append((op, args))
        return b""

    def safe_idle(self):
        """All emitters off. Always allowed."""
        with self._lock:
            self.calls.append(("safe_idle", ()))

    def __getattr__(self, name):
        # Every other emitter command (laser_work_mode, projector_control, the strobes, ...) is a recorded no-op.
        def _noop(*a, **k):
            with self._lock:
                self.calls.append((name, a))
        return _noop


class _FakeCapture:
    """The fake driver's capture, with the same contract as the HX driver's v4l2.Capture: `start()` begins streaming,
    `read(timeout)` returns (sequence, timestamp_s, bytes) for the next frame of the running capture or None on
    timeout (a capture with no frames left reads None, so the app's live loop can end)."""

    def __init__(self, driver):
        self._driver = driver
        self.streaming = False

    def start(self):
        self.streaming = True
        if self._driver._mode is not None:
            # The app begins the capture with cap.start(); play the frames the mode's start would have set up.
            self._driver.start(self._driver._mode)

    def stop(self):
        self.streaming = False

    def read(self, timeout=1.0):
        with self._driver._lock:
            if not self._driver._running or not self._driver._bufs:
                self._driver._running = False
                return None
            buf = self._driver._bufs.pop(0)
            seq, ts = self._driver._seq, time.time()
            self._driver._seq += 1
        return (seq, ts, buf)


class FakeReconstructor:
    """The fake's per-frame reconstructor: a valid `recon` for the pipeline (mono -> (points, info)), with no
    hardware and no calibration. It returns a small synthetic point cloud so the scan pipeline, the pool and the
    app's workers all run end to end without the real driver."""

    mode = "fake"
    takes_known_markers = True
    zmin, zmax = 250.0, 800.0

    def __init__(self, calib=None, **kwargs):
        self.calib = calib
        # `rig` is what a marker triangulator (scandalous.scanning.scan) asks a reconstructor for; the fake returns a plain pinhole
        # so the session's marker tracking has something to work with.
        self.rig = {"K": np.array([[640.0, 0, 640.0], [0, 640.0, 512.0], [0, 0, 1.0]]), "dist": np.zeros(4)}

    def __call__(self, mono, mask_markers=True, known=None):
        # A handful of points in the left-camera frame, inside the fake's range. `known` is accepted (the session
        # passes the tracked markers) and ignored: the fake does not do real laser-line reconstruction.
        n = 64
        P = np.column_stack([
            np.linspace(300.0, 700.0, n),
            np.linspace(200.0, 600.0, n),
            np.full(n, 450.0),
        ]).astype(np.float32)
        return P, {"points": len(P), "lines": 8, "ms": 0.0}


class FakeButtonPoller:
    """The fake's button poller: the same start/stop/join surface as buttons.ButtonPoller, but it never reports a
    press (the fake has no buttons) — the app's live loop starts and stops it without a real device."""

    def __init__(self, ctl, on_press, hz=20.0):
        self.ctl, self.on_press, self.hz = ctl, on_press, hz
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def join(self, timeout=None):
        return None


class FakeDriver(ScannerDriver):
    """A scanner that is always "plugged in" and plays N synthetic frames per capture (default 8 mono frames).

    `frames_per_capture` is the only knob: `frames()` yields exactly that many frames and then stops yielding, so a
    test can read them all without a live device. `fail_at` (a frame index or None) makes the capture raise
    RuntimeError on that frame — the safety tests use it to prove the emitters end in safe idle on an error mid-capture.
    """
    name, version = "Fake (synthetic frames)", "1.0"

    def __init__(self, frames_per_capture=8, fail_at=None):
        self.frames_per_capture = frames_per_capture
        self.fail_at = fail_at
        self.ctl = FakeControl()
        self.opened = False
        self._running = False
        self._seq = 0
        self._bufs = []
        self._mode = None       # the mode set_up_for_mode chose; the capture plays its frames
        self.raw_bufs = []      # the packed buffers of the last capture (a recording)
        self._lock = threading.Lock()     # start/stop may run on another thread (the app's UI thread)

    # ---- identify and probe -------------------------------------------------

    @classmethod
    def probe(cls):
        return True          # a fake scanner is always plugged in

    def info(self):
        return {"firmware": "fake", "serial": "FAKE000", "heartbeat": "00" * 12}

    # ---- open and close ------------------------------------------------------

    def __enter__(self):
        with self._lock:
            self.opened = True
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            was_open = self.opened
            self.opened = False
        if was_open:
            self.stop()      # safe idle on the way out, even if the capture was running or failed

    # ---- modes and capture ---------------------------------------------------

    def modes(self):
        return PRESETS

    def supported_modes(self):
        """The fake driver supports every built-in scan mode (the ids of the scan_mode registry)."""
        return set(scan_mode.modes())

    def set_up_for_mode(self, mode):
        """Set the fake up for the scan mode, safe idle first: a built-in mode (its id is a preset key) applies
        the preset's own steps; a mode from a plugin answers from its emitter capability (the mode never names an
        HID property — the driver translates the capability into the device's own commands)."""
        self.ctl.safe_idle()
        self._mode = mode
        if mode.id in PRESETS:
            apply(self.ctl, PRESETS[mode.id])
        else:
            self.emitter_on(mode)

    def emitter_on(self, mode):
        """Turn the mode's emitter on: a built-in mode uses its preset's own on-step (a no-op when the preset has
        none, as for the LED preview); a plugin mode answers from its emitter capability."""
        preset = PRESETS.get(mode.id)
        if preset is not None:
            if has_laser(preset):
                set_laser(self.ctl, preset, True)
            else:
                set_projector(self.ctl, preset, True)
        elif mode.emitter == "laser":
            self.ctl.laser_work_mode(4)
        elif mode.emitter == "projector":
            self.ctl.projector_control(3)

    def emitter_off(self, mode):
        """Turn the mode's emitter off: a built-in mode uses its preset's own off-step (a no-op when the preset
        has none); a plugin mode answers from its emitter capability."""
        preset = PRESETS.get(mode.id)
        if preset is not None:
            if has_laser(preset):
                set_laser(self.ctl, preset, False)
            else:
                set_projector(self.ctl, preset, False)
        elif mode.emitter == "laser":
            self.ctl.laser_work_mode(1)
        elif mode.emitter == "projector":
            self.ctl.projector_control(1)

    def start(self, mode):
        self.ctl.safe_idle()     # the emitters are off before the mode's steps turn any of them on
        emits = getattr(mode, "emits", None)      # a modes.Preset carries `emits`; a ScanMode answers by emitter
        if emits is None:
            emits = mode.emitter != "none"
        with self._lock:
            self._running = True
            self._seq = 0
            self._bufs = [_synth(color=bool(emits)) for _ in range(self.frames_per_capture)]
            self.raw_bufs = list(self._bufs)

    def stop(self):
        with self._lock:
            self._running = False
        self.ctl.safe_idle()

    def frames(self, timeout=1.0):
        """Yield (seq, ts, kind, images) for the frames of this capture, then stop yielding."""
        while True:
            with self._lock:
                if not self._running or not self._bufs:
                    self._running = False
                    break
                buf = self._bufs.pop(0)
                seq, ts = self._seq, time.time()
                self._seq += 1
            if self.fail_at is not None and seq == self.fail_at:
                raise RuntimeError(f"fake capture failed at frame {seq}")
            kind, imgs = split_frame(buf)
            yield seq, ts, kind, imgs

    # ---- emitters ------------------------------------------------------------

    @property
    def control(self):
        return self.ctl

    @property
    def cap(self):
        """The fake's capture (the driver's frame source): `start()` begins streaming, `read(timeout)` returns
        (sequence, timestamp_s, bytes) for the next frame of the running capture or None on timeout — the same
        contract as the HX driver's v4l2.Capture, so the app's live loop runs against it."""
        return _FakeCapture(self)

    def forbidden_commands(self):
        return self.ctl.FORBIDDEN

    # ---- buttons -------------------------------------------------------------

    def heartbeat(self):
        return b"\x00" * 12

    # ---- calibration ---------------------------------------------------------

    @property
    def calib(self):
        # The fake has no real calibration folder; a path under the repo is enough for anything that only stores it.
        # It is not read by the fake's reconstructor.
        return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "fake_calib")

    def fans(self):
        return {}          # the fake has no emitters to cool

    def reconstructor(self, **kwargs):
        return FakeReconstructor(calib=self.calib, **kwargs)

    def speckle_reconstructor(self, **kwargs):
        return FakeReconstructor(calib=self.calib, **kwargs)

    # ---- recordings ----------------------------------------------------------

    @property
    def frame_bytes(self):
        return FRAME_BYTES

    # ---- capabilities the app needs beyond the capture loop ------------------
    # The fake's mode presets carry the same steps as the HX's, so the mode helpers apply them to the fake's
    # control (a recorded no-op) exactly as on the real driver. It has no colour camera, so the colour
    # capabilities stay the interface default (None).

    def apply_mode(self, ctl, preset):
        for method, args in preset.steps:
            getattr(ctl, method)(*args)

    def has_laser(self, preset):
        return any(method == "laser_work_mode" for method, _ in preset.steps)

    def set_laser(self, ctl, preset, on):
        mode = next((args[0] for method, args in preset.steps if method == "laser_work_mode"), None)
        if mode is not None:
            ctl.laser_work_mode(mode if on else 1)

    def set_projector(self, ctl, preset, on):
        mode = next((args[0] for method, args in preset.steps if method == "projector_control"), None)
        if mode is not None:
            ctl.projector_control(mode if on else 1)

    def frame_source(self):
        """The fake's capture is its live frame source, so the app's live loop runs against the fake."""
        return self.cap

    def button_poller(self, ctl, on_press):
        return FakeButtonPoller(ctl, on_press)
