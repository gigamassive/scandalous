# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scanner driver interface: what the app, the tools and the agent need from a scanner, and the safety
contract every driver must hold.

A driver is an implementation of the `driver` extension point (docs/extension-points.md), in plugins/drivers/. The
app, tools and agent code to this interface and ask for a driver with `get_driver()`. The fake driver
(plugins/drivers/fake.py) plays synthetic frames and serves tests and anyone without hardware.

Safety is part of the interface, not left to each driver:

- Emitters (lasers, the projector, the LEDs) stay **locked until unlocked on purpose**: every command that would
  turn one on raises `EmitterLocked` until `control.unlock_emitters(yes=True)` has been called.
- **Every path that starts emitters ends in safe idle, including on errors**: `start()` first turns everything off
  (`control.safe_idle()`), `stop()` turns everything off again, and `close()` runs `stop()` in a `finally`, so the
  emitters are off when the driver is closed, whatever happened in between.
- A driver **declares the commands it must never send** (`forbidden_commands()`), and its transport refuses them
  (the HX: reboot, FPGA reset, firmware update, user-area write).
"""
from abc import ABC, abstractmethod

from scandalous import ext

__all__ = ["ScannerDriver", "EmitterLocked", "get_driver"]


class EmitterLocked(RuntimeError):
    """An emitter command was sent while the emitters were still locked (before `unlock_emitters(yes=True)`)."""


class ScannerDriver(ext.ExtensionPoint, ABC):
    """A scanner: identify and probe it, open and close it, run a capture of it, read its frames, and keep its
    emitters safe.

    A driver instance is the open device: build it with `get_driver()` (or the point's factory), use it as a
    context manager, and close it when done. `probe()` is the only call that may be made before opening: it says
    whether a scanner of this driver's kind is plugged in.
    """

    # ---- identify and probe -------------------------------------------------

    @classmethod
    @abstractmethod
    def probe(cls):
        """Is a scanner of this driver's kind plugged in? -> True/False.

        Must not raise and must not open the device: it is called to decide whether a capture can start at all.
        """

    @abstractmethod
    def info(self):
        """Device information, as a dict of strings (firmware, serial, and the device's own status).

        Read-only: sends no command that changes anything on the device.
        """

    # ---- open and close ------------------------------------------------------

    def __enter__(self):
        return self

    @abstractmethod
    def __exit__(self, *exc):
        """Close the driver. Contract: the emitters are safe idle when this returns, even if the body raised."""

    @abstractmethod
    def close(self):
        """Close the device. Idempotent: a second call does nothing.

        Contract: the emitters are safe idle when this returns, even if the capture was running or the device is
        already gone.
        """

    # ---- modes and capture ---------------------------------------------------

    @abstractmethod
    def modes(self):
        """The scan modes this driver offers: a dict of name -> a modes.Preset-like object (name, steps,
        trigger_mode, emits, ready, note).

        `emits` marks the modes that turn on a laser, the projector or the LEDs: the app unlocks the emitters for
        exactly those.
        """

    @abstractmethod
    def supported_modes(self):
        """The ids of the scan modes (scandalous.interfaces.mode) this driver can set the device up for: a set of mode ids.

        A mode is scanner-independent (scandalous.interfaces.mode.ScanMode); the driver says which of them it can run. The
        fake driver supports every built-in mode; the HX driver supports the modes of its PRESETS.
        """

    @abstractmethod
    def set_up_for_mode(self, mode):
        """Set the device up for the scan mode `mode` (a scandalous.interfaces.mode.ScanMode, one of `supported_modes()`).

        Applies the mode's own steps to the device's emitter control (the HX: the matching preset's steps). The
        mode itself never names an HID property: it only says which light it needs, and the driver translates
        that into the device's own commands. Contract: the emitters are safe idle before the mode's steps are
        applied, so a mode that turns an emitter on always starts from everything off.
        """

    @abstractmethod
    def emitter_on(self, mode):
        """Turn the mode's emitter on (the HX: the laser's or the projector's own on-step). A mode with no
        emitter (a preview) is untouched. Safe to call from the UI thread."""

    @abstractmethod
    def emitter_off(self, mode):
        """Turn the mode's emitter off (the HX: the laser's or the projector's own off-step). A mode with no
        emitter (a preview) is untouched. Safe to call from the UI thread."""

    def leds_off(self, mode):
        """Turn off the lights the mode flashes besides its emitter (the HX: the white LEDs beside the cameras).
        The app calls it when the user pauses the scan, so that a paused scanner is dark; out of range it leaves
        them on, because they light the markers the distance is found by. A driver with no such lights does
        nothing. Safe to call from the UI thread."""

    def leds_on(self, mode):
        """Turn the mode's own LEDs back on, as `set_up_for_mode` left them. Safe to call from the UI thread."""

    @abstractmethod
    def start(self, mode):
        """Start a capture in the given mode (one of `modes()`).

        Contract: the emitters are safe idle before the mode's own steps are applied, so a mode that turns an
        emitter on always starts from everything off.
        """

    @abstractmethod
    def stop(self):
        """Stop the capture. Contract: the emitters are safe idle when this returns, even if the capture was
        already stopped or the device is gone."""

    @abstractmethod
    def frames(self, timeout=1.0):
        """The frame stream: yield (seq, ts, kind, images) while the capture runs.

        `seq` is the device's frame sequence number, `ts` its timestamp in seconds, `kind` a frames.FrameKind
        (MONO or COLOR) and `images` the decoded arrays for that frame (a mono frame is the stereo pair
        (slot A, slot B), a colour frame its raw Bayer image). Timeouts are skipped, not yielded.
        """

    # ---- emitters ------------------------------------------------------------

    @property
    @abstractmethod
    def control(self):
        """The device's emitter control: the object the mode presets and the app talk to for the lasers, the
        projector and the LEDs (see the contract below)."""

    @abstractmethod
    def forbidden_commands(self):
        """The commands this driver must never send, as a set of ints (the HX: the HID opcodes of
        scandalous_plugins.drivers.einscan_hx.hid.FORBIDDEN).

        The transport refuses them: a driver that tried to send one gets an error, not a reboot.
        """

    # ---- buttons -------------------------------------------------------------

    @abstractmethod
    def heartbeat(self):
        """The raw heartbeat reply (bytes): the device's status report the buttons are read from (byte 6 is the
        button bitmask, scandalous_plugins.drivers.einscan_hx.buttons)."""

    # ---- calibration ---------------------------------------------------------

    @property
    @abstractmethod
    def calib(self):
        """The path of this driver's calibration folder (the HX: calib/ in the repo)."""

    @abstractmethod
    def fans(self):
        """The emitter's fan models, keyed as the calibration loads them (the HX: the laser fans of scandalous_plugins.drivers.einscan_hx.planes.load_fans,
        keys "-1"/"1" for the left/right fan; the laser's planes all contain one axis, the driver's fan.Fan)."""

    @abstractmethod
    def reconstructor(self, **kwargs):
        """A per-frame reconstructor for this driver's frames: mono (slot A, slot B) -> (points Nx3 mm in the
        driver's reference frame, info). Built from the driver's calibration; `kwargs` are passed on to the
        reconstructor's constructor."""

    @abstractmethod
    def speckle_reconstructor(self, **kwargs):
        """A per-frame reconstructor for this driver's structured-light (speckle) frames: mono (slot A, slot B) ->
        (points Nx3 mm in the driver's reference frame, info). Built from the driver's calibration; `kwargs` are
        passed on to the reconstructor's constructor."""

    # ---- recordings ----------------------------------------------------------

    @property
    @abstractmethod
    def frame_bytes(self):
        """The size in bytes of one raw frame of this driver: a recording is a stream of chunks of exactly this
        size, and replaying one reads them back in this order (the HX: frames.FRAME_BYTES)."""

    # ---- capabilities the app needs beyond the capture loop ------------------
    # The app talks to the driver through these: a driver that does not offer a capability returns None, and the
    # app disables that feature. They are the only HX-specific surface the app touches — it never imports the
    # driver's own modules (modes, buttons, color) directly.

    def frame_source(self):
        """The live frame source the app's capture loop reads from: an object with `.start()` and
        `.read(timeout)` (the HX: the UVC capture, v4l2.Capture). None when the driver has no live camera — the app
        then cannot run a live capture and says so."""
        return None

    def apply_mode(self, ctl, preset):
        """Apply a mode's steps to the emitter control (the HX: modes.apply). The default does nothing: a driver
        whose modes are self-contained needs no separate application."""

    def has_laser(self, preset):
        """Does this mode switch a laser on (the brightness steps are laser power)? -> bool (the HX: modes.has_laser)."""
        return False

    def set_laser(self, ctl, preset, on):
        """Turn the mode's laser on/off on the control (the HX: modes.set_laser). No-op when the mode has no laser."""

    def set_projector(self, ctl, preset, on):
        """Turn the mode's projector on/off on the control (the HX: modes.set_projector). No-op when it has none."""

    def button_poller(self, ctl, on_press):
        """A poller that reads the scanner's buttons and calls `on_press(name)` once per press; `.start()` /
        `.stop()` / `.join(t)` like a thread (the HX: buttons.ButtonPoller). None when the driver has no buttons."""
        return None

    def color_camera(self):
        """The driver's colour camera, built from its calibration (the HX: color.ColorCamera.from_calib). None when
        the driver has no colour camera."""
        return None

    def color_points(self, P, frames, poses, scale=1.0):
        """Per-point colour from a colour pass: (RGB uint8 Nx3, seen mask) for the scan's points `P`, its colour
        frames and its marker poses (the HX: color.color_points). None when the driver has no colour camera."""
        return None

    def vertex_colors(self, V, P, rgb, seen):
        """Mesh vertex colours from the nearest coloured points (the HX: color.vertex_colors). None when the driver
        has no colour camera."""
        return None


def get_driver(settings=None):
    """The chosen scanner driver, built (a fresh, unopened instance): the implementation selected for the
    `driver` point; when none is selected, the one installed scanner driver if there is exactly one; the built-in
    fake driver when there is none (or several and no choice), or the choice is unknown or broken."""
    settings = ext.load_settings() if settings is None else settings
    return ext.get("driver", settings=dict(settings, driver=ext.chosen("driver", settings)))


def _the_one_scanner(working):
    """Nothing chosen: with exactly one scanner driver that works, that is the scanner. The driver being there must
    be enough; nobody should have to open the settings to stop scanning with the fake."""
    real = [name for name in working if name != "fake"]
    return real[0] if len(real) == 1 else None


ext.declare("driver", ScannerDriver, "fake", title="Scanner", group="Scanner", auto=_the_one_scanner)
