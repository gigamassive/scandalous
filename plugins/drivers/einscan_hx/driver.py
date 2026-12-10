# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The EinScan HX driver: the first driver plugin for scandalous.

A thin wrapper around the HX code in this package (device.Scanner = HID control + UVC capture, the modes presets,
the recon reconstruction): it moves nothing, it only speaks the core's driver interface
(scandalous.interfaces.driver.ScannerDriver).
"""

from . import device, paths
from .hid import FORBIDDEN
from .modes import PRESETS, apply, has_laser, set_laser, set_leds, set_projector

from scandalous.interfaces.driver import ScannerDriver


class HxDriver(ScannerDriver):
    """The HX, opened on demand: `probe()` says whether one is plugged in, and the rest of the interface runs on
    the opened device.Scanner."""
    name, version = "EinScan HX", "1.0"

    def __init__(self, hid_path=None, video_path=None):
        self._sc = None
        self._hid_path, self._video_path = hid_path, video_path

    # ---- identify and probe -------------------------------------------------

    @classmethod
    def probe(cls):
        from .hid import find_hidraw
        from .v4l2 import find_video
        return find_hidraw() is not None and find_video() is not None

    def info(self):
        return self._sc.info()

    # ---- open and close ------------------------------------------------------

    def __enter__(self):
        self._sc = device.Scanner(self._hid_path, self._video_path)
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        sc, self._sc = self._sc, None     # idempotent: a second call does nothing
        if sc is not None:
            try:
                sc.stop()      # safe_idle + trigger mode 5, even if the capture was running or failed
            except Exception:
                pass           # a failure during stop (device gone, etc.) still closes the scanner
            finally:
                sc.close()

    # ---- modes and capture ---------------------------------------------------

    def modes(self):
        return PRESETS

    def supported_modes(self):
        """The HX supports the modes of its presets (the ids of PRESETS)."""
        return set(PRESETS)

    def set_up_for_mode(self, mode):
        """Set the HX up for the scan mode: the mode's id is the preset key, and the preset's steps are applied
        to the emitter control (safe idle first, so a mode that turns an emitter on starts from everything off)."""
        preset = PRESETS[mode.id]
        self._sc.ctl.safe_idle()
        apply(self._sc.ctl, preset)

    def emitter_on(self, mode):
        """Turn the mode's emitter on: the laser for a laser mode, the projector for the LED scan."""
        preset = PRESETS[mode.id]
        if has_laser(preset):
            set_laser(self._sc.ctl, preset, True)
        else:
            set_projector(self._sc.ctl, preset, True)

    def emitter_off(self, mode):
        """Turn the mode's emitter off: the laser for a laser mode, the projector for the LED scan."""
        preset = PRESETS[mode.id]
        if has_laser(preset):
            set_laser(self._sc.ctl, preset, False)
        else:
            set_projector(self._sc.ctl, preset, False)

    def leds_off(self, mode):
        set_leds(self._sc.ctl, PRESETS[mode.id], False)

    def leds_on(self, mode):
        set_leds(self._sc.ctl, PRESETS[mode.id], True)

    def start(self, mode):
        self._sc.ctl.safe_idle()     # the emitters are off before the mode's steps turn any of them on
        self._sc.start(mode.trigger_mode)

    def stop(self):
        self._sc.stop()

    def frames(self, timeout=1.0):
        return self._sc.frames(timeout)

    # ---- emitters ------------------------------------------------------------

    @property
    def control(self):
        return self._sc.ctl

    @property
    def ctl(self):
        """The emitter control (scandalous_plugins.drivers.einscan_hx.hid.HxControl): the same object as `control`, named `ctl` to match
        scandalous_plugins.drivers.einscan_hx.device.Scanner.ctl so the app's existing `sc.ctl` usage works unchanged."""
        return self._sc.ctl

    @property
    def cap(self):
        """The UVC capture (scandalous_plugins.drivers.einscan_hx.v4l2.Capture): the frame source the app's live loop reads from."""
        return self._sc.cap

    def forbidden_commands(self):
        return FORBIDDEN

    # ---- buttons -------------------------------------------------------------

    def heartbeat(self):
        return self._sc.ctl.heartbeat()

    # ---- calibration ---------------------------------------------------------

    @property
    def calib(self):
        return paths.CALIB

    def fans(self):
        from .planes import load_fans
        return load_fans(self.calib)

    def reconstructor(self, **kwargs):
        from .recon import LaserReconstructor
        return LaserReconstructor(calib=self.calib, **kwargs)

    def speckle_reconstructor(self, **kwargs):
        from .structured import SpeckleReconstructor
        return SpeckleReconstructor(calib=self.calib, **kwargs)

    # ---- recordings ----------------------------------------------------------

    @property
    def frame_bytes(self):
        from .frames import FRAME_BYTES
        return FRAME_BYTES

    # ---- capabilities the app needs beyond the capture loop ------------------

    def frame_source(self):
        return self._sc.cap

    def apply_mode(self, ctl, preset):
        from .modes import apply
        return apply(ctl, preset)

    def has_laser(self, preset):
        from .modes import has_laser
        return has_laser(preset)

    def set_laser(self, ctl, preset, on):
        from .modes import set_laser
        return set_laser(ctl, preset, on)

    def set_projector(self, ctl, preset, on):
        from .modes import set_projector
        return set_projector(ctl, preset, on)

    def button_poller(self, ctl, on_press):
        from .buttons import ButtonPoller
        return ButtonPoller(ctl, on_press)

    def color_camera(self):
        from .color import ColorCamera
        return ColorCamera.from_calib(self.calib)

    def color_points(self, P, frames, poses, scale=1.0):
        from .color import color_points
        return color_points(P, frames, poses, self.color_camera(), scale=scale)

    def vertex_colors(self, V, P, rgb, seen):
        from .color import vertex_colors
        return vertex_colors(V, P, rgb, seen)
