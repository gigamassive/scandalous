# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Mode presets, replayed from the HID sequences of the vendor's software.

Each preset is a list of (method_name, args). `emits` marks presets that turn on a laser, LED or projector.
"""
from dataclasses import dataclass, field


@dataclass
class Preset:
    name: str
    steps: list = field(default_factory=list)
    trigger_mode: int = 2
    emits: bool = False
    ready: bool = True          # False = pipeline not implemented yet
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
    ], trigger_mode=1, emits=True, ready=True, note="Lasers on (class 2 line lasers): keep them away from eyes. "
       "Hold the scanner still; points accumulate in the 3D view."),
    "handheld": Preset("Laser scan (handheld, markers)", [
        ("device_light_time_us", (1, 10000)),
        ("device_luminance", (1, 100)),
        ("laser_work_mode", (4,)),
        ("mono_strobe_mode", (2,)),
        ("scan_trigger_period_us", (18000,)),
    ], trigger_mode=1, emits=True, ready=True, note="Lasers on (class 2 line lasers): keep them away from eyes. "
       "Put the object on the marker board, hold the scanner about 45 cm away and sweep slowly; keep markers in view."),
    "led_scan": Preset("LED structured-light scan", [
        ("strobe_luminance", (100, 100, 0)),
        ("device_light_time_us", (2, 1800)),
        ("projector_brightness", (3,)),
        ("projector_control", (3,)),
        ("color_strobe_mode", (3,)),
        ("device_luminance", (2, 100)),
        # Not in the vendor's recipe: the mono LED ring. The markers are retroreflective and the projector sits beside
        # the left camera, so without the ring the right camera finds 0-4 of them and nothing is tracked.
        ("led_strobe_light_time_us", (0, 1500)),
        ("mono_strobe_mode", (2,)),
    ], trigger_mode=3, emits=True, ready=True, note="Projector on (structured-light speckle). Put the object on the "
       "marker board, hold the scanner about 45 cm away and sweep slowly; keep markers in view."),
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


LED_STEPS = ("mono_strobe_mode", "color_strobe_mode")


def set_leds(ctl, preset, on):
    """The white LEDs the preset flashes (the ring beside the mono cameras, the colour LED): off, or back to the
    preset's own modes. A paused scan turns them off with its laser or projector."""
    for method, args in preset.steps:
        if method in LED_STEPS:
            getattr(ctl, method)(args[0] if on else 1)


def has_laser(preset):
    """True for presets that switch a laser on (the brightness steps are laser power)."""
    return any(method == "laser_work_mode" for method, _ in preset.steps)
