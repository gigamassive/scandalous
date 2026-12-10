# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scan_mode extension point (scandalous.interfaces.mode): the five built-in modes registered on it, a made-up mode with
its own reconstructor used by the pipeline and a session with no other code changed, the driver's
supported_modes / set_up_for_mode / emitter_on / emitter_off, and the HX driver's byte-for-byte HID steps.

The safety contract is unchanged: FORBIDDEN is EE, EF, F3, F6 and every emitter path ends in safe idle.
"""
import unittest.mock as mock

import numpy as np
import pytest

import scandalous_plugins.drivers.einscan_hx as hx_mod

from scandalous import ext, pipeline
from scandalous.interfaces import mode as scan_mode
from scandalous.interfaces.driver import ScannerDriver
from fake_driver import FakeDriver
from scandalous.scanning.scan import HandheldSession
from scandalous_plugins.drivers.einscan_hx import HxDriver
from scandalous_plugins.drivers.einscan_hx.modes import PRESETS


# ---- the point and the built-ins --------------------------------------------

def test_the_scan_mode_point_is_declared_with_the_five_built_ins():
    """The `scan_mode` point is declared through scandalous/ext.py with the ScanMode interface; the five built-ins are
    registered on it, the laser scan is the default, and each answers the facts the code asks of it."""
    info = ext._POINTS["scan_mode"]
    assert info["interface"] is scan_mode.ScanMode and info["default"] == "laser"
    entries = {e["name"]: e for e in ext.list_implementations("scan_mode", settings={})}
    assert set(entries) == {"preview", "preview_led", "laser", "handheld", "led_scan"}
    assert entries["laser"]["chosen"] and entries["laser"]["display"] == "Laser scan (static)"
    for name in entries:
        assert entries[name]["source"] == "folder" and entries[name]["broken"] is None
        assert type(scan_mode.get_mode(name)).__module__ == f"scandalous_plugins.modes.{name}"

    m = scan_mode.modes()
    assert list(m) == ["preview", "preview_led", "laser", "handheld", "led_scan"]     # the app's display order
    assert m["preview"].reconstructor is None and m["preview"].emitter == "none"
    assert m["preview_led"].reconstructor is None and m["preview_led"].emitter == "laser"
    assert m["laser"].emitter == "laser" and m["laser"].brightness and not m["laser"].handheld
    assert m["handheld"].emitter == "laser" and m["handheld"].handheld and m["handheld"].skippable
    assert m["led_scan"].emitter == "projector" and m["led_scan"].handheld and m["led_scan"].keeps_reconstructor
    assert m["laser"].emitter_on == "Laser on" and m["led_scan"].emitter_off == "Projector off"
    # the reconstructor is a fresh object each time it is asked for
    assert m["laser"].reconstructor is not m["laser"].reconstructor
    assert isinstance(scan_mode.get_scan_mode(settings={}), scan_mode.ScanMode)


def test_register_mode_refuses_a_non_mode_and_a_duplicate():
    class NotAMode:
        pass
    with pytest.raises(TypeError):
        scan_mode.register_mode(NotAMode())
    with pytest.raises(ValueError, match="already registered"):
        scan_mode.register_mode(type("Again", (scan_mode.ScanMode,), {"id": "laser", "name": "x", "version": "1.0"})())


# ---- a made-up mode used by the pipeline and a session ----------------------

class _MadeUpRecon:
    """A reconstructor with no markers and no rig: it returns one fixed point per frame, so a session can run it
    with the marker tracking stubbed out."""
    takes_known_markers = False
    rig = None

    def __call__(self, mono):
        return np.array([[1.0, 2.0, 450.0]], np.float32), {"points": 1}


class _MadeUpMode(scan_mode.ScanMode):
    id, name, version = "madeup", "Made-up mode", "0.1"
    emitter, handheld, brightness, skippable, keeps_reconstructor = "laser", False, False, False, False
    emitter_on, emitter_off = "On", "Off"

    @property
    def reconstructor(self):
        return _MadeUpRecon()


def test_a_made_up_mode_is_used_by_the_pipeline_and_a_session_with_no_other_code_changed(monkeypatch):
    """Register a mode on the point; `pipeline.reconstruct` returns its reconstructor and a session runs it.
    Nothing in the pipeline or the session is changed to know about the mode."""
    mode = scan_mode.register_mode(_MadeUpMode())
    try:
        # the pipeline looks the mode up in the registry by id and builds its reconstructor
        recon = pipeline.reconstruct("madeup")
        assert isinstance(recon, _MadeUpRecon)
        # a session uses the reconstructor: with marker tracking stubbed, it reconstructs the frame
        monkeypatch.setattr("scandalous.scanning.scan.stereo_left_right", lambda mono: (np.zeros((4, 4)), np.zeros((4, 4))))
        monkeypatch.setattr("scandalous.scanning.scan.triangulate", lambda rig, l, r: np.array([[0, 0, 450.0]] * 6))
        s = HandheldSession(recon=recon)
        monkeypatch.setattr(s.map, "update", lambda M: (True, np.eye(3), np.zeros(3), 6, 0.05))
        W, info = s.process((np.zeros((4, 4)), np.zeros((4, 4))), 0)
        assert info["points"] == 1 and W.shape == (1, 3)
        # the point's registry knows it too (listed, and selectable as the chosen mode)
        entries = {e["name"]: e for e in ext.list_implementations("scan_mode", settings={})}
        assert entries["madeup"]["source"] == "code" and entries["madeup"]["broken"] is None
        assert scan_mode.get_scan_mode(settings={"scan_mode": "madeup"}) is mode
    finally:
        ext._CODE["scan_mode"].pop("madeup", None)


def test_reconstruct_of_a_preview_is_none_and_an_unknown_mode_raises():
    assert pipeline.reconstruct("preview") is None
    with pytest.raises(KeyError, match="unknown scan mode"):
        pipeline.reconstruct("no-such-mode")


# ---- the driver: which modes it supports and sets up for one ----------------

def test_the_fake_driver_supports_every_builtin_mode_and_sets_up_for_one():
    d = FakeDriver()
    assert d.supported_modes() == set(scan_mode.modes()) == set(PRESETS)
    m = scan_mode.get_mode("laser")
    d.set_up_for_mode(m)
    # safe idle first, then the preset's own steps, in order
    names = [c[0] for c in d.ctl.calls]
    assert names[0] == "safe_idle"
    assert names[1:] == [method for method, _ in PRESETS["laser"].steps]
    # emitter on/off: the laser's own step for a laser mode
    d.ctl.calls.clear()
    d.emitter_on(m)
    assert d.ctl.calls == [("laser_work_mode", (4,))]
    d.emitter_off(m)
    assert d.ctl.calls[-1] == ("laser_work_mode", (1,))
    # the projector for the LED scan
    p = scan_mode.get_mode("led_scan")
    d.ctl.calls.clear()
    d.emitter_on(p)
    assert d.ctl.calls == [("projector_control", (3,))]
    d.emitter_off(p)
    assert d.ctl.calls[-1] == ("projector_control", (1,))
    # a preview has no emitter: untouched
    d.ctl.calls.clear()
    d.emitter_on(scan_mode.get_mode("preview"))
    d.emitter_off(scan_mode.get_mode("preview"))
    assert d.ctl.calls == []
    # the fake driver has no LEDs of its own: the pause's LED switch does nothing
    d.leds_off(p); d.leds_on(p)
    d.leds_off(scan_mode.get_mode("preview")); d.leds_on(scan_mode.get_mode("preview"))
    assert d.ctl.calls == []


def test_fake_driver_implements_the_new_driver_methods():
    d = FakeDriver()
    for name in ("supported_modes", "set_up_for_mode", "emitter_on", "emitter_off"):
        assert callable(getattr(d, name))
    assert issubclass(FakeDriver, ScannerDriver) and issubclass(HxDriver, ScannerDriver)


# ---- the HX driver's HID steps are byte-for-byte what PRESETS sent ----------

def test_the_hx_driver_sends_the_preset_steps_for_each_mode():
    """For every built-in mode, `HxDriver.set_up_for_mode` sends the same HID steps, in the same order, with the
    same arguments, as `modes.apply(ctl, PRESETS[mode.id])` did before — safe idle first. (Scanner is patched, so
    no hardware is opened.)"""
    for key, mode in scan_mode.modes().items():
        calls = []

        class Ctl:
            def __getattr__(self, name):
                def _noop(*a, **k):
                    calls.append((name, a))
                return _noop

        class Sc:
            def __init__(self, hid_path=None, video_path=None):
                self.ctl = Ctl()

            def start(self, trigger_mode):
                pass

            def stop(self):
                pass

            def close(self):
                pass

        with mock.patch.object(hx_mod.device, "Scanner", Sc):
            d = HxDriver()
            with d:
                assert d.supported_modes() == set(PRESETS)
                d.set_up_for_mode(mode)
                # the driver's steps are exactly the preset's steps, preceded by safe idle
                assert calls[0] == ("safe_idle", ())
                assert calls[1:] == [(method, args) for method, args in PRESETS[key].steps]
                # a pause turns the white LEDs the mode flashes off, and a resume sets them as the preset did
                leds = [(method, args) for method, args in PRESETS[key].steps
                        if method in ("mono_strobe_mode", "color_strobe_mode")]
                calls.clear()
                d.leds_off(mode)
                assert calls == [(method, (1,)) for method, _ in leds]
                calls.clear()
                d.leds_on(mode)
                assert calls == leds
    assert [m for m, _ in PRESETS["led_scan"].steps if m.endswith("strobe_mode")] == ["color_strobe_mode", "mono_strobe_mode"]
    assert [m for m, _ in PRESETS["handheld"].steps if m.endswith("strobe_mode")] == ["mono_strobe_mode"]


# ---- the safety contract is unchanged ---------------------------------------

def test_forbidden_is_unchanged_and_every_emitter_path_ends_in_safe_idle():
    from scandalous_plugins.drivers.einscan_hx.hid import FORBIDDEN
    assert FORBIDDEN == {0xEE, 0xEF, 0xF3, 0xF6}
    d = FakeDriver(frames_per_capture=1)
    assert d.forbidden_commands() == FORBIDDEN
    with d:
        for mode in scan_mode.modes().values():
            d.ctl.calls.clear()
            d.set_up_for_mode(mode)
            d.emitter_on(mode)
            d.start(PRESETS[mode.id])
            list(d.frames(timeout=0.0))
            d.stop()
            assert d.ctl.calls[-1] == ("safe_idle", ())     # the capture ended in safe idle
    assert d.ctl.calls[-1] == ("safe_idle", ())             # close ends in safe idle too
