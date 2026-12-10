# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scanner driver interface (scandalous.interfaces.driver), the registry on the `driver` extension point, and the fake driver
(plugins/drivers/fake.py): open, start a capture, read the frames, stop — and the emitter safety contract on every path,
including a failure mid-capture."""
import numpy as np
import pytest

from scandalous import ext
from scandalous.interfaces.driver import EmitterLocked, ScannerDriver, get_driver
from fake_driver import FakeDriver
from scandalous.scanning.frames import FRAME_BYTES, FrameKind
from scandalous_plugins.drivers.einscan_hx import HxDriver
from scandalous_plugins.drivers.einscan_hx.modes import PRESETS


def test_fake_driver_implements_the_whole_interface():
    """The fake driver is a ScannerDriver: every abstract method is provided."""
    assert issubclass(FakeDriver, ScannerDriver)
    assert issubclass(HxDriver, ScannerDriver)
    d = FakeDriver()
    for name in ("probe", "info", "close", "modes", "start", "stop", "frames", "forbidden_commands",
                 "heartbeat", "fans", "reconstructor"):
        assert callable(getattr(d, name))
    for prop in ("control", "calib", "frame_bytes"):
        assert isinstance(getattr(type(d), prop), property)


def test_fake_driver_open_start_read_frames_stop():
    """The acceptance path: open the fake driver, start a capture, read its frames, stop it."""
    with FakeDriver(frames_per_capture=5) as d:
        assert d.probe()
        assert d.info()["firmware"] == "fake"
        d.start(PRESETS["preview"])
        frames = list(d.frames(timeout=0.0))
        assert len(frames) == 5
        seqs = [f[0] for f in frames]
        assert seqs == [0, 1, 2, 3, 4]
        for seq, ts, kind, images in frames:
            assert kind is FrameKind.MONO
            a, b = images
            assert a.shape == (1024, 1280) and b.shape == (1024, 1280)
            assert (a == 10).all() and b.dtype == np.uint8
        d.stop()
    # after close the capture is over: no more frames
    assert list(d.frames(timeout=0.0)) == []


def test_fake_driver_emits_frames_are_colour_marked_for_emitting_modes():
    """A mode that turns emitters on (the LED scan) plays colour frames; a no-light mode plays mono."""
    with FakeDriver(frames_per_capture=1) as d:
        d.start(PRESETS["preview"])
        _, _, kind, _ = next(d.frames())
        assert kind is FrameKind.MONO
    with FakeDriver(frames_per_capture=1) as d:
        d.start(PRESETS["led_scan"])
        _, _, kind, (bayer,) = next(d.frames())
        assert kind is FrameKind.COLOR and bayer.shape == (1024, 1280)


def test_fake_driver_frames_are_valid_hx_frames_for_a_recording():
    """A recording of the fake driver is a stream of frame_bytes chunks that replay as the same frames."""
    from scandalous.scanning.frames import split_frame
    d = FakeDriver(frames_per_capture=2)
    with d:
        d.start(PRESETS["preview"])
        frames = list(d.frames())
    raw = b"".join(d.raw_bufs)
    assert len(raw) == len(d.raw_bufs) * d.frame_bytes      # a recording: chunks of exactly frame_bytes
    for i, (seq, ts, kind, imgs) in enumerate(frames):
        kind2, imgs2 = split_frame(d.raw_bufs[i])
        assert kind2 is kind and all((a == b).all() for a, b in zip(imgs, imgs2))


def test_emitters_stay_locked_until_unlocked_on_purpose():
    d = FakeDriver()
    with pytest.raises(EmitterLocked):
        d.control.unlock_emitters()
    assert not d.control.emitters_unlocked
    d.control.unlock_emitters(yes=True)
    assert d.control.emitters_unlocked


def test_driver_declares_the_commands_it_must_never_send():
    """The forbidden set is exactly the HX's (reboot, FPGA reset, firmware update, user-area write), and the
    transport refuses it."""
    from scandalous_plugins.drivers.einscan_hx.hid import FORBIDDEN
    d = FakeDriver()
    assert d.forbidden_commands() == FORBIDDEN == {0xEE, 0xEF, 0xF3, 0xF6}
    with pytest.raises(RuntimeError, match="forbidden"):
        d.control.transact(0xEE)
    with pytest.raises(RuntimeError, match="forbidden"):
        d.control.transact(0xF6)


def test_every_path_that_starts_emitters_ends_in_safe_idle():
    """start() begins from safe idle, and stop() ends in safe idle: the last call of a normal capture is safe_idle."""
    d = FakeDriver(frames_per_capture=2)
    with d:
        d.start(PRESETS["laser"])
        list(d.frames())
        assert d.ctl.calls[-1] == ("safe_idle", ())
        d.stop()
        assert d.ctl.calls[-1] == ("safe_idle", ())
    # close() ends in safe idle too
    assert d.ctl.calls[-1] == ("safe_idle", ())


def test_a_driver_that_fails_mid_capture_still_ends_in_safe_idle():
    """The acceptance path: a capture that raises mid-capture still ends in safe idle, on both the explicit stop
    and the close of the context manager."""
    d = FakeDriver(frames_per_capture=4, fail_at=2)
    with d:
        d.start(PRESETS["laser"])
        with pytest.raises(RuntimeError, match="failed at frame 2"):
            list(d.frames())
        d.stop()
        assert d.ctl.calls[-1] == ("safe_idle", ())
    assert d.ctl.calls[-1] == ("safe_idle", ())
    assert not d.opened


def test_close_is_idempotent():
    d = FakeDriver()
    with d:
        pass
    d.close()
    d.close()
    assert d.ctl.calls.count(("safe_idle", ())) == 1      # the stop on exit; a repeated close does nothing


def _only_the_fake(monkeypatch):
    """As on a machine with no scanner driver: no entry points, and only the fake in the drivers folder."""
    found = ext._folder_plugins
    monkeypatch.setattr(ext, "_entry_points", lambda point, fake=None: [])
    monkeypatch.setattr(ext, "_folder_plugins", lambda point: [(n, p) for n, p in found(point) if n != "einscan_hx"])


def test_registry_registers_in_code_and_discovers_the_fake(monkeypatch):
    """The `driver` point: the fake is the built-in default (registered in code), so the app runs with no driver
    plugin installed; the HX joins through the entry-point group when the package is installed."""
    _only_the_fake(monkeypatch)
    entries = {e["name"]: e for e in ext.list_implementations("driver", settings={})}
    assert entries["fake"]["source"] == "folder" and entries["fake"]["chosen"]
    assert entries["fake"]["display"] == "Fake (synthetic frames)" and entries["fake"]["version"] == "1.0"
    assert type(get_driver(settings={})).__module__ == "scandalous_plugins.drivers.fake"
    assert entries["fake"]["broken"] is None
    assert isinstance(get_driver(settings={}), FakeDriver)
    assert isinstance(get_driver(settings={"driver": "fake"}), FakeDriver)
    # a broken choice falls back to the built-in
    ext.register("driver", "broken", "Broken", "0.1", _boom)
    assert isinstance(ext.get("driver", settings={"driver": "broken"}), FakeDriver)
    assert "Broken (broken)" in ext.broken_notes("driver")
    ext._CODE["driver"].pop("broken")


def test_registry_discovers_drivers_through_the_entry_point_group():
    """A driver shipped as a plugin joins through the entry-point group `scandalous.driver` (the `fake` parameter
    stands in for the importlib.metadata scan, as in tests/test_ext.py)."""
    class PluginDriver(FakeDriver):
        pass
    fake = [("plugin", PluginDriver), ("bad", _boom)]
    entries = {e["name"]: e for e in ext.list_implementations("driver", settings={}, fake=fake)}
    assert entries["plugin"]["source"] == "entry-point" and entries["plugin"]["broken"] is None
    assert "RuntimeError" in entries["bad"]["broken"]
    assert "bad" in ext.broken_notes("driver", fake=fake)
    assert type(ext.get("driver", settings={"driver": "plugin"}, fake=fake)) is PluginDriver
    assert isinstance(ext.get("driver", settings={"driver": "bad"}, fake=fake), FakeDriver)


def test_get_driver_falls_back_to_the_builtin_fake(monkeypatch):
    """No driver installed, an unknown name or a broken one: the built-in fake driver (the app runs without a real
    driver)."""
    _only_the_fake(monkeypatch)
    assert isinstance(get_driver(settings={}), FakeDriver)
    assert isinstance(get_driver(settings={"driver": "no-such-driver"}), FakeDriver)


def test_the_one_installed_driver_is_the_scanner_without_any_setting(monkeypatch):
    """Installing a driver is enough: with nothing chosen and exactly one working driver installed, get_driver()
    gives that one. A choice in the settings still wins, a broken plugin does not count, and with two installed and
    no choice it stays the fake (the app cannot guess)."""
    class One(FakeDriver):
        pass

    class Two(FakeDriver):
        pass
    _only_the_fake(monkeypatch)
    monkeypatch.setattr(ext, "_entry_points", lambda point, fake=None: [("one", One), ("bad", _boom)])
    assert type(get_driver(settings={})) is One
    assert type(get_driver(settings={"driver": "fake"})) is FakeDriver
    monkeypatch.setattr(ext, "_entry_points", lambda point, fake=None: [("one", One), ("two", Two)])
    assert type(get_driver(settings={})) is FakeDriver
    assert type(get_driver(settings={"driver": "two"})) is Two


def test_an_installed_entry_point_is_built_not_just_loaded(monkeypatch):
    """An entry point names the driver class. The registry loads it and builds it: get() returns an instance (it
    returned the class itself, so `get_driver().supported_modes()` failed for every installed plugin)."""
    import importlib.metadata

    class Plugin(FakeDriver):
        pass
    ep = type("EP", (), {"name": "plugin", "load": lambda self: Plugin})()
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [ep] if group == "scandalous.driver" else [])
    d = get_driver(settings={"driver": "plugin"})
    assert type(d) is Plugin and d.supported_modes() is not None


def test_hx_driver_delegates_to_the_scanner_and_keeps_safety():
    """The HX driver speaks the interface on top of scandalous_plugins.drivers.einscan_hx.device.Scanner: start begins from safe idle, and close
    ends in safe idle even when the capture failed. (Scanner and the device search are patched, so no hardware is opened
    and a scanner that happens to be plugged in changes nothing.)"""
    import unittest.mock as mock

    import scandalous_plugins.drivers.einscan_hx.device as hx_dev
    import scandalous_plugins.drivers.einscan_hx.hid as hx_hid
    import scandalous_plugins.drivers.einscan_hx.v4l2 as hx_v4l2

    calls = []

    class Ctl:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a))

    class Sc:
        ctl, cap = Ctl(), mock.Mock()

        def __init__(self, hid_path=None, video_path=None):
            pass

        def info(self):
            return {"firmware": "hx"}

        def start(self, trigger_mode):
            calls.append(("start", (trigger_mode,)))

        def stop(self):
            calls.append(("stop", ()))

        def close(self):
            calls.append(("close", ()))

        def frames(self, timeout=1.0):
            return iter(())

    with mock.patch.object(hx_dev, "Scanner", Sc):
        d = HxDriver()
        with mock.patch.object(hx_hid, "find_hidraw", lambda: None), mock.patch.object(hx_v4l2, "find_video", lambda: None):
            assert d.probe() is False      # nothing plugged in
        with mock.patch.object(hx_hid, "find_hidraw", lambda: "/dev/hidraw-none"), \
                mock.patch.object(hx_v4l2, "find_video", lambda: None):
            assert d.probe() is False      # the control side alone is not a scanner
        with mock.patch.object(hx_hid, "find_hidraw", lambda: "/dev/hidraw-none"), \
                mock.patch.object(hx_v4l2, "find_video", lambda: "/dev/video-none"):
            assert d.probe() is True       # both sides found; probing opens neither
        with d:
            assert d.info() == {"firmware": "hx"}
            assert d.modes() is PRESETS
            assert d.frame_bytes == FRAME_BYTES
            assert d.calib.endswith("calib")
            d.start(PRESETS["preview"])
            names = [c[0] for c in calls]
            assert names.index("safe_idle") < names.index("start")     # idle first, then the capture
            d.stop()
            names = [c[0] for c in calls]
            assert names.index("stop") > names.index("start")
        assert calls[-1] == ("close", ())
        # a failure mid-capture: close still stops (safe idle) and closes
        calls.clear()
        d2 = HxDriver()
        with d2:
            d2.start(PRESETS["preview"])
            d2.stop()
            d2._sc.stop = mock.Mock(side_effect=RuntimeError("device gone"))
            d2.close()
        assert ("stop", ()) in calls and calls[-1] == ("close", ())


def test_the_hx_driver_is_a_plugin_folder_with_no_install_step(monkeypatch):
    """The HX driver is found in plugins/drivers/einscan_hx/ by the folder loader: no package of its own, no entry
    point. With nothing chosen it is the scanner, because it is the one scanner driver present."""
    import pathlib
    repo = pathlib.Path(__file__).resolve().parent.parent
    folder = repo / "plugins" / "drivers" / "einscan_hx"
    assert (folder / "__init__.py").is_file() and not (folder / "pyproject.toml").exists()
    assert not (repo / "hx_driver").exists()
    assert "hx_driver" not in (repo / "pyproject.toml").read_text() + (repo / "tools" / "install.sh").read_text()
    monkeypatch.setattr(ext, "_entry_points", lambda point, fake=None: [])
    entries = {e["name"]: e for e in ext.list_implementations("driver", settings={})}
    assert entries["einscan_hx"] == {"name": "einscan_hx", "display": "EinScan HX", "version": "1.0",
                                     "source": "folder", "chosen": True, "broken": None}      # listed as what is in use
    assert type(get_driver(settings={})) is HxDriver
    assert isinstance(get_driver(settings={"driver": "fake"}), FakeDriver)


def _boom():
    raise RuntimeError("constructor blew up")


def test_the_driver_interface_is_in_the_interfaces_folder_and_the_fake_is_a_plugin_file():
    import pathlib
    repo = pathlib.Path(__file__).resolve().parent.parent
    assert (repo / "scandalous" / "interfaces" / "driver.py").is_file() and (repo / "plugins" / "drivers" / "fake.py").is_file()
    assert not (repo / "scandalous" / "driver.py").exists() and not (repo / "scandalous" / "drivers").exists()
    assert not [c for c in ScannerDriver.__subclasses__() if c.__module__.startswith("scandalous.")]
