# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Settings window: the model provider and its API key (app/scandalous.py, scandalous/settings.py).

The key is saved per provider in the user's config folder in a file only the user can read (mode 0600), and is
never shown again after saving (only "a key is set" and its last four characters). An environment variable wins
and the window says so. Opening or saving makes no request to the model; the Test button makes exactly one, and
only when pressed — tested here with a fake provider, no network, no key, no scanner.
"""
import importlib.util
import json
import os
import stat
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtWidgets

from scandalous.files import scanfile as SF
from scandalous import settings as S
from scandalous.interfaces.provider import Answer, Provider

from app_parts import swap

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


def setup_function(fn):
    """Re-establish the `driver`, `modeller` and `exporter` points when a test in another file (test_ext.py's
    `ext._reset()`) cleared the global point registry, so the Main-window tests do not depend on test ordering.
    Re-importing the modules would not re-run their module-level `ext.declare` (the modules are already cached),
    so the points are declared again here."""
    from scandalous import ext
    if "driver" not in ext._POINTS:
        from scandalous.interfaces.driver import ScannerDriver
        ext.declare("driver", ScannerDriver, "fake")
    if "modeller" not in ext._POINTS:
        from scandalous.interfaces import modeller
        ext.declare("modeller", modeller.Modeller, "description", order=("surfaces",))
    if "exporter" not in ext._POINTS:
        from scandalous.interfaces import exporter
        ext.declare("exporter", exporter.Exporter, "step", order=("stl", "script", "report"))


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_settings", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class FakeProvider(Provider):
    """A provider that answers with a fixed line and keeps every request it was given."""
    name = "fake"
    settings = {"key": "FAKE_API_KEY", "model": "fake-model-1", "base_url": "https://fake.example"}
    capabilities = {"pictures": True, "structured_output": True, "tools": True}

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def answer(self, content, schema=None, system=None, **kwargs):
        self.sent.append({"content": content, "schema": schema, "system": system})
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        if isinstance(a, Answer):
            return a
        return Answer(text=a, usage={"input_tokens": 1, "output_tokens": 1},
                      request_id="fake-req-1", stop_reason="end_turn", served_by="fake-model-1")


def pump(n=5):
    for _ in range(n):
        QtWidgets.QApplication.processEvents()


def answered(dlg, seconds=10.0):
    """Wait for the Test button's request to come back. It runs off the UI thread, so a fixed number of events is
    sometimes too few (the test then read the "Testing…" line); the button is enabled again when it is done."""
    import time
    end = time.time() + seconds
    while not dlg._test_btn.isEnabled() and time.time() < end:
        pump()
        time.sleep(0.01)
    pump()


# ---------------------------------------------------------------------------
# scandalous.settings: the key store
# ---------------------------------------------------------------------------

def test_save_key_writes_a_file_only_the_user_can_read(tmp_path):
    cfg = str(tmp_path / "cfg")
    path = S.save_key("fake", "sk-fake-1234567890", cfg)
    assert path == S.key_path("fake", cfg)
    assert open(path).read().strip() == "sk-fake-1234567890"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_save_key_replaces_the_old_key(tmp_path):
    cfg = str(tmp_path / "cfg")
    S.save_key("fake", "sk-old-1111", cfg)
    S.save_key("fake", "sk-new-2222", cfg)
    key, note = S.read_key("fake", env={}, config_dir=cfg)
    assert key == "sk-new-2222" and note == ""
    assert S.remove_key("fake", cfg) is True
    assert S.remove_key("fake", cfg) is False
    key, note = S.read_key("fake", env={}, config_dir=cfg)
    assert key == "" and note == ""


def test_the_environment_variable_wins_over_the_saved_key(tmp_path):
    cfg = str(tmp_path / "cfg")
    S.save_key("fake", "sk-saved-1111", cfg)
    key, note = S.read_key("fake", env={"FAKE_API_KEY": "sk-env-2222"}, config_dir=cfg)
    assert key == "sk-env-2222" and note == "from the environment"


def test_describe_key_says_only_that_a_key_is_set_and_its_last_four(tmp_path):
    cfg = str(tmp_path / "cfg")
    display, set_ = S.describe_key("fake", env={}, config_dir=cfg)
    assert display == "no key" and set_ is False
    S.save_key("fake", "sk-fake-1234567890", cfg)
    display, set_ = S.describe_key("fake", env={}, config_dir=cfg)
    assert display == "a key is set, …ends with 7890" and set_ is True
    assert "sk-fake" not in display and "1234567890" not in display
    display, set_ = S.describe_key("fake", env={"FAKE_API_KEY": "sk-env-2222"}, config_dir=cfg)
    assert "from the environment" in display and set_ is True


def test_an_empty_key_file_is_not_a_key(tmp_path):
    cfg = str(tmp_path / "cfg")
    os.makedirs(os.path.join(cfg, "keys"), exist_ok=True)
    with open(S.key_path("fake", cfg), "w") as f:
        f.write("   \n")
    os.chmod(S.key_path("fake", cfg), 0o600)
    key, note = S.read_key("fake", env={}, config_dir=cfg)
    assert key == "" and note == "the key file is empty"
    display, set_ = S.describe_key("fake", env={}, config_dir=cfg)
    assert display == "no key (the key file is empty)" and set_ is False


def test_a_readable_by_others_key_file_is_noted_without_the_key(tmp_path):
    cfg = str(tmp_path / "cfg")
    S.save_key("fake", "sk-fake-1234567890", cfg)
    os.chmod(S.key_path("fake", cfg), 0o644)
    key, note = S.read_key("fake", env={}, config_dir=cfg)
    assert key == "sk-fake-1234567890" and "chmod 600" in note and "sk-fake" not in note


# ---------------------------------------------------------------------------
# The Settings window: the page is generated from what the provider declares
# ---------------------------------------------------------------------------

def test_the_page_is_generated_from_what_the_provider_declares(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    p = FakeProvider()
    page, get = hxmod.provider_page(p, config_dir=cfg)
    # the fields the provider names: a masked key, the base URL, the model
    edits = page.findChildren(QtWidgets.QLineEdit)
    assert edits[0].echoMode() == QtWidgets.QLineEdit.EchoMode.Password
    assert edits[0].text() == ""                                # a saved key is never shown again
    labels = [l.text() for l in page.findChildren(QtWidgets.QLabel)]
    assert "fake-model-1" in labels and "https://fake.example" in labels
    assert "no key" in " ".join(labels)
    # nothing typed yet: no key, and the base URL is what the provider declared
    assert get() == {"key": "", "base_url": "https://fake.example", "key_set": False}
    edits[0].setText("sk-fake-1234567890")
    assert get()["key"] == "sk-fake-1234567890" and get()["key_set"] is False
    assert edits[0].text() == ""                                # taken: the key is never shown again


def test_the_page_says_when_the_environment_variable_wins(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.setenv("FAKE_API_KEY", "sk-env-2222")
    p = FakeProvider()
    page, get = hxmod.provider_page(p, config_dir=cfg)
    labels = [l.text() for l in page.findChildren(QtWidgets.QLabel)]
    assert any("FAKE_API_KEY is set in the environment" in t and "wins" in t for t in labels)
    assert any("from the environment" in t for t in labels)
    assert get()["key_set"] is True


def test_saving_writes_the_key_with_mode_0600_and_never_shows_it_again(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    p = FakeProvider()
    dlg = hxmod.SettingsDialog(providers=[p], config_dir=cfg)
    page = dlg._tabs.currentWidget()
    edits = page.findChildren(QtWidgets.QLineEdit)
    edits[0].setText("sk-fake-1234567890")
    # saving makes no request to the model
    p.sent.clear()
    dlg._save()
    assert p.sent == []
    path = S.key_path("fake", cfg)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert open(path).read().strip() == "sk-fake-1234567890"
    # the key is never displayed in full again: only "a key is set" and its last four characters
    texts = [w.text() for w in dlg.findChildren(QtWidgets.QLabel)]
    assert any("a key is set, …ends with 7890" in t for t in texts)
    assert "sk-fake-1234567890" not in " ".join(texts)
    assert edits[0].text() == ""                                # the field is cleared: the key is not shown again
    dlg.close()


def test_a_key_can_be_replaced_and_removed(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    S.save_key("fake", "sk-old-1111", cfg)
    p = FakeProvider()
    dlg = hxmod.SettingsDialog(providers=[p], config_dir=cfg)
    page = dlg._tabs.currentWidget()
    edits = page.findChildren(QtWidgets.QLineEdit)
    # replace the saved key
    edits[0].setText("sk-new-2222")
    dlg._save()
    assert S.read_key("fake", env={}, config_dir=cfg)[0] == "sk-new-2222"
    # remove it: the key file goes away, and the page says so
    S.remove_key("fake", cfg)
    dlg = hxmod.SettingsDialog(providers=[p], config_dir=cfg)
    labels = [l.text() for l in dlg._tabs.currentWidget().findChildren(QtWidgets.QLabel)]
    assert "no key" in " ".join(labels)
    assert dlg._getters["fake"]()["key_set"] is False
    dlg.close()


# ---------------------------------------------------------------------------
# The key never lands in a log, a scan file or the settings file
# ---------------------------------------------------------------------------

def test_the_key_is_absent_from_logs_scan_files_and_the_settings_file(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    S.save_key("fake", "sk-fake-1234567890", cfg)
    p = FakeProvider("ok")
    # a test run through the worker: the provider's log would keep every request it was given
    w = hxmod.TestProviderWorker(p, "sk-fake-1234567890", provider_factory=lambda: p)
    got = []
    w.done.connect(lambda k: got.append(k))
    w.run()
    assert got == ["ok"] and len(p.sent) == 1
    # the provider's own log: what was sent and answered
    from scandalous.cad import describe_ai as A
    record = [{"sent": [{"type": "text", "text": "Say ok."}], "answer": "ok", "error": None, "candidates": []}]
    files = A.log_files(record, {"scan": "hx_test"})
    for name, data in files.items():
        assert "sk-fake-1234567890" not in data.decode("utf-8", "replace")
    # a scan file: the key is not a field of it
    scan_path = str(tmp_path / "scan.scandalous")
    SF.save(scan_path, parts=[{"points": np.zeros((10, 3), np.float32), "board": np.zeros(0)}])
    data = SF.load(scan_path)
    assert "sk-fake-1234567890" not in json.dumps(data, default=str)
    # the settings file: it names the chosen implementation per point, not keys
    from scandalous import ext
    ext._reset()
    try:
        ext.declare("fakepoint", Provider, "fake", "Fake", "1.0", lambda: p)
        path = ext.save_settings({"fakepoint": "fake"}, str(tmp_path / "extensions.json"))
        assert "sk-fake-1234567890" not in open(path).read()
    finally:
        ext._reset()


# ---------------------------------------------------------------------------
# The Test button: the only request the window makes, and only when pressed
# ---------------------------------------------------------------------------

def test_opening_and_saving_make_no_request_and_test_makes_exactly_one(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    p = FakeProvider("ok")
    dlg = hxmod.SettingsDialog(providers=[p], provider_factory=lambda: p, config_dir=cfg)
    dlg.show(); pump()
    assert p.sent == []                                         # opening makes no request
    page = dlg._tabs.currentWidget()
    page.findChildren(QtWidgets.QLineEdit)[0].setText("sk-fake-1234567890")
    dlg._save()
    assert p.sent == []                                         # saving makes no request
    page.findChildren(QtWidgets.QLineEdit)[0].setText("sk-fake-1234567890")
    dlg._test()
    answered(dlg)
    assert len(p.sent) == 1 and p.sent[0]["content"] == "Say ok."   # the Test button: exactly one request
    assert "The model answered: ok" in dlg._test_status.text()
    assert os.environ.get("FAKE_API_KEY") is None              # the typed key is not left in the environment
    dlg.close()


def test_the_test_button_reports_the_providers_error(qapp, hxmod, tmp_path, monkeypatch):
    cfg = str(tmp_path / "cfg")
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    p = FakeProvider(RuntimeError("authentication failed"))
    dlg = hxmod.SettingsDialog(providers=[p], provider_factory=lambda: p, config_dir=cfg)
    dlg._test()
    answered(dlg)
    assert "authentication failed" in dlg._test_status.text()
    assert len(p.sent) == 1
    dlg.close()


def test_the_test_button_sends_the_typed_key_to_the_provider(qapp, hxmod, monkeypatch):
    monkeypatch.delenv("FAKE_API_KEY", raising=False)
    seen = {}

    class KeyCheckingProvider(FakeProvider):
        def answer(self, content, schema=None, system=None, **kwargs):
            seen["key"] = os.environ.get("FAKE_API_KEY")
            return super().answer(content, schema=schema, system=system)

    p = KeyCheckingProvider("ok")
    w = hxmod.TestProviderWorker(p, "sk-fake-1234567890", provider_factory=lambda: p)
    w.run()
    assert seen["key"] == "sk-fake-1234567890"                 # the request ran with the typed key
    assert os.environ.get("FAKE_API_KEY") is None              # and it is gone again afterwards


# ---------------------------------------------------------------------------
# A saved key takes effect without restarting, and the old paths still work
# ---------------------------------------------------------------------------

@pytest.fixture()
def win(qapp, hxmod, tmp_path, monkeypatch):
    guard = mock.patch("scandalous_plugins.drivers.einscan_hx.device.Scanner", side_effect=RuntimeError("Scanner must not be opened in tests"))
    guard.start()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(S, "CONFIG_DIR", str(tmp_path / "cfg"))     # the key store: never the real config folder
    w = hxmod.Main(bridge_path=str(tmp_path / "bridge.sock"))
    w.scan_dir, w.record_dir = str(tmp_path / "scans"), str(tmp_path / "recordings")
    yield w
    guard.stop()
    w.close()


def test_saving_a_key_enables_the_model_button_without_a_restart(win):
    scan = {"points": np.zeros((100, 3), np.float32), "board": np.r_[[0, 0, 300.0], [0, 0, 1.0]]}
    win.offer_cad_model(scan, "/tmp/x")
    assert not win.claude_btn.isEnabled() and not win.cad_model_btn.isEnabled()
    assert "Settings" in win.cad_model_btn.toolTip()
    # the key is saved through the store the Settings window uses
    S.save_key("anthropic", "sk-ant-1234567890")
    win._refresh_model_buttons()                                # what the dialog's `changed` signal does
    assert win.claude_btn.isEnabled() and win.cad_model_btn.isEnabled()
    assert win.claude_btn.toolTip() == "" and win.cad_model_btn.toolTip() == ""


def test_the_model_button_stays_off_without_a_key_and_points_to_settings(win):
    scan = {"points": np.zeros((100, 3), np.float32), "board": np.zeros(0)}
    win.offer_cad_model(scan, "/tmp/x")
    assert not win.cad_model_btn.isEnabled() and "marker board" in win.cad_model_btn.toolTip()
    scan = {"points": np.zeros((100, 3), np.float32), "board": np.r_[[0, 0, 300.0], [0, 0, 1.0]]}
    win.offer_cad_model(scan, "/tmp/x")
    assert not win.cad_model_btn.isEnabled() and "Settings" in win.cad_model_btn.toolTip()


def test_the_existing_key_file_and_environment_variable_keep_working(win, tmp_path, monkeypatch):
    # the environment variable still wins
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    win._refresh_model_buttons()
    assert win.model_ready() and win.claude_btn.isEnabled()
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    win._refresh_model_buttons()
    assert not win.model_ready()
    # the hand-made key file still works: scandalous.keys loads it into the environment at start-up
    from scandalous import keys
    env = {}
    path = str(tmp_path / "anthropic_key")
    with open(path, "w") as f:
        f.write("sk-file-1234567890\n")
    os.chmod(path, 0o600)
    assert keys.load_api_key(path, env) == "" and env["ANTHROPIC_API_KEY"] == "sk-file-1234567890"
    # and a key saved by the Settings window turns the features on the same way
    S.save_key("anthropic", "sk-ant-1234567890")
    assert win.model_ready()


def test_settings_is_reached_from_the_options_panel(win, hxmod, monkeypatch):
    assert win.settings_btn is not None and win.settings_btn.text() == "Settings…"
    win.show(); pump()
    # the panel is opened by the gear (Options), as before; Settings lives in it
    win.options_btn.setChecked(True)
    pump()
    assert win.settings_btn.isVisible()
    win.options_btn.setChecked(False)
    pump()
    assert not win.settings_btn.isVisible()
    # the button opens the Settings window
    opened = []

    class FakeDialog:
        def __init__(self, *a, **kw):
            opened.append(1)
            self.changed = mock.Mock()

        def exec(self):
            pass

    swap(monkeypatch, "SettingsDialog", FakeDialog)
    win.open_settings()
    assert opened == [1]
