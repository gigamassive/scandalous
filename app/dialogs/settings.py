# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Settings window: the AI model and its key, and which plugin does each job."""
import os

from PySide6 import QtCore, QtWidgets

from scandalous import settings as SETTINGS



# --- Settings: the model provider and its key, from the app ----------------

def model_key_in_force(provider, env=None, config_dir=None):
    """Whether the provider's model features are on: an environment variable for it, or a saved key.
    The key itself is never read into anything but the provider's own environment for the request."""
    env = os.environ if env is None else env
    key = provider.settings.get("key")
    if key and env.get(key):
        return True
    saved, _note = SETTINGS.read_key(provider.name, env=env, config_dir=config_dir)
    return bool(saved)


class TestProviderWorker(QtCore.QThread):
    """The Settings window's Test button: exactly one small request to the provider, off the UI thread.

    The key typed (or saved) goes into the environment of this request only, and is removed again before the
    worker ends — on success and on failure alike. `provider_factory` is how the provider is built (a test
    stands a fake in for it); the default builds the real one from the environment."""
    done = QtCore.Signal(str)          # "ok" or "error"
    message = QtCore.Signal(str)       # what the provider said: the answer, or its error

    def __init__(self, provider, key, base_url=None, provider_factory=None, parent=None):
        super().__init__(parent)
        self._provider, self._key, self._base_url = provider, key, base_url
        self._factory = provider_factory or (lambda: provider)
        self._env_key = self._env_base = None

    def run(self):
        try:
            if self._key:
                self._env_key = self._provider.settings.get("key")
                os.environ[self._env_key] = self._key
            if self._base_url:
                self._env_base = "ANTHROPIC_BASE_URL"
                os.environ[self._env_base] = self._base_url
            p = self._factory()
            ans = p.answer("Say ok.", schema={"type": "object",
                                              "properties": {"ok": {"type": "boolean"}},
                                              "required": ["ok"]})
            self.message.emit("The model answered: " + (ans.text or "").strip()[:200])
            self.done.emit("ok")
        except Exception as exc:
            self.message.emit("%s: %s" % (type(exc).__name__, exc))
            self.done.emit("error")
        finally:
            for name, value in ((self._env_key, self._key), (self._env_base, self._base_url)):
                if name:
                    os.environ.pop(name, None)


def provider_page(provider, config_dir=None):
    """One Settings page for a model provider, generated from what the implementation declares in `settings`.

    -> (page widget, get) where get() -> {"key": typed key ("" when untouched), "base_url": the provider's
    declared base URL, "key_set": whether a key is in force (environment or saved)}. The key field is masked
    and starts empty: a saved key is only reported as "a key is set, …ends with 1234", never shown again. The
    model and base URL are shown as read-only labels (what the provider declares). When the provider's key
    variable is already in the environment, the page says so: the variable wins over the saved key."""
    page = QtWidgets.QWidget()
    lay = QtWidgets.QFormLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    if provider.settings.get("key"):
        key_edit = QtWidgets.QLineEdit()
        key_edit.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        key_edit.setPlaceholderText("leave empty to keep the saved key")
        lay.addRow(f"{getattr(provider, 'display', None) or provider.name} API key", key_edit)
    else:
        key_edit = None
    base_url = str(provider.settings.get("base_url", ""))
    if base_url:
        lay.addRow("Base URL", QtWidgets.QLabel(base_url))
    if provider.settings.get("model"):
        lay.addRow("Model", QtWidgets.QLabel(str(provider.settings.get("model"))))
    key_note = QtWidgets.QLabel(SETTINGS.describe_key(provider.name, config_dir=config_dir)[0])
    key_note.setWordWrap(True)
    key_note.setStyleSheet("color:#777;font-size:11px")
    lay.addRow(key_note)
    env_note = QtWidgets.QLabel("")
    env_note.setWordWrap(True)
    env_note.setStyleSheet("color:#777;font-size:11px")
    lay.addRow(env_note)
    env_key = provider.settings.get("key")
    if env_key and os.environ.get(env_key):
        env_note.setText(f"{env_key} is set in the environment: it wins over the saved key.")

    def get():
        out = {"key": key_edit.text().strip() if key_edit is not None else "",
               "base_url": base_url,
               "key_set": model_key_in_force(provider, config_dir=config_dir)}
        if out["key"]:
            key_edit.setText("")                                 # the key is taken: it is never shown again
        return out

    return page, get


def apply_components(choices, rescan=False):
    """Make the choices now (no window to ask whether a scan is running): scan the folders again if asked, save the
    choices. Returns what to tell the user."""
    from scandalous import ext
    if rescan:
        ext.rescan()
    try:
        ext.choose(choices)
    except ValueError as e:
        return str(e)
    return "Plugin folders read again." if rescan and not choices else "Saved." if choices else ""


class ComponentsPage(QtWidgets.QWidget):
    """Every extension point with the implementations found for it: one row per point, a box to choose from. A
    plugin that does not load is in the box greyed out, with its error under the row, and cannot be chosen. The
    button reads the plugin folders again, so a plugin added or edited while the app runs shows up.

    `apply(choices, rescan)` makes the change and returns what to tell the user: the window's waits for a running
    scan or job to end. `current()` gives what is in use for a point when that is not what the settings file says
    (the window's scan mode)."""

    GROUPS = ("Scanner", "From a scan to a mesh", "CAD model")     # the headings, in the order a scan goes through them

    def __init__(self, apply=None, current=None, parent=None):
        super().__init__(parent)
        self._apply = apply or apply_components
        self._current = current or dict
        self.boxes, self.errors, self.headings = {}, {}, []
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel("Each job in the app is done by a plugin, and another can be put in its place. "
                                 "The app works as it is: most people change nothing here.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self._form = QtWidgets.QFormLayout()
        lay.addLayout(self._form)
        self.rescan_btn = QtWidgets.QPushButton("Read the plugin folders again")
        self.rescan_btn.setToolTip("Picks up a plugin added or edited while the app runs:\n" + "\n".join(self.folders()))
        self.rescan_btn.clicked.connect(self.rescan)
        self.status = QtWidgets.QLabel("A change is used by the next scan, model or export. No restart.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#777;font-size:11px")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.rescan_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addStretch(1)
        self.refresh()

    @staticmethod
    def folders():
        from scandalous import ext
        return list(ext.PLUGIN_DIRS)

    def in_use(self, point):
        """The name in use for a point: what the window says, else the choice, else the default when the choice
        does not load."""
        from scandalous import ext
        name = self._current().get(point) or ext.chosen(point)
        working = [e["name"] for e in ext.list_implementations(point) if not e["broken"]]
        return name if name in working else ext._POINTS[point]["default"]

    def refresh(self):
        """Fill the rows from what is installed now."""
        from scandalous import ext
        while self._form.rowCount():
            self._form.removeRow(0)
        self.boxes, self.errors, self.headings = {}, {}, []
        titles, groups = ext.points(), ext.groups()
        for group in [g for g in self.GROUPS if g in groups] + [g for g in groups if g not in self.GROUPS]:
            self.headings.append(group)
            heading = QtWidgets.QLabel(f"<b>{group}</b>")
            heading.setContentsMargins(0, 8 if self._form.rowCount() else 0, 0, 0)
            self._form.addRow(heading)
            for point in groups[group]:
                self._row(point, titles[point])

    def _row(self, point, title):
        """One point's row: its title, and a box of the implementations found for it."""
        from scandalous import ext
        box, bad = QtWidgets.QComboBox(), []
        for e in ext.list_implementations(point):
            version = "" if e["version"] in (None, "unknown") else f" ({e['version']})"
            box.addItem(f"{e['display'] or e['name']}{version}" + (" (does not load)" if e["broken"] else ""), e["name"])
            if e["broken"]:
                box.model().item(box.count() - 1).setEnabled(False)
                bad.append(f"{e['name']}: {e['broken']}")
        box.setCurrentIndex(max(box.findData(self.in_use(point)), 0))
        cell = QtWidgets.QVBoxLayout()
        cell.addWidget(box)
        err = QtWidgets.QLabel("\n".join(bad))
        err.setWordWrap(True)
        err.setStyleSheet("color:#c33;font-size:11px")
        err.setVisible(bool(bad))
        cell.addWidget(err)
        self._form.addRow(title, cell)
        self.boxes[point], self.errors[point] = box, err

    def choices(self):
        """What the user changed: {point: name} for every row that no longer shows what is in use."""
        return {point: box.currentData() for point, box in self.boxes.items()
                if box.currentData() and box.currentData() != self.in_use(point)}

    def rescan(self):
        """Read the plugin folders again and show what is there now."""
        self.status.setText(self._apply({}, True) or "Plugin folders read again.")
        self.refresh()

    def save(self):
        """Hand the changed rows to `apply`; returns what it said ("" when nothing changed)."""
        choices = self.choices()
        if not choices:
            return ""
        note = self._apply(choices, False)
        self.status.setText(note)
        return note


class SettingsDialog(QtWidgets.QDialog):
    """The Settings window: the components (every extension point, and which implementation of each is in use) and
    the model provider.

    For the provider: fill in what it says it needs (key, model, base URL). The key is masked, saved in a file
    only the user can read, and never shown again after saving. Opening or saving makes no request to the model;
    the Test button makes exactly one, and only when pressed (it costs money). A saved change takes effect without
    restarting: `changed` is emitted when the window is saved."""
    changed = QtCore.Signal()          # a key was saved or removed: the window re-checks which features are on

    def __init__(self, parent=None, providers=None, provider_factory=None, config_dir=None, apply_components=None,
                 current_components=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(460)
        from scandalous.interfaces.provider import default_provider
        providers = providers or [default_provider()]
        self._providers = {p.name: p for p in providers}
        self._provider_factory = provider_factory
        self._config_dir = config_dir
        self._worker = None
        self._getters = {}

        outer = QtWidgets.QVBoxLayout(self)
        self.pages = QtWidgets.QTabWidget()
        outer.addWidget(self.pages)
        model_page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(model_page)
        self.pages.addTab(model_page, "AI model")
        intro = QtWidgets.QLabel("Scanning, meshing and saving need no AI model. Cleaning a scan with AI and making the "
                                 "CAD model ask one, and are off until its key is saved here.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.components = ComponentsPage(apply_components, current_components)
        self.pages.addTab(self.components, "Components")
        self._tabs = QtWidgets.QTabWidget()
        for p in providers:
            page, get = provider_page(p, config_dir=config_dir)
            self._tabs.addTab(page, getattr(p, "display", None) or p.name)
            self._getters[p.name] = get
        self._tabs.tabBar().setVisible(len(providers) > 1)       # one provider: its page, with no tab to choose
        self._tabs.setDocumentMode(len(providers) == 1)
        self._names = [p.name for p in providers]
        lay.addWidget(self._tabs)

        self._test_btn = QtWidgets.QPushButton("Test the key")
        self._test_btn.setToolTip("Makes one small request to the model and reports what it says. "
                                  "It is the only request this window makes, and it costs money.")
        self._test_btn.clicked.connect(self._test)
        self._test_status = QtWidgets.QLabel("")
        self._test_status.setWordWrap(True)
        self._test_status.setStyleSheet("color:#777;font-size:11px")
        btns = QtWidgets.QHBoxLayout()
        btns.addWidget(self._test_btn)
        btns.addStretch(1)
        lay.addLayout(btns)
        lay.addWidget(self._test_status)
        lay.addStretch(1)
        box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save
                                         | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self._save)
        box.rejected.connect(self.reject)
        outer.addWidget(box)

    def _current(self):
        return self._providers[self._names[self._tabs.currentIndex()]]

    def _test(self):
        if self._worker is not None and self._worker.isRunning():
            return
        p = self._current()
        vals = self._getters[p.name]()
        self._test_btn.setEnabled(False)
        self._test_status.setText("Testing… (one small request to the model)")
        self._worker = TestProviderWorker(p, vals["key"], vals["base_url"], self._provider_factory)
        self._worker.message.connect(self._test_status.setText)
        self._worker.done.connect(self._test_done)
        self._worker.start()

    def _test_done(self, kind):
        self._test_btn.setEnabled(True)
        if kind == "ok":
            self._test_status.setStyleSheet("color:#2a7;font-size:11px")
        else:
            self._test_status.setStyleSheet("color:#c33;font-size:11px")

    def _save(self):
        """Save what is typed: the key (masked, mode 0600) and the choice of provider. No request is made.
        The key is never shown again after saving: the field is cleared and the page only says "a key is set"
        and its last four characters."""
        p = self._current()
        vals = self._getters[p.name]()
        if vals["key"]:
            SETTINGS.save_key(p.name, vals["key"], self._config_dir)
        page = self._tabs.currentWidget()
        for w in page.findChildren(QtWidgets.QLabel):
            if w.text().startswith(("a key is set", "no key")):
                w.setText(SETTINGS.describe_key(p.name, config_dir=self._config_dir)[0])
                break
        self.components.save()
        self.changed.emit()
        self.accept()
