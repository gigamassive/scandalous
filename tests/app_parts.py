# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app is a package (app/) behind its entry point app/scandalous.py. A test that stands in for one of the app's own
names (a worker class, get_driver, ...) has to replace it where the app looks it up: in each module of the package
that uses the name, not on the entry point, which only repeats the names."""
import sys


def users(name):
    """The app's modules that hold `name` (the one that defines it and the ones that import it)."""
    return [m for k, m in list(sys.modules.items()) if (k == "app" or k.startswith("app.")) and name in vars(m)]


def swap(monkeypatch, name, value):
    """Replace `name` with `value` in every module of the app that holds it; monkeypatch puts it back."""
    found = users(name)
    assert found, "no module of the app holds %r" % name
    for m in found:
        monkeypatch.setattr(m, name, value)
