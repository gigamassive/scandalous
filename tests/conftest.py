# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test set-up."""
import sys

import pytest

import scandalous.interfaces.driver  # noqa: F401  (these four declare the extension points, so every test starts with them)
import scandalous.interfaces.exporter  # noqa: F401
import scandalous.interfaces.modeller  # noqa: F401
import scandalous.interfaces.mode  # noqa: F401
import scandalous.interfaces.provider  # noqa: F401
import scandalous.interfaces.stage  # noqa: F401
from scandalous import ext


@pytest.fixture(autouse=True)
def _extension_registry_is_put_back():
    """The extension registry is one per process, and some tests clear it (`ext._reset()`) to declare points of their
    own. Whatever was declared before a test is there again after it, so a test never depends on which file ran
    before it: without this, the scanner driver and the scan modes are gone for every file after tests/test_ext.py."""
    points, code = dict(ext._POINTS), {k: dict(v) for k, v in ext._CODE.items()}
    loaded = {k: v for k, v in sys.modules.items() if k.split(".")[0] == ext.PLUGIN_PACKAGE}
    paths = {k: list(v.__path__) for k, v in loaded.items() if hasattr(v, "__path__")}
    yield
    ext._POINTS.clear(); ext._POINTS.update(points)
    ext._CODE.clear(); ext._CODE.update(code)
    # The plugin modules too: a test that rescans, or points the loader at a folder of its own, must not leave the
    # next test with other copies of the plugins' classes (isinstance and `is` would fail), or with none.
    for k in [k for k in sys.modules if k.split(".")[0] == ext.PLUGIN_PACKAGE]:
        del sys.modules[k]
    sys.modules.update(loaded)
    for k, path in paths.items():
        loaded[k].__path__ = path
