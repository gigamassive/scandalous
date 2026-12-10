# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""What no test may touch: the scanner, and the user's config folder.

No test may reach a real scanner. A machine with a scanner plugged in and the EinScan HX driver installed in the
development environment would open it if a test started a capture without a fake. The scanner's device files
(/dev/hidraw*, /dev/video*) cannot be opened while tests run."""
import builtins
import os
import tempfile

import pytest

# No test may touch the user's own config folder either. scandalous.paths.config_dir() moves an old ~/.config/hxscan to its
# new name the first time it is asked, and scandalous.ext, scandalous.keys and scandalous.settings ask when they are imported: without this a
# test run would move the real folder, keys included. The whole run gets an empty config root of its own, set here
# before any core module is imported.
_config_root = tempfile.TemporaryDirectory(prefix="scandalous-test-config-")       # removed when the run ends
os.environ["XDG_CONFIG_HOME"] = _config_root.name

_os_open, _open = os.open, builtins.open


def _refuse(path):
    if isinstance(path, int):
        return
    p = os.fsdecode(path)
    if p.startswith(("/dev/hidraw", "/dev/video")):
        raise RuntimeError("Scanner must not be opened in tests: %s" % p)


@pytest.fixture(autouse=True)
def _no_scanner(monkeypatch):
    def os_open(path, *a, **k):
        _refuse(path)
        return _os_open(path, *a, **k)

    def open_(path, *a, **k):
        _refuse(path)
        return _open(path, *a, **k)
    monkeypatch.setattr(os, "open", os_open)
    monkeypatch.setattr(builtins, "open", open_)
