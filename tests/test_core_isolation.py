# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The core (scandalous/) must not import scandalous_plugins.drivers.einscan_hx.

The scanner-specific code lives in plugins/drivers/einscan_hx/ (the first driver plugin). The core — reconstruction,
fusion, meshing, CAD, app, agent — talks to the driver only through the registry (scandalous.interfaces.driver.get_driver /
scandalous.ext). If any core module imports the driver, the core is no longer scanner-agnostic and this test fails.
"""
import sys

import pytest


def test_core_never_imports_the_scanner_driver():
    """Importing every core module must not pull the driver into sys.modules.

    The test runs in a fresh subprocess so that any earlier import of the driver (by other tests) does not
    mask a real import from a core module.
    """
    import subprocess
    import textwrap

    code = textwrap.dedent(
        """
        import importlib
        import pkgutil
        import sys
        import scandalous
        # Skip the heavy CAD modules (OCP, cadquery): they are slow to import and do not deal with the scanner.
        skip = {"scandalous.cad.step", "scandalous.cad.script"}
        for m in pkgutil.walk_packages(scandalous.__path__, prefix="scandalous."):
            if m.name in skip:
                continue
            importlib.import_module(m.name)
        bad = [n for n in sys.modules if n.startswith("scandalous_plugins.drivers.einscan_hx")]
        if bad:
            raise SystemExit("core imported scandalous_plugins.drivers.einscan_hx: " + ", ".join(sorted(bad)))
        """
    )
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail("importing the core modules took >120s (a module-level import blocks); see the import above")
    assert r.returncode == 0, f"core imports scandalous_plugins.drivers.einscan_hx:\n{r.stdout}\n{r.stderr}"


def test_everything_about_the_scanner_is_in_the_driver_folder():
    """tools/ holds only scanner-independent tools: the ones that use the HX driver or open the scanner's device
    files live in plugins/drivers/einscan_hx/tools/."""
    import pathlib
    import re
    repo = pathlib.Path(__file__).resolve().parent.parent
    bad = [f.name for f in (repo / "tools").glob("*.py") if re.search(r"einscan_hx|hidraw|/dev/video", f.read_text())]
    assert not bad, bad
    for name in ("import_calibration.py", "laser_refit_planes.py", "_bootstrap.py"):
        assert (repo / "plugins" / "drivers" / "einscan_hx" / "tools" / name).is_file(), name


def test_a_driver_tool_finds_the_repo_from_its_new_place():
    """plugins/drivers/einscan_hx/tools/_bootstrap.py puts the repo root (four folders up) on sys.path, so `import scandalous` works when a
    tool is run as a script from anywhere."""
    import pathlib
    import subprocess
    repo = pathlib.Path(__file__).resolve().parent.parent
    code = "import _bootstrap, scandalous, scandalous_plugins.drivers.einscan_hx, os; print(os.path.dirname(os.path.dirname(os.path.abspath(scandalous.__file__))))"
    r = subprocess.run([sys.executable, "-c", code], cwd=repo / "plugins" / "drivers" / "einscan_hx" / "tools", capture_output=True, text=True,
                       timeout=60, env={k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(repo)
