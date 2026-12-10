# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for tools/install.sh.

The harness uses a temporary directory as HOME and XDG_DATA_HOME and puts stub executables for `uv` and `sudo` first
on PATH. The sudo stub records every call to a log file, so a test can assert it was never invoked. Nothing touches
the network or the real Python environment.
"""

import os
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
INSTALL_SH = REPO / "tools" / "install.sh"


def _make_stub(directory: Path, name: str, body: str) -> Path:
    """Write a shell stub executable and return its path."""
    stub = directory / name
    stub.write_text(f"#!/bin/sh\n{body}\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return stub


@pytest.fixture()
def env(tmp_path):
    """
    Return a dict of environment variables for running install.sh:
    - HOME and XDG_DATA_HOME point to tmp_path
    - A stub `uv` that exits 0 and records calls
    - A stub `sudo` that records calls and exits 1 (so we can detect misuse)
    - The repo's udev source is copied under tmp_path so comparisons work
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    uv_log = tmp_path / "uv_calls.log"
    sudo_log = tmp_path / "sudo_calls.log"

    _make_stub(bin_dir, "uv", f'echo "uv $*" >> {uv_log}; exit 0')
    _make_stub(bin_dir, "sudo", f'echo "sudo $*" >> {sudo_log}; exit 1')

    base_env = {k: v for k, v in os.environ.items()}
    # Empty udev rules dir so the rule is always "missing" in tests
    fake_udev_rules_dir = tmp_path / "udev" / "rules.d"
    fake_udev_rules_dir.mkdir(parents=True)

    base_env["HOME"] = str(tmp_path)
    base_env["XDG_DATA_HOME"] = str(tmp_path / "share")
    base_env["UDEV_RULES_DIR"] = str(fake_udev_rules_dir)
    base_env["PATH"] = f"{bin_dir}:{base_env.get('PATH', '/usr/bin:/bin')}"
    # Ensure no real desktop session variables interfere
    base_env.pop("DISPLAY", None)

    return {
        "tmp": tmp_path,
        "env": base_env,
        "uv_log": uv_log,
        "sudo_log": sudo_log,
    }


def _run(args, env_dict, check=True):
    return subprocess.run(
        ["sh", str(INSTALL_SH)] + args,
        env=env_dict["env"],
        capture_output=True,
        text=True,
        check=check,
    )


# ── basic install ─────────────────────────────────────────────────────────────

def test_install_creates_desktop_entry(env):
    result = _run([], env)
    desktop = (
        Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop"
    )
    assert desktop.exists(), f"Desktop file not created; stdout={result.stdout}"


def test_desktop_entry_has_required_fields(env):
    _run([], env)
    desktop = (
        Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop"
    )
    content = desktop.read_text()
    assert "Terminal=false" in content
    assert "--handheld" in content
    assert "Name=Scandalous" in content
    assert "Categories=" in content
    assert "[Desktop Entry]" in content


def test_desktop_entry_exec_points_to_repo(env):
    _run([], env)
    desktop = (
        Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop"
    )
    content = desktop.read_text()
    # The Exec line should reference the actual scandalous launcher in this repo
    assert str(REPO / "bin" / "scandalous") in content


def test_install_removes_an_old_hxscan_desktop_entry(env):
    old = Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "hxscan.desktop"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("[Desktop Entry]\nName=HX Scan\n")
    _run([], env)
    assert not old.exists(), "the old hxscan.desktop was not removed"
    assert (Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop").exists()


def test_uv_sync_invoked(env):
    _run([], env)
    assert env["uv_log"].exists(), "uv stub was never called"
    log = env["uv_log"].read_text()
    assert "sync" in log
    assert "--frozen" in log
    assert "--no-dev" in log


def test_install_has_no_separate_driver_install_step(env):
    # The HX driver is a plugin folder the app loads at start (plugins/drivers/einscan_hx/): the installer syncs the
    # environment and installs nothing else.
    _run([], env)
    log = env["uv_log"].read_text()
    assert "pip install" not in log, "install.sh still installs a package besides the locked environment"


def test_sudo_never_invoked(env):
    _run([], env)
    assert not env["sudo_log"].exists(), (
        f"sudo was called! log:\n{env['sudo_log'].read_text()}"
    )


# ── idempotence ───────────────────────────────────────────────────────────────

def test_install_twice_is_idempotent(env):
    _run([], env)
    result2 = _run([], env)
    desktop = (
        Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop"
    )
    assert desktop.exists()
    assert result2.returncode == 0


# ── uninstall ─────────────────────────────────────────────────────────────────

def test_uninstall_removes_desktop_entry(env):
    _run([], env)
    desktop = (
        Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "scandalous.desktop"
    )
    assert desktop.exists()
    _run(["--uninstall"], env)
    assert not desktop.exists()


def test_uninstall_removes_an_old_hxscan_desktop_entry(env):
    old = Path(env["env"]["XDG_DATA_HOME"]) / "applications" / "hxscan.desktop"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("[Desktop Entry]\nName=HX Scan\n")
    _run(["--uninstall"], env)
    assert not old.exists(), "the old hxscan.desktop was not removed by --uninstall"


def test_uninstall_does_not_remove_venv(env):
    # Create a fake .venv to prove it is left alone
    fake_venv = REPO / ".venv" / "_test_sentinel"
    fake_venv.parent.mkdir(exist_ok=True)
    created = not fake_venv.exists()
    if created:
        fake_venv.write_text("sentinel")
    try:
        _run([], env)
        _run(["--uninstall"], env)
        assert fake_venv.exists(), ".venv was deleted by --uninstall"
    finally:
        if created:
            fake_venv.unlink(missing_ok=True)


def test_uninstall_twice_is_safe(env):
    _run([], env)
    _run(["--uninstall"], env)
    result = _run(["--uninstall"], env)
    assert result.returncode == 0


# ── udev instructions ─────────────────────────────────────────────────────────

def test_udev_instructions_printed_when_rule_missing(env):
    # /etc/udev/rules.d/ won't exist in the test environment, so the rule is
    # always missing – instructions should appear.
    result = _run([], env)
    assert "sudo cp" in result.stdout or "sudo cp" in result.stderr


def test_udev_instructions_suppressed_when_rule_matches(env, tmp_path):
    """
    If we simulate the udev dest matching the source, the warning disappears.
    We do this by temporarily overriding UDEV_DEST via a wrapper script that
    sets it to a copy of the source file.
    """
    udev_src = REPO / "plugins" / "drivers" / "einscan_hx" / "udev" / "70-einscan-hx.rules"
    fake_dest = tmp_path / "70-einscan-hx.rules"
    fake_dest.write_bytes(udev_src.read_bytes())

    # Patch: write a wrapper that overrides UDEV_DEST before sourcing install.sh
    wrapper = tmp_path / "run_with_udev.sh"
    wrapper.write_text(
        textwrap.dedent(f"""\
            #!/bin/sh
            # Override UDEV_DEST to the matching temp copy
            # We re-implement only the udev check portion by running the full
            # script but with the dest already in place via a symlink trick.
            # Easiest: just check that UDEV_DEST override works in a subshell.
            UDEV_DEST={fake_dest} sh {INSTALL_SH}
        """)
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)

    result = subprocess.run(
        ["sh", str(wrapper)],
        env=env["env"],
        capture_output=True,
        text=True,
        check=True,
    )
    # udev warning should NOT appear
    assert "WARNING: udev rule is missing" not in result.stdout


# ── plugdev instructions ───────────────────────────────────────────────────────

def test_plugdev_instructions_printed_when_not_in_group(env):
    # In the test container the user is very unlikely to be in plugdev;
    # but we force it by overriding the id command with a stub that returns
    # a group list that never includes plugdev.
    bin_dir = Path(env["env"]["PATH"].split(":")[0])
    _make_stub(bin_dir, "id", 'echo "uid=1000(testuser) gid=1000(testuser) groups=1000(testuser)"')

    result = _run([], env)
    assert "plugdev" in result.stdout
