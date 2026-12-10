# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where things live (scandalous/paths.py): the config folder is ~/.config/scandalous (the old ~/.config/hxscan is moved
there once, file modes kept, nothing read on the way), and the scans folder is ~/hxscans when it exists,
otherwise ~/scandalous."""
import os
import stat


def test_the_config_folder_moves_the_old_hxscan_folder_once(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    # the old user's config: extensions.json, a provider key (mode 600), the legacy anthropic_key (mode 644)
    old = home / ".config" / "hxscan"
    (old / "keys").mkdir(parents=True)
    (old / "extensions.json").write_text('{"mesher": "builtin"}\n')
    key = old / "keys" / "anthropic"
    key.write_text("sk-secret-1234567890\n")
    os.chmod(key, 0o600)
    legacy = old / "anthropic_key"
    legacy.write_text("sk-legacy-1234567890\n")
    os.chmod(legacy, 0o644)

    from scandalous import paths
    cfg = paths.config_dir()
    assert cfg == str(home / ".config" / "scandalous")
    assert not (home / ".config" / "hxscan").exists()                    # the old folder is gone
    assert (home / ".config" / "scandalous" / "extensions.json").read_text() == '{"mesher": "builtin"}\n'
    assert (home / ".config" / "scandalous" / "keys" / "anthropic").read_text() == "sk-secret-1234567890\n"
    assert stat.S_IMODE(os.stat(home / ".config" / "scandalous" / "keys" / "anthropic").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(home / ".config" / "scandalous" / "anthropic_key").st_mode) == 0o644
    # a second call moves nothing: the folder is already in its new place
    assert paths.config_dir() == str(home / ".config" / "scandalous")


def test_nothing_is_moved_when_the_new_config_folder_already_exists(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    old = home / ".config" / "hxscan"
    new = home / ".config" / "scandalous"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "extensions.json").write_text("{}\n")
    (new / "extensions.json").write_text('{"mesher": "other"}\n')

    from scandalous import paths
    assert paths.config_dir() == str(new)
    assert (old / "extensions.json").exists()                             # the old folder stays untouched
    assert (new / "extensions.json").read_text() == '{"mesher": "other"}\n'


def test_the_config_folder_follows_xdg_config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    from scandalous import paths
    assert paths.config_dir() == str(tmp_path / "xdg" / "scandalous")


def _in_a_fresh_python(home, code):
    """Run `code` in a new interpreter whose home is `home`. The paths are fixed when scandalous.paths (and scandalous.ext, scandalous.keys,
    scandalous.settings) are imported, so a different home needs a different process: reloading those modules here would
    leave them pointing at the temporary home, and would empty the extension registry, for every later test."""
    import subprocess
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "XDG_CONFIG_HOME"}
    env.update(HOME=str(home), PYTHONPATH=os.pathsep.join(filter(None, [repo, env.get("PYTHONPATH")])))
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True,
                          timeout=120).stdout.split()


def test_the_scans_folder_is_hxscans_when_it_exists_and_scandalous_otherwise(tmp_path):
    home = tmp_path / "home"
    (home / "hxscans").mkdir(parents=True)
    assert _in_a_fresh_python(home, "import scandalous.paths; print(scandalous.paths.SCANS)") == [str(home / "hxscans")]
    os.rmdir(home / "hxscans")
    assert _in_a_fresh_python(home, "import scandalous.paths; print(scandalous.paths.SCANS)") == [str(home / "scandalous")]


def test_the_config_file_and_key_paths_come_from_paths(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    got = _in_a_fresh_python(home, "import scandalous.ext, scandalous.keys, scandalous.settings; "
                                   "print(scandalous.ext.CONFIG_FILE, scandalous.keys.KEY_FILE, scandalous.settings.CONFIG_DIR)")
    cfg = home / ".config" / "scandalous"
    assert got == [str(cfg / "extensions.json"), str(cfg / "anthropic_key"), str(cfg)]


def test_no_module_builds_the_config_or_scans_folder_path_itself():
    """Only scandalous/paths.py builds the config folder (scandalous / the old hxscan) or the scans folder (hxscans); every
    other module takes them from it. The .scandalous / .hxscan *file extensions* live in scandalous/files/scanfile.py instead."""
    import pathlib
    bad = []
    repo = pathlib.Path(__file__).resolve().parent.parent
    for f in [f for d in ("scandalous", "app", "tools", "plugins") for f in (repo / d).rglob("*.py")]:
        if f.relative_to(repo).as_posix() in ("scandalous/paths.py", "scandalous/files/scanfile.py"):
            continue
        text = f.read_text()
        if f.name == "mcp_server.py":                       # the MCP server's name, not a folder
            text = text.replace('Server("scandalous"', "")
        for needle in ('"scandalous"', "'scandalous'", '"hxscan"', "'hxscan'", '"hxscans"', "'hxscans'"):
            if needle in text:
                bad.append((str(f), needle))
    assert not bad, bad


def test_the_data_folder_is_the_users_own_and_never_a_developers(tmp_path, monkeypatch):
    """Raw captures go to ~/scandalous/data, or to $SCANDALOUS_DATA when that is set. A folder some developer once
    used (~/work/...) is not looked for, even when it is there."""
    home = tmp_path / "home"
    (home / "work" / ("port" + "-target")).mkdir(parents=True)
    monkeypatch.delenv("SCANDALOUS_DATA", raising=False)
    code = "import scandalous.paths as p; print(p.DATA); print(p.AUTO_RECORDINGS)"
    data = home / "scandalous" / "data"
    assert _in_a_fresh_python(home, code) == [str(data), str(data / "capture" / "auto")]
    monkeypatch.setenv("SCANDALOUS_DATA", str(tmp_path / "elsewhere"))
    assert _in_a_fresh_python(home, code)[0] == str(tmp_path / "elsewhere")
