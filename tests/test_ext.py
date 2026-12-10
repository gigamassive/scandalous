# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The extension-point mechanism (scandalous.ext): a toy point with two implementations, chosen by the settings file,
and broken plugins reported and skipped."""
import json
import pathlib

from scandalous import ext

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class Toy(ext.ExtensionPoint):
    def value(self):
        raise NotImplementedError


class BuiltinToy(Toy):
    def value(self):
        return "builtin"


class OtherToy(Toy):
    def value(self):
        return "other"


def setup_function(fn):
    ext._reset()
    ext.declare("toy", Toy, "builtin", "Built-in toy", "1.0", BuiltinToy)
    ext.register("toy", "other", "Other toy", "2.0", OtherToy)


def test_default_is_the_builtin_when_there_is_no_settings_file(tmp_path):
    assert ext.get("toy", settings={}) is not None and ext.get("toy", settings={}).value() == "builtin"
    assert ext.load_settings(str(tmp_path / "missing")) == {}


def test_settings_file_switches_between_the_two_implementations(tmp_path):
    f = str(tmp_path / "extensions.json")
    ext.save_settings({"toy": "other"}, path=f)
    assert ext.load_settings(f) == {"toy": "other"}
    assert ext.get("toy", settings=ext.load_settings(f)).value() == "other"
    ext.save_settings({"toy": "builtin"}, path=f)
    assert ext.get("toy", settings=ext.load_settings(f)).value() == "builtin"


def test_list_shows_display_name_version_and_the_chosen_one(tmp_path):
    f = str(tmp_path / "extensions.json")
    ext.save_settings({"toy": "other"}, path=f)
    entries = {e["name"]: e for e in ext.list_implementations("toy", settings=ext.load_settings(f))}
    assert entries["builtin"] == {"name": "builtin", "display": "Built-in toy", "version": "1.0", "source": "builtin",
                                  "chosen": False, "broken": None}
    assert entries["other"]["display"] == "Other toy" and entries["other"]["version"] == "2.0" and entries["other"]["chosen"]
    assert list(entries) == ["builtin", "other"]


def test_unknown_choice_falls_back_to_the_builtin(tmp_path):
    f = str(tmp_path / "extensions.json")
    ext.save_settings({"toy": "no-such-thing"}, path=f)
    assert ext.get("toy", settings=ext.load_settings(f)).value() == "builtin"
    # an unknown point in the file is ignored, not an error
    ext.save_settings({"toy": "other", "not-a-point": "x"}, path=f)
    assert ext.load_settings(f) == {"toy": "other"}


def test_broken_plugin_is_reported_and_skipped():
    ext.register("toy", "broken-import", "Broken import", "0.1", _broken_import)
    ext.register("toy", "broken-build", "Broken build", "0.1", _boom)
    entries = {e["name"]: e for e in ext.list_implementations("toy", settings={})}
    assert "ImportError" in entries["broken-import"]["broken"] and "vendor" in entries["broken-import"]["broken"]
    assert "RuntimeError" in entries["broken-build"]["broken"]
    note = ext.broken_notes("toy")
    assert "Broken import (broken-import)" in note and "Broken build (broken-build)" in note
    # the app still starts: a broken choice falls back to the built-in
    assert ext.get("toy", settings={"toy": "broken-import"}).value() == "builtin"
    assert ext.get("toy", settings={"toy": "broken-build"}).value() == "builtin"
    # a healthy plugin is still usable when chosen
    assert ext.get("toy", settings={"toy": "other"}).value() == "other"


def _boom():
    raise RuntimeError("constructor blew up")


def _broken_import():
    raise ImportError("no module 'vendor'")


def _broken_import2():
    raise ImportError("no module 'vendor2'")


def test_entry_point_group_is_scanned_and_broken_entries_skipped(tmp_path):
    """A plugin registered through the entry-point group `scandalous.toy` is listed and selectable; one that raises on
    import is reported and skipped."""
    fake = [("ep-good", OtherToy), ("ep-bad", _broken_import2)]

    entries = {e["name"]: e for e in ext.list_implementations("toy", settings={}, fake=fake)}
    assert entries["ep-good"]["source"] == "entry-point" and entries["ep-good"]["broken"] is None
    assert "vendor2" in entries["ep-bad"]["broken"]
    assert "ep-bad" in ext.broken_notes("toy", fake=fake)
    assert ext.get("toy", settings={"toy": "ep-good"}, fake=fake).value() == "other"
    assert ext.get("toy", settings={"toy": "ep-bad"}, fake=fake).value() == "builtin"


def test_the_registry_scans_the_scandalous_entry_point_group(monkeypatch):
    """The real (non-fake) scan asks importlib.metadata for the group `scandalous.<point>`: a plugin registered
    under `scandalous.toy` is found and selectable."""
    import importlib.metadata

    class EP:
        name = "ep-real"
        def load(self):
            return OtherToy
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group: [EP()] if group == "scandalous.toy" else [])
    entries = {e["name"]: e for e in ext.list_implementations("toy", settings={})}
    assert entries["ep-real"]["source"] == "entry-point" and entries["ep-real"]["broken"] is None
    assert ext.get("toy", settings={"toy": "ep-real"}).value() == "other"


def test_settings_round_trip_keeps_only_known_points(tmp_path):
    f = str(tmp_path / "extensions.json")
    ext.save_settings({"toy": "other", "junk": 1}, path=f)
    with open(f) as fh:
        assert json.load(fh) == {"toy": "other"}


# --- plugins loaded from folders -----------------------------------------------------------------------------

TOY_PLUGIN = '''
from test_ext import Toy


class FolderToy(Toy):
    name, version = "Toy from a folder", "3.1"

    def value(self):
        return "{value}"
'''


def _plugin_dirs(monkeypatch, *dirs):
    monkeypatch.setattr(ext, "PLUGIN_DIRS", [str(d) for d in dirs])


def test_a_file_in_the_points_folder_is_listed_chosen_and_built(tmp_path, monkeypatch):
    """plugins/<point>s/<name>.py holds one implementation; its name is the file's name. No pip install."""
    (tmp_path / "toys").mkdir()
    (tmp_path / "toys" / "single.py").write_text(TOY_PLUGIN.format(value="from a file"))
    (tmp_path / "toys" / "_helper.py").write_text("raise RuntimeError('never imported')\n")
    (tmp_path / "toys" / "README.md").write_text("not a plugin\n")
    _plugin_dirs(monkeypatch, tmp_path)
    entries = {e["name"]: e for e in ext.list_implementations("toy", settings={"toy": "single"})}
    assert set(entries) == {"builtin", "other", "single"}
    assert entries["single"] == {"name": "single", "display": "Toy from a folder", "version": "3.1",
                                 "source": "folder", "chosen": True, "broken": None}
    assert ext.get("toy", settings={"toy": "single"}).value() == "from a file"
    assert ext.get("toy", settings={}).value() == "builtin"


def test_a_package_in_the_points_folder_can_import_its_own_modules(tmp_path, monkeypatch):
    """plugins/<point>s/<name>/ is a package: its __init__ names the implementation and may import its neighbours."""
    pkg = tmp_path / "toys" / "boxed"
    pkg.mkdir(parents=True)
    (pkg / "words.py").write_text("WORD = 'from a package'\n")
    (pkg / "__init__.py").write_text(
        "from test_ext import Toy\nfrom .words import WORD\n\n\n"
        "class Hidden(Toy):\n    def value(self):\n        return 'not this one'\n\n\n"
        "class Boxed(Toy):\n    def value(self):\n        return WORD\n\n\nPLUGIN = Boxed\n")
    _plugin_dirs(monkeypatch, tmp_path)
    assert ext.get("toy", settings={"toy": "boxed"}).value() == "from a package"       # PLUGIN says which class


def test_the_users_folder_is_scanned_after_the_repos_and_cannot_replace_it(tmp_path, monkeypatch):
    repo, user = tmp_path / "repo", tmp_path / "user"
    for root, value in ((repo, "the repo's"), (user, "the user's")):
        (root / "toys").mkdir(parents=True)
        (root / "toys" / "same.py").write_text(TOY_PLUGIN.format(value=value))
    (user / "toys" / "mine.py").write_text(TOY_PLUGIN.format(value="my own"))
    _plugin_dirs(monkeypatch, repo, user)
    assert ext.get("toy", settings={"toy": "mine"}).value() == "my own"
    assert ext.get("toy", settings={"toy": "same"}).value() == "the repo's"
    _plugin_dirs(monkeypatch, tmp_path / "absent")                                     # a folder that is not there
    assert [e["name"] for e in ext.list_implementations("toy", settings={})] == ["builtin", "other"]


def test_a_folder_plugin_that_fails_is_reported_by_name_and_skipped(tmp_path, monkeypatch):
    (tmp_path / "toys").mkdir()
    (tmp_path / "toys" / "crashes.py").write_text("import a_module_nobody_has\n")
    (tmp_path / "toys" / "empty.py").write_text("X = 1\n")
    (tmp_path / "toys" / "two.py").write_text(
        "from test_ext import Toy\n\n\nclass A(Toy):\n    pass\n\n\nclass B(Toy):\n    pass\n")
    _plugin_dirs(monkeypatch, tmp_path)
    entries = {e["name"]: e for e in ext.list_implementations("toy", settings={})}
    assert "a_module_nobody_has" in entries["crashes"]["broken"]
    assert "no Toy" in entries["empty"]["broken"]
    assert "PLUGIN" in entries["two"]["broken"]                                        # two classes: say which
    assert "crashes" in ext.broken_notes("toy")
    assert ext.get("toy", settings={"toy": "crashes"}).value() == "builtin"            # the app still starts


def test_the_default_plugin_folders_are_the_repos_and_the_users(tmp_path):
    from scandalous import paths
    assert ext.PLUGIN_DIRS == [paths.PLUGINS, paths.USER_PLUGINS]
    assert paths.PLUGINS == str(REPO_ROOT / "plugins") and paths.USER_PLUGINS.endswith("/scandalous/plugins")


def test_rescan_picks_up_a_plugin_edited_while_the_app_runs(tmp_path, monkeypatch):
    (tmp_path / "toys").mkdir()
    f = tmp_path / "toys" / "live.py"
    f.write_text(TOY_PLUGIN.format(value="first"))
    _plugin_dirs(monkeypatch, tmp_path)
    assert ext.get("toy", settings={"toy": "live"}).value() == "first"
    f.write_text(TOY_PLUGIN.format(value="second, a longer file"))
    assert ext.get("toy", settings={"toy": "live"}).value() == "first"                 # loaded once, kept
    ext.rescan()
    assert ext.get("toy", settings={"toy": "live"}).value() == "second, a longer file"


def test_a_points_default_can_be_a_folder_plugin_and_the_list_keeps_a_stated_order(tmp_path, monkeypatch):
    """A point declared with no factory takes its default from its folder; `order` puts named plugins first."""
    (tmp_path / "gadgets").mkdir()
    for name in ("alpha", "main", "zeta"):
        (tmp_path / "gadgets" / f"{name}.py").write_text(TOY_PLUGIN.format(value=name))
    _plugin_dirs(monkeypatch, tmp_path)
    ext.declare("gadget", Toy, "main", order=("zeta",))
    assert [e["name"] for e in ext.list_implementations("gadget", settings={})] == ["main", "zeta", "alpha"]
    assert ext.get("gadget", settings={}).value() == "main"
    assert ext.get("gadget", settings={"gadget": "nothing-by-that-name"}).value() == "main"
    assert ext.get("gadget", settings={"gadget": "alpha"}).value() == "alpha"
    ext.register("gadget", "coded", "In code", "1", OtherToy)
    assert [e["name"] for e in ext.list_implementations("gadget", settings={})] == ["main", "zeta", "coded", "alpha"]
    (tmp_path / "gadgets" / "main.py").unlink()
    ext.rescan()
    try:
        ext.get("gadget", settings={})
    except RuntimeError as e:
        assert "gadget" in str(e) and "main" in str(e)                  # the default itself is gone: say so
    else:
        raise AssertionError("a point with no default must say so")


def test_a_rescan_keeps_plugin_modules_importable_by_name(tmp_path, monkeypatch):
    """After rescan() a plugin's module is still imported by its full name (the parent packages stay)."""
    import importlib
    (tmp_path / "gadgets").mkdir()
    (tmp_path / "gadgets" / "main.py").write_text(TOY_PLUGIN.format(value="main"))
    _plugin_dirs(monkeypatch, tmp_path)
    ext.declare("gadget", Toy, "main")
    assert ext.get("gadget", settings={}).value() == "main"
    ext.rescan()
    assert importlib.import_module("scandalous_plugins.gadgets.main").__file__ == str(tmp_path / "gadgets" / "main.py")
