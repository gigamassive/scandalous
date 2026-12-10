# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app is a package of small modules behind app/scandalous.py (the entry point, which repeats their names)."""
import ast
import glob
import importlib.util
import os

APP = os.path.join(os.path.dirname(__file__), "..", "app")
MODULES = sorted(glob.glob(os.path.join(APP, "**", "*.py"), recursive=True))


def test_no_module_of_the_app_is_long():
    long = {os.path.relpath(p, APP): n for p in MODULES if (n := len(open(p).read().splitlines())) > 600}
    assert not long, long


def test_workers_never_refer_to_the_window():
    """A worker takes what it needs as arguments and reports through signals."""
    workers = [p for p in MODULES if os.sep + "workers" + os.sep in p] + [os.path.join(APP, "source.py")]
    assert len(workers) > 5
    for p in workers:
        tree = ast.parse(open(p).read())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
                   {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert "Main" not in names, p
        assert not any(m.startswith(("app.window", "app.scandalous", "app.dialogs")) for m in imported), (p, imported)


def test_the_entry_point_still_has_every_name_of_the_app():
    """Code and tests load app/scandalous.py by path and find the app's classes and functions on it."""
    spec = importlib.util.spec_from_file_location("hxscan_names", os.path.join(APP, "scandalous.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for p in MODULES:
        if os.path.basename(p) in ("scandalous.py", "__init__.py"):
            continue
        for node in ast.parse(open(p).read()).body:
            names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else \
                    [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []
            for n in names:
                assert hasattr(mod, n), "%s from %s is not on the entry point" % (n, os.path.relpath(p, APP))
    assert callable(mod.main) and callable(mod.limit_memory)
