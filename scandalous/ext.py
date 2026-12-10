# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extension points: one mechanism for every replaceable part (scanner drivers, the model provider, the pipeline's
stages, modellers, exporters). A point is an abstract interface, a name and a default, declared with `declare`.

Implementations are found three ways:
    a folder     plugins/<point>s/<name>.py or plugins/<point>s/<name>/ in the repo (paths.PLUGINS) or in the user's
                 config folder (paths.USER_PLUGINS), with no install step. The plugin is the class in the module that
                 implements the point's interface; a module with several says which with `PLUGIN = TheClass`.
    a package    the entry-point group scandalous.<point> of any installed Python package
    in code      register(point, name, display, version, factory)

Which implementation is in use for a point is a setting: extensions.json in the user's config folder, read and
written through `load_settings` / `save_settings`. A missing file, an unknown name or a broken plugin falls back to
the default. A plugin that raises on import or on construction is reported by name (`broken_notes()`) and skipped; it
must never stop the app. `rescan()` has folder plugins read again on their next use.

    from scandalous import ext
    mesh = ext.get("mesh")                        # the chosen implementation, built, or the built-in default
    for impl in ext.list_implementations("mesh"):
        print(impl["name"], impl["display"], impl["version"], impl["broken"])
"""
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import os
import sys
import types
from abc import ABC

from scandalous import paths

log = logging.getLogger(__name__)

CONFIG_FILE = os.path.join(paths.config_dir(), "extensions.json")
PLUGIN_DIRS = [paths.PLUGINS, paths.USER_PLUGINS]     # scanned in this order; the first plugin of a name is kept
PLUGIN_PACKAGE = "scandalous_plugins"                 # folder plugins are imported as scandalous_plugins.<folder>.<name>

_POINTS = {}      # point name -> {interface, default, display, version, factory, folder, order, title, auto, group}
_GENERATION = 0   # goes up when a choice is saved or the folders are scanned again: a cache of built plugins is stale
_CODE = {}        # in-code registrations: point name -> {impl name -> (display, version, factory)}


class ExtensionPoint(ABC):
    """The base class every extension point's interface inherits from; a point is declared with `declare`."""


def declare(point, interface, default, display=None, version=None, factory=None, folder=None, order=(), title=None,
            auto=None, group=None):
    """Declare an extension point: an abstract interface and the name of its default implementation.

    With no `factory` the default is the folder plugin of that name. A `factory` (a zero-argument callable returning a
    fresh implementation, with its `display` and `version`) keeps the default in the core. `folder` is the point's
    folder under each plugins folder (default: the point's name with an s). `order` names the plugins listed first
    after the default. `title` is what the user reads for the point in Settings and `group` the heading it is listed
    under. `auto` picks when the user has chosen none: given the names that work, it returns one, or None."""
    _POINTS[point] = {"interface": interface, "default": default, "display": display, "version": version,
                      "factory": factory, "folder": folder or f"{point}s", "order": tuple(order),
                      "title": title or point, "auto": auto, "group": group or "Other"}
    _packages(point)
    _CODE.setdefault(point, {})


def register(point, name, display, version, factory):
    """Register an implementation for a point in code.

    `name` is the stable identifier used in the settings file; `display` is what the user sees; `factory` is a
    zero-argument callable returning a fresh implementation."""
    if point not in _POINTS:
        raise ValueError(f"unknown extension point {point!r}: declare it first")
    if name == _POINTS[point]["default"]:
        raise ValueError(f"{point!r} already has a built-in default {name!r}")
    _CODE.setdefault(point, {})[name] = (display, version, factory)


def _entry_points(point, fake=None):
    """The entry-point group `scandalous.<point>`: [(name, loader)]. `fake` is an optional list of (name, loader)
    pairs for tests, bypassing the real importlib.metadata scan entirely."""
    if fake is not None:
        return list(fake)
    found = []
    try:
        eps = list(importlib.metadata.entry_points(group=f"scandalous.{point}"))
    except Exception as e:
        log.warning("scanning entry-point group scandalous.%s failed: %s: %s", point, type(e).__name__, e)
        eps = []
    for ep in eps:
        found.append((ep.name, lambda ep=ep: ep.load()()))     # the entry point names the class: load it, build it
    return found


def _folder_plugins(point):
    """The point's folder in each of PLUGIN_DIRS: [(name, path)], one per .py file or package, in name order.
    Names starting with _ or . are skipped; the first folder to hold a name keeps it."""
    found = {}
    for root in PLUGIN_DIRS:
        folder = os.path.join(root, _POINTS[point]["folder"])
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for entry in names:
            path = os.path.join(folder, entry)
            if entry.startswith(("_", ".")):
                continue
            if entry.endswith(".py") and os.path.isfile(path):
                name = entry[:-3]
            elif os.path.isfile(os.path.join(path, "__init__.py")):
                name, path = entry, os.path.join(path, "__init__.py")
            else:
                continue
            if name in found:
                log.warning("plugin %s/%s in %s is ignored: %s already has that name", point, name, root, found[name])
            found.setdefault(name, path)
    return list(found.items())


def _package(name, dirs):
    """The parent package of folder plugins, over the plugin folders: a plugin's own relative imports resolve, and
    a plugin's modules can be imported by name (scandalous_plugins.<folder>.<name>...)."""
    module = sys.modules.get(name)
    if module is None:
        module = sys.modules[name] = types.ModuleType(name)
    module.__path__ = [d for d in dirs if os.path.isdir(d)]


def _packages(point):
    """The packages over a point's folder, one per level (a folder may be nested: "stages/mesh")."""
    parts = _POINTS[point]["folder"].split("/")
    _package(PLUGIN_PACKAGE, PLUGIN_DIRS)
    for i in range(1, len(parts) + 1):
        parent, name = ".".join([PLUGIN_PACKAGE, *parts[:i - 1]]), ".".join([PLUGIN_PACKAGE, *parts[:i]])
        _package(name, [os.path.join(d, *parts[:i]) for d in PLUGIN_DIRS])
        setattr(sys.modules[parent], parts[i - 1], sys.modules[name])


class _FromSource(importlib.machinery.SourceFileLoader):
    """Loads a plugin's file from its source every time. Python's bytecode cache goes by the file's time (to the
    second) and size, so an edit made just after a load could be missed by `rescan`."""

    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


def _load_plugin(point, name, path):
    """Import the plugin at `path` (once) and return what implements the point: the module's PLUGIN, or the one
    class in it that implements the point's interface. Raises with a reason when it cannot say which."""
    info = _POINTS[point]
    modname = f"{PLUGIN_PACKAGE}.{info['folder'].replace('/', '.')}.{name}"
    module = sys.modules.get(modname)
    if module is None or getattr(module, "__file__", None) != path:
        _packages(point)
        is_package = os.path.basename(path) == "__init__.py"
        spec = importlib.util.spec_from_file_location(
            modname, path, loader=_FromSource(modname, path),
            submodule_search_locations=[os.path.dirname(path)] if is_package else None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(modname, None)
            raise
    if hasattr(module, "PLUGIN"):
        return module.PLUGIN
    interface = info["interface"]
    own = [c for c in vars(module).values() if inspect.isclass(c) and issubclass(c, interface)
           and c is not interface and c.__module__ == modname and not inspect.isabstract(c)]
    if not own:
        raise TypeError(f"no {interface.__name__} in {path}")
    if len(own) > 1:
        raise TypeError(f"{path} has {len(own)} {interface.__name__} classes: name one with PLUGIN = ...")
    return own[0]


def _folder_entry(point, name, path):
    """(display, version, factory) for a folder plugin. One that cannot be loaded keeps its name and gets a factory
    that raises the reason, so it is listed as broken instead of stopping the app."""
    try:
        impl = _load_plugin(point, name, path)
    except Exception as e:
        err = e

        def broken():
            raise err
        return name, "unknown", broken
    display = getattr(impl, "display", None)          # what the user reads, when `name` is an identifier
    if not isinstance(display, str):
        display = getattr(impl, "name", None)
    version = getattr(impl, "version", None)
    return (display if isinstance(display, str) else name, version if isinstance(version, str) else "unknown",
            impl if callable(impl) else (lambda: impl))


def points():
    """Every declared point and what the user reads for it: {point: title}, in the order they were declared."""
    return {point: info["title"] for point, info in _POINTS.items()}


def groups():
    """The declared points under their Settings headings: {group: [point, ...]}, in the order they were declared."""
    out = {}
    for point, info in _POINTS.items():
        out.setdefault(info["group"], []).append(point)
    return out


def generation():
    """A number that goes up whenever a choice is saved or the plugin folders are scanned again. Code that keeps a
    built implementation (the pipeline's stages) compares it to know when to ask again."""
    return _GENERATION


def chosen(point, settings=None, fake=None):
    """The name in use for a point: the user's choice; with none, what the point's `auto` picks from the
    implementations that work; otherwise the default. (`get` falls back to the default when this one is missing
    or broken.)"""
    settings = load_settings() if settings is None else settings
    info = _POINTS[point]
    if point in settings:
        return settings[point]
    if info["auto"] is not None:
        working = [name for name, (_d, _v, build, source) in _all(point, fake).items()
                   if source == "builtin" or _try_build(build) is None]
        return info["auto"](working) or info["default"]
    return info["default"]


def choose(choices, path=None):
    """Save the user's choices, {point: name}, beside the ones already saved; returns all of them. A point that is
    not declared, a name that is not installed and a plugin that does not load are refused (ValueError) and nothing
    is saved. The next `get` of each point builds the new choice."""
    for point, name in choices.items():
        if point not in _POINTS:
            raise ValueError(f"unknown extension point {point!r}")
        found = {e["name"]: e for e in list_implementations(point, settings={})}
        if name not in found:
            raise ValueError(f"{_POINTS[point]['title']}: {name!r} is not installed")
        if found[name]["broken"]:
            raise ValueError(f"{_POINTS[point]['title']}: {name!r} does not load ({found[name]['broken']})")
    settings = dict(load_settings(path), **choices)
    save_settings(settings, path)
    return settings


def rescan():
    """Forget every plugin loaded from a folder: each is imported again on its next use, so one added or edited
    while the app runs is picked up."""
    global _GENERATION
    _GENERATION += 1
    for modname in [m for m in sys.modules if m == PLUGIN_PACKAGE or m.startswith(PLUGIN_PACKAGE + ".")]:
        del sys.modules[modname]
    importlib.invalidate_caches()
    for point in _POINTS:               # the parent packages stay, so a plugin's modules still import by name
        _packages(point)


def _all(point, fake=None):
    """All implementations of a point: {name -> (display, version, factory, source)}. The default is first, then
    the plugins the point's `order` names, then in-code registrations, the other folder plugins by name, and
    entry points."""
    info = _POINTS[point]
    folder = {name: (*_folder_entry(point, name, path), "folder") for name, path in _folder_plugins(point)}
    out = {}
    if info["factory"] is not None:
        out[info["default"]] = (info["display"], info["version"], info["factory"], "builtin")
    for name in (info["default"], *info["order"]):
        if name in folder and name not in out:
            out[name] = folder[name]
    for name, (display, version, factory) in _CODE.get(point, {}).items():
        out.setdefault(name, (display, version, factory, "code"))
    for name, entry in folder.items():
        out.setdefault(name, entry)
    for name, load in _entry_points(point, fake):
        out.setdefault(name, (name, "unknown", load, "entry-point"))
    return out


def _default(point, impls):
    """Build the point's default implementation. A point whose default is missing cannot work: say which."""
    info = _POINTS[point]
    if info["default"] not in impls:
        raise RuntimeError(f"extension point {point!r} has no default: {info['default']!r} is not in "
                           f"{' or '.join(os.path.join(d, info['folder']) for d in PLUGIN_DIRS)}")
    return impls[info["default"]][2]()


def list_implementations(point, settings=None, fake=None):
    """What is installed for a point: [{name, display, version, source, chosen, broken}] — built-ins first.

    Broken third-party plugins (import or construction fails) are listed with their error, not raised.
    `fake` is an optional list of (name, loader) pairs for tests, bypassing the real importlib.metadata scan."""
    settings = load_settings() if settings is None else settings
    current = chosen(point, settings, fake)
    out = []
    for name, (display, version, factory, source) in _all(point, fake).items():
        entry = {"name": name, "display": display, "version": version, "source": source, "chosen": name == current, "broken": None}
        if source != "builtin":
            entry["broken"] = _try_build(factory)
        out.append(entry)
    return out


def _try_build(factory):
    """Build the implementation; None when it works, an error string (with the name) when it does not."""
    try:
        factory()
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def get(point, settings=None, fake=None):
    """The chosen implementation for a point, built; the built-in default when the setting is missing, unknown or
    broken. Broken third-party choices are reported by name and skipped."""
    settings = load_settings() if settings is None else settings
    info = _POINTS[point]
    chosen = settings.get(point, info["default"])
    impls = _all(point, fake)
    if chosen == info["default"]:
        return _default(point, impls)
    if chosen not in impls:
        log.warning("extension %s/%s is not installed, using the built-in %s", point, chosen, info["default"])
        return _default(point, impls)
    display, version, factory, source = impls[chosen]
    err = _try_build(factory)
    if err:
        log.warning("extension %s/%s is broken, using the built-in %s: %s", point, chosen, info["default"], err)
        return _default(point, impls)
    return factory()


def factory(point, settings=None, fake=None):
    """What builds the chosen implementation (its class, for a folder plugin), for a caller that must hand it
    arguments; the default's when the choice is missing or unknown."""
    settings = load_settings() if settings is None else settings
    info, impls = _POINTS[point], _all(point, fake)
    chosen = settings.get(point, info["default"])
    return impls[chosen if chosen in impls else info["default"]][2]


def broken_notes(point, fake=None):
    """A status-line note naming the broken installed implementations of a point ("" when none)."""
    bad = [e for e in list_implementations(point, fake=fake) if e["broken"]]
    if not bad:
        return ""
    return "; ".join(f"{e['display']} ({e['name']}): {e['broken']}" for e in bad)


def load_settings(path=None):
    """The chosen implementation per point: a {point: name} dict from the settings file; {} when it is missing or
    unreadable. Unknown points in the file are ignored here and by `get`."""
    path = path or CONFIG_FILE
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str) and k in _POINTS}


def save_settings(settings, path=None):
    """Write the {point: name} choices to the settings file (creating the folder); returns the path."""
    global _GENERATION
    path = path or CONFIG_FILE
    _GENERATION += 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({k: v for k, v in settings.items() if k in _POINTS}, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def _reset():
    """Test hook: forget points and in-code registrations."""
    _POINTS.clear()
    _CODE.clear()
