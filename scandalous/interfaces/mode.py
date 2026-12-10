# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The scan mode extension point: a way to scan.

Implementations are in plugins/modes/, one file each. A mode says which light it needs and gives the per-frame
reconstructor; it never names a device command. The driver says which modes it can run (`supported_modes`) and
switches the light.
"""
from scandalous import ext

__all__ = ["ScanMode", "modes", "get_mode", "register_mode", "get_scan_mode"]

ORDER = ("preview", "preview_led", "laser", "handheld", "led_scan")        # the order the app lists them in


class ScanMode(ext.ExtensionPoint):
    """One way to scan. Everything is a plain class attribute except `reconstructor`."""
    id = name = version = None      # the stable identifier, what the user sees, the version shown beside it
    emitter = "none"                # the light it needs, as a capability: "none", "laser" or "projector"
    handheld = False                # tracks markers into one world frame (a scan session); else static
    brightness = False              # the laser brightness control applies
    skippable = False               # live frames may be skipped to keep up with the cameras
    keeps_reconstructor = False     # the next scan of a series keeps the same reconstructor
    emitter_on, emitter_off = "On", "Off"       # the words for its emitter switch
    trigger_mode = 2                # the camera trigger mode it runs in
    note = ""                       # shown before the emitters come on

    @property
    def reconstructor(self):
        """A fresh per-frame reconstructor, mono frame -> (points, info); None for a mode that only shows the
        cameras."""
        return None


def modes():
    """The scan modes that load: {id: ScanMode}, in the order the app lists them."""
    found = {}
    for e in ext.list_implementations("scan_mode", settings={}):
        if not e["broken"]:
            found[e["name"]] = ext.get("scan_mode", settings={"scan_mode": e["name"]})
    return {k: found[k] for k in sorted(found, key=lambda k: ORDER.index(k) if k in ORDER else len(ORDER))}


def get_mode(id):
    """The scan mode with this id; KeyError when there is no such mode."""
    try:
        return modes()[id]
    except KeyError:
        raise KeyError(f"unknown scan mode {id!r}") from None


def register_mode(mode):
    """Register a scan mode in code (tests, or a caller that builds one at run time). A plugin file needs no call."""
    if not isinstance(mode, ScanMode):
        raise TypeError(f"a scan mode must be a ScanMode, not {type(mode).__name__}")
    if mode.id in modes():
        raise ValueError(f"scan mode {mode.id!r} is already registered")
    ext.register("scan_mode", mode.id, mode.name, mode.version, lambda m=mode: m)
    return mode


def get_scan_mode(settings=None):
    """The chosen scan mode, built; the laser scan when the setting is missing, unknown or broken."""
    return ext.get("scan_mode", settings=settings)


ext.declare("scan_mode", ScanMode, "laser", folder="modes", order=ORDER, title="Scan mode", group="Scanner")
