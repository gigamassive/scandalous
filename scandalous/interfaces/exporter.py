# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The exporter extension point: how a model result becomes a file.

Implementations are in plugins/exporters/, one file each. An exporter says which parts of a modeller's Result it
reads (`needs`) and writes one kind of file (`write`).
"""
from scandalous import ext

__all__ = ["Exporter", "get_exporter", "register_exporter", "exporters"]


class Exporter(ext.ExtensionPoint):
    """Takes a modeller's Result and writes one kind of file. `id`, `name` and `version` are plain class
    attributes: the stable identifier, what the user sees, and the version shown beside it."""
    id = name = version = None
    needs = ()                  # the attributes of the Result this exporter reads

    def write(self, result, base, log=print):
        """Write the file. `base` is the output path without its extension. -> the path written, or None when
        this result cannot be written this way."""
        raise NotImplementedError


def exporters():
    """The exporters that load: {id: Exporter}, in the order the app lists them."""
    out = {}
    for e in ext.list_implementations("exporter", settings={}):
        if not e["broken"]:
            out[e["name"]] = ext.get("exporter", settings={"exporter": e["name"]})
    return out


def get_exporter(settings=None):
    """The chosen exporter, built; the STEP exporter when the setting is missing, unknown or broken."""
    return ext.get("exporter", settings=settings)


def register_exporter(exporter):
    """Register an exporter in code (tests, or a caller that builds one at run time). A plugin file needs no call."""
    if not isinstance(exporter, Exporter):
        raise TypeError(f"an exporter must be an Exporter, not {type(exporter).__name__}")
    if exporter.id in exporters():
        raise ValueError(f"exporter {exporter.id!r} is already registered")
    ext.register("exporter", exporter.id, exporter.name, exporter.version, lambda e=exporter: e)
    return exporter


ext.declare("exporter", Exporter, "step", order=("stl", "script", "report"), title="Export format", group="CAD model")
