# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The model's report as a JSON file (_cad.json)."""
import json

from scandalous.interfaces.exporter import Exporter

PLAIN = (str, int, float, bool, type(None), dict, list)


def _plain(v):
    """The report with everything JSON cannot hold left out."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items() if isinstance(x, PLAIN)}
    if isinstance(v, list):
        return [_plain(x) for x in v if isinstance(x, PLAIN)]
    return v


class ReportExporter(Exporter):
    id, name, version = "report", "Report (JSON)", "1.0"
    needs = ("report",)

    def write(self, result, base, log=print):
        path = base + "_cad.json"
        with open(path, "w") as f:
            json.dump(_plain(result.report or {}), f, indent=1)
        log("wrote %s" % path)
        return path
