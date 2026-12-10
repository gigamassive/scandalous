# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The modeller extension point: how a scan becomes a CAD model.

Implementations are in plugins/modellers/, one file each. A modeller takes the scan (points, mesh, board, colours)
and the user's notes and returns a Result.
"""
from scandalous import ext

__all__ = ["Modeller", "Result", "get_modeller", "register_modeller", "modes"]


class Result:
    """What a modeller returns.

        solid       cadquery Shape or OCP TopoDS_Shape
        report      dict of what was modelled (surfaces, dimensions, fit, grade, description, ...)
        match       dict with at least "within2": the share of scan points within twice the tolerance of the solid
        questions   [(text, point | None)] the modeller asks the user
        revisable   whether the model can be revised with words
        V, F        the model's mesh in the scan frame
        points, frame   the scan points the model was built from, and their frame
        scan_seen   the scan points the model was graded on (for the miss colours)
        summary     one line of text
        body, candidates, miss   the description modeller's working data; None for the others
    """

    def __init__(self, solid, report, match, questions, revisable,
                 V=None, F=None, points=None, frame=None, scan_seen=None,
                 summary="", body=None, candidates=None, miss=None):
        self.solid = solid
        self.report = report
        self.match = match
        self.questions = questions
        self.revisable = revisable
        self.V = V
        self.F = F
        self.points = points
        self.frame = frame
        self.scan_seen = scan_seen
        self.summary = summary
        self.body = body
        self.candidates = candidates
        self.miss = miss

    def as_dict(self):
        """The result as the plain dict the app reads, with the report's fit, grade and description at the top."""
        d = {
            "solid": self.solid,
            "report": self.report,
            "match": self.match,
            "questions": self.questions,
            "revisable": self.revisable,
            "V": self.V,
            "F": self.F,
            "points": self.points,
            "frame": self.frame,
            "scan_seen": self.scan_seen,
            "summary": self.summary,
            "body": self.body,
            "candidates": self.candidates,
            "miss": self.miss,
        }
        if self.report:
            for k in ("fit", "grade", "description"):
                if k in self.report:
                    d[k] = self.report[k]
        return d


class Modeller(ext.ExtensionPoint):
    """Turns a scan and the user's notes into a CAD model. `id`, `name` and `version` are plain class attributes:
    the stable identifier, what the user sees, and the version shown beside it."""
    id = name = version = None
    revisable = False           # whether the model can be revised with words (the Update box is on when True)

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        """Model the scan (a dict: points, board, colours, and V, F when it is meshed) with the user's notes. For a
        revision, `previous` is the last result as a dict and `words` what the user asked for. `record` is a list
        a modeller that calls a model appends its calls to, for the model log. -> a Result."""
        raise NotImplementedError


def modes():
    """The modellers that load: {id: Modeller}, in the order the app lists them."""
    out = {}
    for e in ext.list_implementations("modeller", settings={}):
        if not e["broken"]:
            out[e["name"]] = ext.get("modeller", settings={"modeller": e["name"]})
    return out


def get_modeller(settings=None):
    """The chosen modeller, built; the description modeller when the setting is missing, unknown or broken."""
    return ext.get("modeller", settings=settings)


def register_modeller(modeller):
    """Register a modeller in code (tests, or a caller that builds one at run time). A plugin file needs no call."""
    if not isinstance(modeller, Modeller):
        raise TypeError(f"a modeller must be a Modeller, not {type(modeller).__name__}")
    if modeller.id in modes():
        raise ValueError(f"modeller {modeller.id!r} is already registered")
    ext.register("modeller", modeller.id, modeller.name, modeller.version, lambda m=modeller: m)
    return modeller


ext.declare("modeller", Modeller, "description", order=("surfaces",), title="Scan to CAD model", group="CAD model")
