# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The worker that runs the chosen modeller, and the report shown for its result."""
import os

from PySide6 import QtCore

from scandalous.files import notes as N


from app.workers.job import Cancelled, Job


class CadModelWorker(Job):
    """Runs the chosen modeller off the UI thread. With `previous`, the user's notes (and `words`, if any) are
    applied to the earlier result instead. `notes` are the user's notes (scandalous.files.notes): the agent is told each with the
    place it is pinned to. `modeller` is the Modeller to run (None: the one chosen in the app's modeller box)."""
    done = QtCore.Signal(object, str)     # result dict (None on failure), message
    log = QtCore.Signal(str)
    CANCELLED = (None,)
    CANCEL_NOTE = "Cancelled: the CAD model was not made. An answer still on its way from the AI model is dropped."
    STEPS = (("model", 16.0), ("save", 1.0))        # one call to the agent (about 11 s) and the local fitting

    def __init__(self, scan, base, previous=None, words=None, notes=(), modeller=None):
        super().__init__()
        self.scan, self.base, self.previous, self.words, self.notes = scan, base, previous, words, list(notes)
        if modeller is None:
            from scandalous import ext
            modeller = ext.get("modeller")
        self.modeller = modeller

    def said(self, body, cands, frame):
        """What the user says, for the agent: the typed words and the notes with their places, and close pictures of
        the scan where notes were painted. -> (words | None, [(caption, picture)]). A painted region that is not level
        in the scan is added to `cands`."""
        text, pictures = N.brief(self.notes, body, cands, frame, everything=self.previous is None)
        return "\n".join(p for p in (self.words, text) if p) or None, pictures

    def keep_log(self, record, error=None):
        """Everything of this run goes in a folder beside the scan, BASE_model_log/<time>/: each picture and the text
        sent to Claude, each answer, what measuring it gave, and what went wrong. It is how a poor model is looked
        into afterwards."""
        import time
        from scandalous.cad import describe_ai as A
        try:
            folder = os.path.join(self.base + "_model_log", time.strftime("%Y%m%d_%H%M%S"))
            files = A.log_files(record, {"scan": os.path.basename(self.base), "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                         "kind": "first model" if self.previous is None else "update with notes",
                                         "words": self.words, "notes": [n.text for n in self.notes], "error": error})
            for name, data in files.items():
                os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(data)
            self.log_dir = folder
        except Exception:                                   # the log must never cost the model
            self.log_dir = None

    def run(self):
        import traceback
        record, self.log_dir = [], None
        try:
            self.step("model")
            result = self.modeller.model(
                self.scan, notes=self.notes, previous=self.previous, words=self.words,
                log=self.tell, record=record,
            )
            self.step("save")
            r = result.as_dict()
            # The description modeller writes its STEP and description.json beside the scan; the model log keeps
            # every call to the agent. Neither applies to a modeller that is not the description one.
            if self.modeller.id == "description":
                from scandalous.cad.step import write_cad_artifacts
                desc = {k: v for k, v in r["description"].items() if not k.startswith("_")}
                write_cad_artifacts(self.base, r["solid"].wrapped, None, r["V"], r["F"],
                                    step_suffix="_cad.step", json_suffix="_description.json",
                                    json_data={"description": desc, "measured": r["summary"].splitlines()},
                                    write_stl=False)
            self.keep_log(record)
            self.done.emit(r, f"CAD model saved to {self.base}_cad.step")
        except Cancelled:
            self.keep_log(record, "cancelled")
        except Exception as exc:
            self.keep_log(record, traceback.format_exc())
            where = f"  What was sent and what came back is in {self.log_dir}" if self.log_dir else ""
            self.done.emit(None, f"CAD model failed: {type(exc).__name__}: {exc}{where}")


def cad_report(r, notes=None):
    """What the user reads under the CAD model: what the agent saw, how well the model matches, what it asks.
    With `notes` (the window's), only what is about the whole part is listed: the rest is pinned on the model.
    A modeller that does not produce a description (e.g. surface fitting) shows its summary and match instead."""
    d = r.get("description")
    if d is None:
        # Surface-fitting modeller: no description, no agent, no questions.
        g = r.get("grade") or r.get("match", {})
        lines = [r.get("summary", ""), "",
                 "%.0f%% of the scan is within 0.3 mm of this model." % (100 * g.get("within2", 0.0))]
        if notes:
            whole = [n for n in notes if n.at is None]
            mine = [n for n in whole if n.said()]
            if mine:
                lines += ["", "Your notes about the whole part:"] + [("✓ " if n.used else "• ") + n.said() for n in mine]
        return "\n".join(lines)
    fit, g = r["fit"], r["grade"]
    lines = [d.get("seen", ""), "", "%.0f%% of the scan is within 0.3 mm of this model." % (100 * g["within2"]),
             "Colours on the model: grey = on the scan; red = the scan stands outside the model there; blue = the scan "
             "is inside it; full colour at 1 mm; dark = not scanned."]
    feats = ["%d %s" % (len(f["items"]) + len(f.get("unseen", [])), f["name"]) for f in fit.get("features", []) if f["items"]]
    if feats:
        lines.append("Modelled: " + ", ".join(feats) + ".")
    if fit.get("skipped"):
        lines.append("Could not build: " + "; ".join(fit["skipped"]) + ".")
    if fit.get("unexplained"):
        lines.append("%d place(s) on the part are not in the model." % len(fit["unexplained"]))
    if notes is None:
        if fit.get("questions"):
            lines += ["", "Questions:"] + ["• " + q for q in fit["questions"]]
        return "\n".join(lines)
    whole = [n for n in notes if n.at is None]
    asks = [n for n in whole if n.kind == "question" and not n.said()]
    if asks:
        lines += ["", "About the whole part, the agent asks:"] + ["• " + n.text for n in asks]
    mine = [n for n in whole if n.said()]
    if mine:
        lines += ["", "Your notes about the whole part:"] + [("✓ " if n.used else "• ") + n.said() for n in mine]
    pinned = sum(1 for n in notes if n.at is not None and n.kind == "question" and not n.said())
    if pinned:
        lines += ["", "%d question(s) are pinned on the model." % pinned]
    return "\n".join(lines)


def _count_surfaces(kinds):
    return sum(kinds.count(k) for k in ("plane", "cylinder", "cone", "sphere"))
