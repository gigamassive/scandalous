# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The description modeller: the agent names the part and its features, the geometry is measured from the scan."""
from scandalous.cad import describe as D
from scandalous.cad import describe_ai as A
from scandalous.files import notes as N
from scandalous.interfaces.modeller import Modeller, Result


class DescriptionModeller(Modeller):
    """The description modeller: the agent names the part, the geometry is measured from the scan."""

    id, name, version = "description", "By description (agent)", "1.0"
    revisable = True

    def model(self, scan, notes=(), previous=None, words=None, log=print, record=None):
        if previous is None:
            P, frame = D.to_board(scan["points"], scan.get("board", ()))
            log("Looking at the scan and describing it…")
            colours = None
            if "colors" in scan and len(scan["colors"]) == len(P):
                colours = (scan["colors"], scan.get("colored"))
            # the notes go to the agent as words and as pictures of the painted regions
            def hint(body, cands):
                text, pictures = N.brief(list(notes), body, cands, frame, everything=True)
                w = "\n".join(p for p in (words, text) if p) or None
                return (w, pictures) if pictures else w
            r = A.model_scan(P, hint=hint, log=lambda m: None, colours=colours, record=record)
        else:
            P, frame = previous["points"], previous["frame"]
            log("Rewriting the description with your notes…")
            text, pictures = N.brief(list(notes), previous.get("body"), previous.get("candidates"), frame, everything=False)
            words = "\n".join(p for p in (words, text) if p) or None
            r = A.revise(previous, P, words, pictures=pictures, record=record)

        r["points"], r["frame"] = P, frame
        V, F = D.mesh(r["solid"])
        r["V"], r["F"] = D.from_board(V, frame), F
        r["scan_seen"] = D.from_board(r["grade"]["S"], frame)

        return Result(
            solid=r["solid"],
            report={"fit": r["fit"], "grade": r["grade"], "description": r["description"]},
            match=r["grade"],
            questions=r["fit"].get("questions", []),
            revisable=True,
            V=r["V"], F=r["F"],
            points=P, frame=frame,
            scan_seen=r["scan_seen"],
            summary=r.get("summary", ""),
            body=r.get("body"),
            candidates=r.get("candidates"),
            miss=r.get("miss"),
        )
