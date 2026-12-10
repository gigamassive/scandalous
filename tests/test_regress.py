# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.cad.regress: saved scans replayed to CAD models and compared with a baseline."""
import numpy as np

from scandalous.cad import regress as R
from scandalous.files import scanfile as SF
from test_describe import cloud, slab

BOARD = np.array([0.0, 0, 0, 0, 0, 1])           # the scan lies on z = 0
GOOD = {"within": 0.90, "within2": 0.98, "median": 0.07, "far": 0.001, "points": 1000, "body": "box"}


def test_compare_flags_only_what_got_worse():
    base = {"a": GOOD, "b": GOOD, "c": GOOD, "d": {"error": "ValueError: x"}, "e": GOOD, "gone": GOOD,
            "f": {"error": "ValueError: x"}, "s": {"skipped": "no description in the file"}}
    now = {"a": dict(GOOD, within2=0.97),                                      # inside the tolerance
           "b": dict(GOOD, within=0.80, within2=0.90),                         # worse
           "c": {"error": "RuntimeError: the skin could not be built"},        # modelled before, fails now
           "d": {"error": "ValueError: x"},                                    # still fails
           "e": dict(GOOD, far=0.05),                                          # a chunk now far off
           "f": GOOD, "new": GOOD, "s": {"skipped": "no description in the file"}}
    problems, notes = R.compare(base, now)
    assert [p.split(":")[0] for p in problems] == ["b", "c", "e"]
    assert "within, within2" in problems[0] and "fails now" in problems[1] and "(far)" in problems[2]
    said = "\n".join(notes)
    assert "d: still fails" in said and "f: failed before, models now" in said
    assert "gone: in the baseline, not run now" in said and "new: new, not in the baseline" in said
    assert R.compare(base, base) == ([], ["d: still fails: ValueError: x", "f: still fails: ValueError: x"])
    moved = R.compare({"a": dict(GOOD, places="12:abc")}, {"a": dict(GOOD, places="14:def")})
    assert moved[0] == [] and "the places found on the part changed (12 -> 14 candidates)" in moved[1][0]


def test_a_scan_file_is_replayed_to_its_model_without_claude(tmp_path):
    P, _ = cloud(slab())
    desc = {"object": "slab", "body": {"shape": "box", "top": "flat", "edges": {"kind": "round", "where": "top"}}, "features": []}
    SF.save(str(tmp_path / "one.scandalous"), scan=dict(points=P.astype(np.float32), board=BOARD), cad={"description": desc})
    # a file an older version wrote as .hxscan is found and replayed too
    SF.save(str(tmp_path / "old.hxscan"), scan=dict(points=P.astype(np.float32), board=BOARD), cad={"description": desc})
    SF.save(str(tmp_path / "bare.scandalous"), scan=dict(points=P.astype(np.float32), board=BOARD))
    SF.save(str(tmp_path / "bad.scandalous"), scan=dict(points=P.astype(np.float32), board=BOARD),
            cad={"description": dict(desc, body={"shape": "pyramid"})})
    rows = {name: R.replay(path) for name, path in R.scans(str(tmp_path)).items()}
    assert set(rows) == {"one", "old", "bare", "bad"}
    assert rows["old"]["within2"] > 0.95
    assert rows["one"]["within2"] > 0.95 and rows["one"]["body"].startswith("slab: box 40.")
    assert "skipped" in rows["bare"] and "unknown shape of body" in rows["bad"]["error"]
    R.save(str(tmp_path / "base.json"), rows, "abc")
    assert R.compare(R.load(str(tmp_path / "base.json")), rows)[0] == []
    assert "FAILED" in R.table(rows) and "slab: box" in R.table(rows)


def test_older_loose_scans_join_the_collection(tmp_path):
    """A scan an older version saved as NAME_scan.npz with NAME_description.json beside it, lying in place on a level
    it found itself ("level", no marker board), is replayed like a scan file."""
    import json
    P, _ = cloud(slab())
    desc = {"object": "slab", "body": {"shape": "box", "top": "flat", "edges": {"kind": "round", "where": "top"}}, "features": []}
    np.savez(str(tmp_path / "old_scan.npz"), points=P.astype(np.float32), board=np.zeros(0), level=BOARD)
    with open(tmp_path / "old_description.json", "w") as f:
        json.dump({"description": desc, "measured": []}, f)
    np.savez(str(tmp_path / "bare_scan.npz"), points=P.astype(np.float32), board=BOARD)      # never modelled: not listed
    found = R.scans(str(tmp_path))
    assert list(found) == ["old"]
    row = R.replay(found["old"])
    assert row["within2"] > 0.95 and row["places"].split(":")[0].isdigit()


def test_a_new_scan_with_no_description_or_an_error_is_a_note_and_not_a_crash():
    """A scan saved since the baseline that cannot be replayed (no description in it, or it fails) is noted with
    its reason; the comparison still finishes."""
    problems, notes = R.compare({"a": GOOD}, {"a": GOOD, "plain": {"skipped": "no description in the file"},
                                              "broken": {"error": "ValueError: x"}})
    assert problems == []
    assert notes == ["broken: new, not in the baseline (error: ValueError: x)",
                     "plain: new, not in the baseline (no description in the file)"]
