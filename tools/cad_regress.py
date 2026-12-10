#!/usr/bin/env python3
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run every saved scan through to its CAD model again and say what got worse (scandalous.cad.regress). No API call, no scanner.

    tools/cad_regress.py                 compare against the baseline; exit 1 if any scan got worse
    tools/cad_regress.py --save          run and keep the result as the new baseline
    tools/cad_regress.py --only NAME     one scan (part of its file name)

Reads the scans in --corpus (default: the scans folder) and cad_baseline.json beside them. `make cad-regress` runs it.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path)
import argparse
import os
import subprocess
import sys

from scandalous import paths
from scandalous.cad import regress as R

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--corpus", default=paths.SCANS)
ap.add_argument("--baseline", default=None, help="default: cad_baseline.json in the corpus folder")
ap.add_argument("--save", action="store_true", help="keep this run as the baseline")
ap.add_argument("--only", default=None)
a = ap.parse_args()
corpus = a.corpus
baseline = a.baseline or os.path.join(corpus, "cad_baseline.json")
rows = {}
for name, path in R.scans(corpus).items():
    if a.only and a.only not in name:
        continue
    print("%s …" % name, end=" ", flush=True)
    rows[name] = R.replay(path)
    print(rows[name].get("error") or rows[name].get("skipped") or "%.0f%% within 0.3 mm, %.0f s" % (100 * rows[name]["within2"], rows[name]["seconds"]))
print()
print(R.table(rows))
if a.save:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        commit = ""
    if a.only and os.path.exists(baseline):
        rows = dict(R.load(baseline), **rows)
    R.save(baseline, rows, commit)
    print("\nbaseline saved: %s" % baseline)
    sys.exit(0)
if not os.path.exists(baseline):
    sys.exit("\nno baseline at %s: run with --save first" % baseline)
base = R.load(baseline)
if a.only:
    base = {k: v for k, v in base.items() if k in rows}
problems, notes = R.compare(base, rows)
print()
for line in notes:
    print("note: " + line)
for line in problems:
    print("WORSE: " + line)
print("%d scan(s), %d worse than the baseline" % (len(rows), len(problems)))
sys.exit(1 if problems else 0)
