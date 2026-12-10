#!/usr/bin/env python3
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a unit's vendor calibration files into the driver's own calibration folder.

Usage: import_calibration.py FOLDER [--out DIR]

FOLDER holds the files the vendor's software wrote when it calibrated the scanner: LeftCCF.txt, RightCCF.txt, TexCCF.txt and
plane_equation_left/_right.txt. They are only read (nothing of the vendor's is run) and no scanner is needed. Writes
cameras.json and laser/factory_planes.json to --out, by default the user's calibration folder, used before the example.
"""
import _bootstrap  # noqa: F401  (repo root on sys.path)
import argparse
import json
import os

from scandalous_plugins.drivers.einscan_hx import paths
from scandalous_plugins.drivers.einscan_hx.ccf import CAMERAS, VENDOR_FILE, load_ccf
from scandalous_plugins.drivers.einscan_hx.planes import FACTORY, FILE_FOR_FAN, load_planes


def convert(folder, out):
    """Write cameras.json and laser/factory_planes.json into `out` from the vendor's files in `folder`."""
    cameras = {name: [float(x) for x in load_ccf(os.path.join(folder, f)).raw] for name, f in VENDOR_FILE.items()}
    planes = {key: [[float(x) for x in row] for row in load_planes(os.path.join(folder, f))[1]]
              for key, f in FILE_FOR_FAN.items()}
    os.makedirs(os.path.join(out, "laser"), exist_ok=True)
    with open(os.path.join(out, CAMERAS), "w") as f:
        json.dump({"about": "camera calibration of this unit, from its vendor files (plugins/drivers/einscan_hx/calib/README.md)",
                   "cameras": cameras}, f, indent=1)
    with open(os.path.join(out, "laser", FACTORY), "w") as f:
        json.dump({"about": "factory laser planes of this unit, from its vendor files (plugins/drivers/einscan_hx/calib/README.md)",
                   "planes": planes}, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="the folder with LeftCCF.txt, RightCCF.txt, TexCCF.txt and plane_equation_*.txt")
    ap.add_argument("--out", default=paths.USER_CALIB)
    a = ap.parse_args()
    print("calibration written to", convert(a.folder, a.out))
