# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the HX driver's things live. Raw captures stay outside the repo.

Calibration belongs to one unit. The driver's calib/ folder holds one HX's calibration as an example, in the driver's
own format (plugins/drivers/einscan_hx/calib/README.md). A unit's own calibration, written by plugins/drivers/einscan_hx/tools/import_calibration.py,
lives in the user's config folder and is used instead whenever it is there."""
import os

from scandalous import paths as _core

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_CALIB = os.path.join(HERE, "calib")            # cameras.json, laser/: one unit's, shipped as an example
USER_CALIB = os.path.join(_core.config_dir(), "hx", "calib")       # this unit's own, once imported


def calib_dir(user=None, example=EXAMPLE_CALIB):
    """The calibration folder in use: the user's own when it holds a cameras.json, otherwise the example."""
    user = USER_CALIB if user is None else user
    return user if os.path.isfile(os.path.join(user, "cameras.json")) else example


CALIB = calib_dir()
LASER_CALIB = os.path.join(CALIB, "laser")
DATA = _core.DATA                            # raw captures (not in git)
CAPTURE = _core.CAPTURE
RAW_LASER = _core.RAW_LASER
AUTO_RECORDINGS = _core.AUTO_RECORDINGS
