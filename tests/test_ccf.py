# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os

import numpy as np
import pytest

from scandalous import paths
from scandalous_plugins.drivers.einscan_hx.ccf import from_device_record, load_ccf, stereo

W = os.path.join(paths.DATA, "calib", "windows")
CAP = paths.CAPTURE
need = pytest.mark.skipif(not os.path.exists(f"{W}/LeftCCF.txt"), reason="no calibration files")


def is_rot(R):
    return np.allclose(R @ R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(R) - 1) < 1e-9


@need
def test_windows_files_decode_to_rotations():
    for f in ("LeftCCF.txt", "RightCCF.txt", "TexCCF.txt"):
        assert is_rot(load_ccf(f"{W}/{f}").R)


@need
def test_stereo_baseline_matches_device_calibration():
    R, t = stereo(load_ccf(f"{W}/LeftCCF.txt"), load_ccf(f"{W}/RightCCF.txt"))
    blobs = {o: open(f"{CAP}/userdata_{o:05d}.bin", "rb").read() for o in (0, 1536)}
    R2, t2 = stereo(*(from_device_record(b, 0) for b in blobs.values()))
    assert 170 < np.linalg.norm(t) < 182 and abs(np.linalg.norm(t) - np.linalg.norm(t2)) < 3
    ang = lambda M: np.degrees(np.arccos((np.trace(M) - 1) / 2))
    assert abs(ang(R) - ang(R2)) < 0.5


@need
def test_distortion_is_small():
    for f in ("LeftCCF.txt", "RightCCF.txt"):
        assert np.all(np.abs(load_ccf(f"{W}/{f}").dist) < 0.5)
