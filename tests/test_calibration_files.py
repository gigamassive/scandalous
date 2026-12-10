# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The calibration that ships with the driver is in the driver's own format, and a unit's own replaces it.

No file written by the vendor's software is in the repository: the example calibration is cameras.json and
laser/factory_planes.json, and plugins/drivers/einscan_hx/tools/import_calibration.py makes the same two from a unit's vendor files."""
import importlib.util
import json
import os
import pathlib
import struct

import numpy as np

from scandalous_plugins.drivers.einscan_hx import ccf, paths
from scandalous_plugins.drivers.einscan_hx.planes import FACTORY, FILE_FOR_FAN, load_factory_fans

REPO = pathlib.Path(__file__).resolve().parent.parent


def vendor_camera_file(path, cam, obfuscated):
    """A camera file in the vendor's layout, written by us: 33 float64, the mono ones with the fixed integers added
    and 64 int32 of padding after them."""
    v = np.array(cam.raw, float)
    if obfuscated:
        for i, o in ccf._FILE_OFF.items():
            v[i] += o
    with open(path, "wb") as f:
        f.write(struct.pack("<33d", *v) + (bytes(64 * 4) if obfuscated else b""))


def vendor_folder(folder):
    from test_pipeline import vendor_plane_file
    for name, f in ccf.VENDOR_FILE.items():
        vendor_camera_file(folder / f, ccf.load_camera(paths.EXAMPLE_CALIB, name), obfuscated=name != "tex")
    fans = load_factory_fans(paths.EXAMPLE_CALIB)
    for key, f in FILE_FOR_FAN.items():
        vendor_plane_file(folder / f, fans[key].P)


def test_the_example_cameras_are_a_stereo_pair_and_a_colour_camera():
    cams = {n: ccf.load_camera(paths.EXAMPLE_CALIB, n) for n in ("left", "right", "tex")}
    for c in cams.values():
        assert np.allclose(c.R @ c.R.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(c.R) - 1) < 1e-9
    assert 170 < np.linalg.norm(ccf.stereo(cams["left"], cams["right"])[1]) < 182          # the baseline, mm
    assert all(np.all(np.abs(cams[n].dist) < 0.5) for n in ("left", "right"))


def test_a_vendor_camera_file_decodes_to_the_same_camera(tmp_path):
    for name in ("left", "right", "tex"):
        cam = ccf.load_camera(paths.EXAMPLE_CALIB, name)
        vendor_camera_file(tmp_path / "c.txt", cam, obfuscated=name != "tex")
        assert np.allclose(ccf.load_ccf(tmp_path / "c.txt").raw, cam.raw, atol=1e-12)


def test_importing_a_units_files_gives_a_calibration_folder_the_driver_reads(tmp_path):
    spec = importlib.util.spec_from_file_location("import_calibration", REPO / "plugins/drivers/einscan_hx/tools/import_calibration.py")
    tool = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(REPO / "plugins" / "drivers" / "einscan_hx" / "tools"))
    try:
        spec.loader.exec_module(tool)
    finally:
        sys.path.remove(str(REPO / "plugins" / "drivers" / "einscan_hx" / "tools"))
    (tmp_path / "vendor").mkdir()
    vendor_folder(tmp_path / "vendor")
    before = {f.name: f.read_bytes() for f in (tmp_path / "vendor").iterdir()}
    out = tool.convert(str(tmp_path / "vendor"), str(tmp_path / "mine"))
    assert {f.name: f.read_bytes() for f in (tmp_path / "vendor").iterdir()} == before      # only read
    for name in ("left", "right", "tex"):
        assert np.allclose(ccf.load_camera(out, name).raw, ccf.load_camera(paths.EXAMPLE_CALIB, name).raw, atol=1e-12)
    want = load_factory_fans(paths.EXAMPLE_CALIB)
    for key, fan in load_factory_fans(out).items():
        assert np.allclose(fan.P, want[key].P, atol=1e-12)
    assert paths.calib_dir(user=out) == out                         # a unit's own calibration is the one in use
    assert paths.calib_dir(user=str(tmp_path / "none")) == paths.EXAMPLE_CALIB


def test_the_test_run_uses_the_example_calibration():
    assert paths.CALIB == paths.EXAMPLE_CALIB and os.path.isfile(os.path.join(paths.CALIB, "laser", FACTORY))
    assert json.load(open(os.path.join(paths.CALIB, "cameras.json")))["cameras"].keys() == {"left", "right", "tex"}


def test_no_file_of_the_vendors_and_no_units_identity_is_in_the_repository():
    """Nothing written by the vendor's software is tracked: the calibration is ours, as text. Every tracked text
    file is also free of anything shaped like the HX's serials (a control serial after the word serial, a camera
    serial)."""
    import subprocess
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert files, "not a git checkout"
    vendor = [f for f in files if os.path.basename(f) in set(ccf.VENDOR_FILE.values()) | set(FILE_FOR_FAN.values())
              or f.endswith((".ple", ".dll", ".exe"))]
    assert not vendor, vendor
    binary = [f for f in files if f.startswith("plugins/drivers/einscan_hx/calib/") and b"\0" in (REPO / f).read_bytes()]
    assert not binary, binary
    import re
    shaped = re.compile(r"serial\W{0,12}[0-9A-F]{14}\b|\bSH\d{17}\b")
    named = []
    for f in files:
        try:
            text = (REPO / f).read_text()
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        if f != "tests/test_hid.py" and shaped.search(text):
            named.append(f)
    assert not named, named
