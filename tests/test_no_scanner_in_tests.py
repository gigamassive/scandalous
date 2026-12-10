# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os

import pytest


@pytest.mark.parametrize("path", ["/dev/hidraw0", "/dev/video0", b"/dev/hidraw3"])
def test_a_test_cannot_open_the_scanners_device_files(path):
    with pytest.raises(RuntimeError, match="Scanner must not be opened in tests"):
        os.open(path, os.O_RDWR)
    with pytest.raises(RuntimeError, match="Scanner must not be opened in tests"):
        open(path, "rb")


def test_other_files_still_open(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x")
    assert open(p).read() == "x"
    os.close(os.open(p, os.O_RDONLY))
