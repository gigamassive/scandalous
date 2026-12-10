# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os
import struct

import numpy as np
import pytest

from scandalous import paths
from scandalous.scanning.frames import FRAME_BYTES, FrameKind, split_frame
from scandalous_plugins.drivers.einscan_hx import v4l2

CAP = paths.CAPTURE


def synth(color=False):
    A = np.full((1024, 1280), 10, np.uint8)
    B = np.arange(1024 * 1280, dtype=np.uint32).astype(np.uint8).reshape(1024, 1280)
    slots = np.empty((1024, 320, 2, 4), np.uint8)
    slots[:, :, 0, :] = A.reshape(1024, 320, 4)[:, :, ::-1]
    slots[:, :, 1, :] = B.reshape(1024, 320, 4)[:, :, ::-1]
    if color:
        slots[:, :, 0, :] = np.frombuffer(b"\xaa\xaa\x55\x55", np.uint8)
    return slots.tobytes(), A, B


def test_split_mono():
    buf, A, B = synth()
    kind, (a, b) = split_frame(buf)
    assert kind is FrameKind.MONO and (a == A).all() and (b == B).all()


def test_split_color():
    buf, _, B = synth(color=True)
    kind, (c,) = split_frame(buf)
    assert kind is FrameKind.COLOR and (c == B).all()


def test_wrong_size():
    with pytest.raises(ValueError):
        split_frame(b"\0" * 100)


def test_v4l2_struct_sizes():
    assert struct.calcsize(v4l2.BUFFER_FMT) == 88
    assert v4l2.VIDIOC_DQBUF == 0xC0585611 and v4l2.VIDIOC_REQBUFS == 0xC0145608


@pytest.mark.skipif(not os.path.exists(f"{CAP}/frames_led.raw"), reason="no hardware capture")
def test_real_capture_alternates_and_is_smooth():
    d = open(f"{CAP}/frames_led.raw", "rb").read()
    kinds = [split_frame(d[i:i + FRAME_BYTES])[0] for i in range(0, len(d), FRAME_BYTES)]
    assert FrameKind.MONO in kinds and FrameKind.COLOR in kinds
    _, (a, b) = split_frame(d[kinds.index(FrameKind.MONO) * FRAME_BYTES:][:FRAME_BYTES])
    rough = lambda x: np.abs(np.diff(x.astype(int), axis=1)).mean()
    assert rough(a) < 7 and rough(b) < 7
    # pixel order inside 4-byte groups is reversed: decoded image must be smoother than the naive order
    raw = np.frombuffer(d[kinds.index(FrameKind.MONO) * FRAME_BYTES:][:FRAME_BYTES], np.uint8).reshape(1024, 320, 2, 4)
    assert rough(a) < rough(raw[:, :, 0, :].reshape(1024, 1280))
