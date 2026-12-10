# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The raw capture loop and its reader (scandalous/scanning/capture.py): record a live capture to a .raw, read a .raw back as frames."""
from scandalous.scanning.capture import capture_to_file, iter_frames
from scandalous.scanning.frames import COLOR_MARK, FRAME_BYTES, FrameKind, split_frame


class Recording:
    """A capture that plays the given packed buffers, one per read."""

    def __init__(self, bufs):
        self.bufs = list(bufs)

    def read(self, timeout):
        if not self.bufs:
            return None
        return 0, 0.0, self.bufs.pop(0)


class Scanner:
    def __init__(self, bufs):
        self.cap = Recording(bufs)


def mono_buf(v=7):
    return bytes([v]) * FRAME_BYTES


def color_buf():
    return COLOR_MARK + bytes(FRAME_BYTES - len(COLOR_MARK))


def test_capture_to_file_writes_the_frames_and_counts_them(tmp_path):
    sc = Scanner([mono_buf(), mono_buf(), color_buf(), mono_buf()])
    path = str(tmp_path / "c.raw")
    n = capture_to_file(sc, path, 1.0, timeout=0.0)
    assert n == {FrameKind.MONO: 3, FrameKind.COLOR: 1}
    data = open(path, "rb").read()
    assert len(data) == 4 * FRAME_BYTES
    kinds = [split_frame(data[i * FRAME_BYTES:(i + 1) * FRAME_BYTES])[0] for i in range(4)]
    assert kinds == [FrameKind.MONO, FrameKind.MONO, FrameKind.COLOR, FrameKind.MONO]


def test_capture_to_file_writes_nothing_when_the_capture_stays_quiet(tmp_path):
    sc = Scanner([])
    path = str(tmp_path / "c.raw")
    n = capture_to_file(sc, path, 0.01, timeout=0.0)
    assert n == {FrameKind.MONO: 0, FrameKind.COLOR: 0}
    assert open(path, "rb").read() == b""


def test_iter_frames_reads_a_capture_back_in_order(tmp_path):
    path = str(tmp_path / "c.raw")
    with open(path, "wb") as f:
        f.write(mono_buf(1) + color_buf() + mono_buf(2))
    got = list(iter_frames(path))
    assert [kind for kind, _ in got] == [FrameKind.MONO, FrameKind.COLOR, FrameKind.MONO]
    a, b = got[0][1]
    assert (a == 1).all() and (b == 1).all()


def test_iter_frames_skips_a_trailing_partial_frame(tmp_path):
    path = str(tmp_path / "c.raw")
    with open(path, "wb") as f:
        f.write(mono_buf() + mono_buf()[: FRAME_BYTES // 2])
    got = list(iter_frames(path))
    assert len(got) == 1 and got[0][0] is FrameKind.MONO


def test_a_round_trip_keeps_every_frame(tmp_path):
    path = str(tmp_path / "c.raw")
    sc = Scanner([mono_buf(3), color_buf(), mono_buf(9)])
    capture_to_file(sc, path, 1.0, timeout=0.0)
    got = list(iter_frames(path))
    assert [kind for kind, _ in got] == [FrameKind.MONO, FrameKind.COLOR, FrameKind.MONO]
    a0, _ = got[0][1]
    a2, _ = got[2][1]
    assert (a0 == 3).all() and (a2 == 9).all()


def test_iter_frames_gives_each_frame_itself_with_no_index(tmp_path):
    """A caller loops `for i, (kind, imgs) in enumerate(iter_frames(path))`: each item is the frame itself, with no
    index of its own."""
    path = str(tmp_path / "c.raw")
    with open(path, "wb") as f:
        f.write(mono_buf(1) + color_buf())
    seen = [(i, kind) for i, (kind, imgs) in enumerate(iter_frames(path))]
    assert seen == [(0, FrameKind.MONO), (1, FrameKind.COLOR)]
