# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The raw capture loop and the reader for it, one copy each.

    counts = capture_to_file(scanner, path, secs)   # record `secs` of the live capture to `path`
    for kind, images in iter_frames(path): ...      # the frames of a saved .raw, in order

A capture file holds whole frames of frames.FRAME_BYTES; `iter_frames` skips a trailing partial frame. The emitters
stay with the caller: nothing here turns one on or off, so a capture tool keeps its own `finally: c.safe_idle()`.
"""
import time

from scandalous.scanning.frames import FRAME_BYTES, FrameKind, split_frame


def capture_to_file(scanner, path, secs, timeout=1.0):
    """Record `secs` of `scanner`'s live capture to `path` (packed frames). -> {FrameKind: frames written}."""
    n = {FrameKind.MONO: 0, FrameKind.COLOR: 0}
    t0 = time.time()
    with open(path, "wb") as f:
        while time.time() - t0 < secs:
            r = scanner.cap.read(timeout)
            if r:
                f.write(r[2]); n[split_frame(r[2])[0]] += 1
    return n


def iter_frames(path):
    """The frames of a saved .raw capture, in order: (kind, images) for each whole frame."""
    with open(path, "rb") as f:
        while (buf := f.read(FRAME_BYTES)) and len(buf) == FRAME_BYTES:
            yield split_frame(buf)
