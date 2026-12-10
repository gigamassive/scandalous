# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The app records every live scan; this keeps that from filling the disk, and the file cache."""
import os
import threading

KEEP = 3                    # newest recordings kept
MAX_BYTES = 30e9            # and no more than this in total (a 30 s scan is about 4.4 GB)


def prune(folder, keep=KEEP, max_bytes=MAX_BYTES):
    """Delete the oldest *.raw files in `folder` beyond `keep` files or `max_bytes` in total. The newest is always
    kept. -> the paths removed."""
    try:
        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".raw")]
    except OSError:
        return []
    files.sort(key=os.path.getmtime, reverse=True)
    removed, total = [], 0
    for i, f in enumerate(files):
        total += os.path.getsize(f)
        if i and (i >= keep or total > max_bytes):
            try:
                os.remove(f)
                removed.append(f)
            except OSError:
                pass
    return removed


class Recording:
    """A raw recording being written; write() and close() as on a file.

    A scan writes about 90 MB a second, and what is written stays in the file cache, counted as this app's memory:
    two scans leave 15-20 GB of it behind just as the model is built, enough for systemd-oomd to kill the app in
    that step. A thread of the recording's own has the disk take what was written,
    every `step` bytes and once more on close, and gives those pages back; the writer never waits for the disk."""

    def __init__(self, path, step=256 << 20):
        self.name, self._f, self._step = path, open(path, "wb"), step
        self._written = self._mark = 0
        self._more, self._closing = threading.Event(), False
        self._thread = threading.Thread(target=self._settle, daemon=True)
        self._thread.start()

    def write(self, buf):
        self._f.write(buf)
        self._written += len(buf)
        if self._written - self._mark >= self._step:
            self._mark = self._written
            self._more.set()

    def close(self):
        """No more frames. Returns at once: the thread writes out the rest, releases it and closes the file."""
        self._closing = True
        self._more.set()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def _settle(self):
        while True:
            self._more.wait()
            self._more.clear()
            last = self._closing
            try:
                if last:
                    self._f.flush()
                os.fdatasync(self._f.fileno())
                os.posix_fadvise(self._f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except (OSError, ValueError, AttributeError):        # a full disk, or no such call here: the scan goes on
                pass
            if last:
                self._f.close()
                return
