# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A log of the moments the window stopped answering, and what its thread was doing then.

The window's thread beats a few times a second. Another thread watches the beat: when it has been missing for longer
than STALL_LIMIT it notes where the window's thread is (its stack), and when the beat comes back it writes one entry: when,
for how long, what the app was doing, and the stack. The log says which work must move off the window's thread; it
holds file names, line numbers and function names, nothing of a scan."""
import os
import sys
import threading
import time
import traceback

STALL_LIMIT = 0.15        # s without a beat before the window counts as stalled
STALL_BEAT_MS = 40        # how often the window's thread beats
STALL_LOG_MOST = 1_000_000    # bytes: a log past this starts again


class StallWatch:
    def __init__(self, path, state=None, limit=STALL_LIMIT, clock=time.monotonic):
        """path: the log file. state: a callable giving a short line on what the app is doing (called on the
        window's thread after a stall), or None."""
        self.path, self.state, self.limit, self.clock = path, state, limit, clock
        self.thread_id = threading.get_ident()      # made on the window's thread
        self.last = clock()
        self._seen = None                           # the stack taken during the stall under way
        self._stop = threading.Event()
        self._watcher = None

    # ---- on the window's thread ----------------------------------------------------------------------------------

    def beat(self):
        now = self.clock()
        gap, seen, self.last, self._seen = now - self.last, self._seen, now, None
        if seen is not None and gap > self.limit:
            self.write(gap, seen)

    def write(self, seconds, stack):
        try:
            what = self.state() if self.state is not None else ""
        except Exception as e:
            what = f"({type(e).__name__})"
        entry = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {seconds * 1000:.0f} ms  {what}\n{stack}\n"
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            mode = "w" if os.path.exists(self.path) and os.path.getsize(self.path) > STALL_LOG_MOST else "a"
            with open(self.path, mode) as f:
                f.write(entry)
        except OSError:
            pass                                    # a full disk must not stop the app

    # ---- on the watcher's thread ---------------------------------------------------------------------------------

    def look(self):
        """One look at the beat: a stall under way gets its stack taken, once."""
        if self._seen is None and self.clock() - self.last > self.limit:
            frame = sys._current_frames().get(self.thread_id)
            if frame is not None:
                self._seen = where(frame)

    def start(self):
        def watch():
            while not self._stop.wait(self.limit / 3):
                self.look()
        self._watcher = threading.Thread(target=watch, name="stall-watch", daemon=True)
        self._watcher.start()

    def stop(self):
        self._stop.set()


def where(frame, most=8):
    """The innermost frames of a stack as short lines, 'file:line function', paths relative to the repo."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    lines = []
    for f in traceback.extract_stack(frame)[-most:]:
        name = f.filename[len(root):] if f.filename.startswith(root) else os.path.join("…", os.path.basename(f.filename))
        lines.append(f"    {name}:{f.lineno} {f.name}")
    return "\n".join(lines)


def watch_window(window, path):
    """Start the log for a window: its thread beats on a timer, and each entry says what the app was doing."""
    from PySide6 import QtCore

    def state():
        src = getattr(window, "source", None)
        if src is None:
            return "idle"
        return "scanning" + (", paused" if getattr(src, "paused", False) else "") + f", {getattr(window, 'cloud_n', 0):,} points drawn"

    w = StallWatch(path, state)
    timer = QtCore.QTimer(window)
    timer.setInterval(STALL_BEAT_MS)
    timer.timeout.connect(w.beat)
    timer.start()
    w.start()
    window._stall_watch = w
    return w
