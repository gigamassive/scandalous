# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The stall log: when the window's thread stops answering, what it was doing is written down (app/stall.py)."""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.stall import StallWatch, where  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_a_stall_is_written_with_its_length_what_the_app_was_doing_and_where_the_thread_was(tmp_path):
    clock = Clock()
    log = tmp_path / "data" / "ui_stalls.log"
    w = StallWatch(str(log), state=lambda: "scanning, 1,200 points drawn", limit=0.15, clock=clock)
    clock.t += 0.04; w.look(); w.beat()                     # beating in time: nothing is taken, nothing written
    assert w._seen is None and not log.exists()
    clock.t += 0.4; w.look()                                # the beat is late: the watcher takes the stack, once
    first = w._seen
    assert first and "test_stall.py" in first
    clock.t += 0.3; w.look()
    assert w._seen is first
    w.beat()                                                # the window is back: one entry
    text = log.read_text()
    assert "700 ms  scanning, 1,200 points drawn" in text and "test_stall.py" in text and text.count(" ms  ") == 1
    clock.t += 0.04; w.look(); w.beat()
    assert log.read_text() == text


def test_the_stack_is_of_the_windows_thread_taken_from_another(tmp_path):
    """The watcher runs on its own thread and reads the stack of the thread the watch was made on."""
    w = StallWatch(str(tmp_path / "log"), limit=0.05)
    w.start()
    def slow_work_in_the_window():
        time.sleep(0.3)
    slow_work_in_the_window()
    w.stop()
    w.beat()
    text = (tmp_path / "log").read_text()
    assert "slow_work_in_the_window" in text and threading.current_thread().name == "MainThread"


def test_the_log_holds_names_and_lines_only_and_starts_again_when_it_is_long(tmp_path, monkeypatch):
    import app.stall as S
    line = where(sys._getframe())
    assert "tests/test_stall.py" in line and str(tmp_path) not in line and os.path.expanduser("~") not in line
    monkeypatch.setattr(S, "STALL_LOG_MOST", 200)
    w = StallWatch(str(tmp_path / "log"))
    for _ in range(4):
        w.write(0.5, "    x" * 20)
    assert os.path.getsize(tmp_path / "log") < 400


def test_a_log_that_cannot_be_written_does_not_stop_the_app(tmp_path):
    (tmp_path / "file").write_text("")
    StallWatch(str(tmp_path / "file" / "log")).write(0.5, "stack")      # its folder is a file: no error
