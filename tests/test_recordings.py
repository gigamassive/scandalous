# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os

from scandalous.files.recordings import prune


def _files(tmp_path, sizes):
    for i, n in enumerate(sizes):
        f = tmp_path / f"hx_{i}.raw"
        f.write_bytes(b"x" * n)
        os.utime(f, (1000 + i, 1000 + i))               # hx_0 is the oldest
    (tmp_path / "notes.txt").write_text("kept")


def test_only_the_newest_recordings_are_kept(tmp_path):
    _files(tmp_path, [10, 10, 10, 10, 10])
    removed = prune(str(tmp_path), keep=3, max_bytes=1000)
    assert sorted(os.path.basename(f) for f in removed) == ["hx_0.raw", "hx_1.raw"]
    assert sorted(os.listdir(tmp_path)) == ["hx_2.raw", "hx_3.raw", "hx_4.raw", "notes.txt"]


def test_the_total_size_is_capped_but_the_newest_always_stays(tmp_path):
    _files(tmp_path, [10, 60, 50, 200])
    prune(str(tmp_path), keep=3, max_bytes=100)
    assert sorted(os.listdir(tmp_path)) == ["hx_3.raw", "notes.txt"]


def test_a_missing_folder_is_not_an_error(tmp_path):
    assert prune(str(tmp_path / "nowhere")) == []


def test_a_recording_is_handed_to_the_disk_and_out_of_the_file_cache_as_it_grows(tmp_path, monkeypatch):
    import threading

    from scandalous.files.recordings import Recording
    calls, released = [], threading.Event()
    real_sync = os.fdatasync

    def sync(fd):
        calls.append(("sync", os.fstat(fd).st_size)); real_sync(fd)

    def advise(fd, offset, length, advice):
        calls.append(("release", offset, length, advice)); released.set()

    monkeypatch.setattr(os, "fdatasync", sync)
    monkeypatch.setattr(os, "posix_fadvise", advise)
    rec = Recording(str(tmp_path / "scan.raw"), step=1000)
    rec.write(b"a" * 600)
    assert not released.wait(0.2)                                    # under the step: nothing to do yet
    rec.write(b"b" * 600)
    assert released.wait(5)                                          # the writer did not wait for this
    assert calls[0][0] == "sync" and calls[1] == ("release", 0, 0, os.POSIX_FADV_DONTNEED)
    rec.write(b"c" * 50)
    rec.close(); rec.join(5)
    assert calls[-2] == ("sync", 1250) and calls[-1][0] == "release"   # the rest goes out on close
    assert (tmp_path / "scan.raw").read_bytes() == b"a" * 600 + b"b" * 600 + b"c" * 50


def test_a_recording_survives_a_disk_that_refuses_to_sync(tmp_path, monkeypatch):
    from scandalous.files.recordings import Recording

    def refuse(fd):
        raise OSError("no space left")

    monkeypatch.setattr(os, "fdatasync", refuse)
    rec = Recording(str(tmp_path / "scan.raw"), step=10)
    rec.write(b"x" * 100)
    rec.close(); rec.join(5)
    assert not rec._thread.is_alive() and (tmp_path / "scan.raw").read_bytes() == b"x" * 100


def test_the_app_records_with_a_recording_that_frees_its_cache():
    import glob
    app = os.path.join(os.path.dirname(__file__), "..", "app")              # every module of the app
    src = "".join(open(p).read() for p in sorted(glob.glob(os.path.join(app, "**", "*.py"), recursive=True)))
    assert src.count("source.recording = Recording(") == 2 and 'source.recording = open(' not in src
