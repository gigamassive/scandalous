# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laser lines on worker processes (scandalous.scanning.pool), and the scanner thread handing frames to them (app/scandalous.py Source).
No scanner: the frames are made here."""
import importlib.util
import os
from concurrent.futures import Future

import numpy as np
import pytest

from scandalous.scanning.frames import FRAME_BYTES, H, W, split_frame

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


def _frame(seed=0):
    """A mono frame as the camera sends it: a few leaning bright lines in both cameras, on noise."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[:H, :W]
    imgs = []
    for shift in (0.0, 60.0):
        img = rng.integers(5, 15, (H, W)).astype(np.float32)
        for x0 in (300, 520, 760):
            img += 180 * np.exp(-0.5 * ((xs - (x0 - shift + 0.2 * (ys - H / 2))) / 1.6) ** 2)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    slots = np.zeros((H, W // 4, 2, 4), np.uint8)
    slots[:, :, 0, ::-1] = imgs[0].reshape(H, W // 4, 4)
    slots[:, :, 1, ::-1] = imgs[1][::-1, ::-1].reshape(H, W // 4, 4)
    buf = slots.tobytes()
    assert len(buf) == FRAME_BYTES and np.array_equal(split_frame(buf)[1][0], imgs[0])
    return buf


def test_workers_return_what_the_reconstructor_returns_and_end_with_the_pool():
    """The worker processes reconstruct with the HX driver's reconstructor (the pool's worker calls
    `get_driver().reconstructor()`, which for the HX is `LaserReconstructor`), so the direct comparison uses
    the same one. Comparing against the real `LaserReconstructor` keeps the test independent of whether the
    driver's entry point is installed in the test environment: `get_driver()` falls back to the built-in fake
    driver when the entry point is absent, whose reconstructor is a different (synthetic) one and would never
    match what the worker reconstructs."""
    from scandalous.scanning.pool import LaserPool
    from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor
    recon, pool = LaserReconstructor(), LaserPool(workers=2)
    try:
        bufs = [_frame(k) for k in range(4)]
        known = np.array([[10.0, 5.0, 450.0]])
        futs = [pool.submit(b, known) for b in bufs]
        for b, f in zip(bufs, futs):
            P, info = f.result(timeout=60)
            P0, info0 = recon(split_frame(b)[1], known=known)
            assert np.array_equal(P, P0) and info == info0
        with pytest.raises(RuntimeError):                    # a frame the worker cannot read comes back as an error
            pool.submit(b"short", None).result(timeout=60)
        assert len(pool.submit(bufs[0], known).result(timeout=60)[0]) == len(recon(split_frame(bufs[0])[1], known=known)[0])
    finally:
        pool.close()
    for p in pool.procs:
        assert p.wait(timeout=10) == 0


class _Session:
    """Stands in for HandheldSession: every frame is tracked and in range; its points are its frame number."""

    def __init__(self):
        self.added = []

    def track(self, imgs, frame_id, laser=True):
        info = {"range": "ok", "tracked": True, "frame": frame_id}
        return info, ({"known": None, "frame": frame_id} if laser else None)

    def add(self, P, linfo, info, job):
        self.added.append(job["frame"])
        return P, dict(info, **linfo)


class _Pool:
    def __init__(self):
        self.futures = []

    def submit(self, buf, known):
        self.futures.append(Future())
        return self.futures[-1]

    def done(self, k):
        self.futures[k].set_result((np.full((1, 3), float(k), np.float32), {"segments": 1}))

    def close(self):
        pass


@pytest.fixture()
def src():
    from PySide6 import QtWidgets
    from scandalous.interfaces import mode as MODES
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    spec = importlib.util.spec_from_file_location("hxscan_pool", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = mod.Source(MODES.get_mode("handheld"), session=_Session())
    s.pool, s.out = _Pool(), []
    s.points.connect(lambda P, info: s.out.append((info["frame"], len(P))))
    return s


def _feed(src, n=1):
    for _ in range(n):
        src._emit(bytes(FRAME_BYTES)); src.frame_id += 1


def test_frames_are_handed_on_in_order_whenever_their_lines_come_back(src):
    _feed(src, 3)
    assert src.out == [] and len(src.pool.futures) == 3         # every frame went to the workers, none was waited for
    src.pool.done(1); src.pool.done(2)
    _feed(src)
    assert src.out == []                                        # frame 0 is still out: later frames wait behind it
    src.pool.done(0)
    _feed(src)
    assert src.out == [(0, 1), (1, 1), (2, 1)] and src.session.added == [0, 1, 2]
    src.pool.done(3); src.pool.done(4)
    src._drain(wait=True)                                       # the scan stops: what is still out is taken in
    assert [f for f, _ in src.out] == [0, 1, 2, 3, 4]


def test_a_live_scan_that_falls_behind_tracks_the_frame_and_leaves_its_lines(src):
    _feed(src, src.BACKLOG + 3)
    assert len(src.pool.futures) == src.BACKLOG and src.frames_skipped == 3
    for k in range(src.BACKLOG):
        src.pool.done(k)
    _feed(src)
    assert [f for f, _ in src.out] == list(range(src.BACKLOG + 3))      # skipped frames still report where the scanner is
    assert [n for _, n in src.out][src.BACKLOG:] == [0, 0, 0]
    assert len(src.pool.futures) == src.BACKLOG + 1 and src.frames_seen == src.BACKLOG + 4      # and lines are found again


def test_a_colour_pass_frame_goes_to_no_worker(src):
    src.color_pass = True
    _feed(src)
    assert src.pool.futures == [] and src.out == [(0, 0)]


def test_the_session_in_two_steps_is_the_session_in_one(monkeypatch):
    from scandalous.scanning import scan
    from scandalous_plugins.drivers.einscan_hx.recon import LaserReconstructor
    world = np.array([[0, 0, 460.0], [40, 0, 460], [0, 40, 460], [40, 40, 465], [80, 10, 455], [10, 80, 470]]) * scan.SCALE
    R, t = np.eye(3), np.array([5.0, 0.0, 0.0])
    monkeypatch.setattr(scan, "triangulate", lambda rig, l, r: (world - t) / scan.SCALE)
    lines = np.array([[1.0, 2.0, 455.0], [3.0, 4.0, 456.0]]) / scan.SCALE
    mono = (np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8))
    out = []
    for two in (False, True):
        S = scan.HandheldSession(recon=LaserReconstructor())
        S.map.pts = world.copy()
        monkeypatch.setattr(S.map, "update", lambda M: (True, R, t, 6, 0.05))
        monkeypatch.setattr(type(S.recon), "__call__", lambda self, mono, known=None: (lines, {"segments": 1}))
        for k in range(3):
            if two:
                info, job = S.track(mono, k)
                Wp, info = S.add(lines, {"segments": 1}, info, job)
            else:
                Wp, info = S.process(mono, k)
        out.append((Wp, info["distance"], S.surface_offset, S.frame_ids, len(S.poses)))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1:] == out[1][1:] and len(out[0][0]) == 2
