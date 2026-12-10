# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Laser lines reconstructed on several processes, so a scan uses every frame the cameras send.

The scanner sends 55 frames a second in a laser scan, and finding and pairing the lines of one frame takes about
45 ms on one core. Threads do not get past that: most of the work holds the interpreter lock. The frames are
independent once the scanner's position is known, so they go to worker processes; marker tracking stays in order on
the caller's thread (scandalous.scanning.scan.HandheldSession.track / add). The workers are plain `python -m
scandalous.scanning.pool` processes fed over pipes: multiprocessing's would import the program that started them.
"""
import os
import pickle
import queue
import subprocess
import sys
import threading
from concurrent.futures import Future


class LaserPool:
    WORKERS = 5          # 55 frames/s x 45 ms is 2.5 cores of work: twice that, for frames with many lines

    def __init__(self, workers=None):
        self.workers = workers or max(1, min(self.WORKERS, (os.cpu_count() or 2) - 2))
        self.jobs = queue.Queue()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
        self.procs = [subprocess.Popen([sys.executable, "-m", "scandalous.scanning.pool"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       env=env) for _ in range(self.workers)]
        self.alive = self.workers
        self._lock = threading.Lock()
        for p in self.procs:
            threading.Thread(target=self._serve, args=(p,), daemon=True).start()

    def submit(self, buf, known):
        """One raw mono frame (the bytes the camera sent) and the map's markers in the left-camera frame.
        -> future of (points Nx3 in the left-camera frame, info), what LaserReconstructor.__call__ returns."""
        fut = Future()
        if self.alive:
            self.jobs.put((fut, buf, known))
        else:
            fut.set_exception(RuntimeError("no laser worker is running"))
        return fut

    def _serve(self, proc):
        """One thread for each worker: hand it a frame, wait for its lines."""
        try:
            while (job := self.jobs.get()) is not None:
                fut, buf, known = job
                try:
                    pickle.dump((bytes(buf), known), proc.stdin, protocol=5)
                    proc.stdin.flush()
                    ok, out = pickle.load(proc.stdout)
                except Exception as e:                  # the worker is gone: this frame is lost, the thread ends
                    fut.set_exception(RuntimeError(f"laser worker stopped ({type(e).__name__})"))
                    break
                fut.set_result(out) if ok else fut.set_exception(RuntimeError(out))
        finally:
            with self._lock:
                self.alive -= 1
                last = self.alive == 0
            if last:                                    # nobody is left to do the frames still waiting
                while True:
                    try:
                        job = self.jobs.get_nowait()
                    except queue.Empty:
                        break
                    if job is not None:
                        job[0].set_exception(RuntimeError("no laser worker is running"))

    def close(self):
        for _ in self.procs:
            self.jobs.put(None)
        for p in self.procs:
            try:
                p.stdin.close()                         # a worker ends when its pipe does
            except OSError:
                pass


def _work():
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                       # anything printed goes to stderr, not into the replies
    from scandalous.scanning.frames import split_frame
    from scandalous.interfaces.driver import get_driver
    recon = get_driver().reconstructor()
    while True:
        try:
            buf, known = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            reply = (True, recon(split_frame(buf)[1], known=known))
        except Exception as e:
            reply = (False, f"{type(e).__name__}: {e}")
        pickle.dump(reply, out, protocol=5)
        out.flush()


if __name__ == "__main__":
    _work()
