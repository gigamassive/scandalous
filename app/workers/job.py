# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A long job off the UI thread that reports its progress, and where its heavy steps run."""

from PySide6 import QtCore




# The steps from STOP to a saved mesh and the seconds each took on the CPU: cleaning per million points
# scanned, the rest on the 700,000 points that scan kept. Cleaning is the longest, half of it aligning the frames.
MESH_STEPS = (("clean", 32.0), ("sort", 1.0), ("save", 1.0), ("cloud", 8.0), ("mesh", 21.0), ("write", 1.5))


class Cancelled(BaseException):
    """Raised inside a job at its next safe point after it was cancelled. Not an Exception, so the pipeline's own
    `except Exception` clauses (a model that could not be asked, a plugin that failed) do not swallow it."""


class Job(QtCore.QThread):
    """A long job off the UI thread that says how far along it is: STEPS names its steps with about how many seconds
    each takes, and step(name) says which one starts now. The window's bar moves through them.

    A job can be cancelled. cancel() only sets a flag; the job stops at its next safe point: the start of a step, or
    a line it logs (`tell`), which the long pipeline calls do often. It never stops in the middle of writing a file,
    and after a cancel it writes none: every write comes after a step() or a tell(). A call that cannot be
    interrupted (a request to the AI model) runs to its end and its answer is dropped. The window does not wait for
    any of this: it goes back to where it was at once (app.window.scanning.cancel_job)."""
    progress = QtCore.Signal(float, float, float)   # this step runs from, to (0..1 of the job), and about how long (s)
    STEPS = ()
    CANCELLED = ()          # what `done` carries, before the message, when the job did not finish
    CANCEL_NOTE = "Cancelled."
    cancelled = False

    def cancel(self):
        self.cancelled = True

    def check(self):
        if self.cancelled:
            raise Cancelled()

    def tell(self, message):
        """A line for the log, and a safe point to stop at."""
        self.check()
        self.log.emit(message)

    def step(self, name, scale=1.0):
        self.check()
        names = [n for n, _ in self.STEPS]
        secs = [t for _, t in self.STEPS]
        i, total = names.index(name), sum(secs)
        self.progress.emit(sum(secs[:i]) / total, sum(secs[:i + 1]) / total, secs[i] * scale)


def gpu_for_job():
    """Use the GPU for the job starting now only if it has room: other programs share it, and a step that runs out of
    memory there has only wasted time. -> where the heavy work will run, in words."""
    from scandalous import gpu
    room = gpu.room()
    gpu.hold(room is not None and room[0] < gpu.NEED)
    if room is None:
        return "the CPU"
    if room[0] < gpu.NEED:
        return "the CPU (the GPU is full: %.1f of %.0f GB free)" % (room[0] / 2**30, room[1] / 2**30)
    return "the GPU"


def gpu_warning():
    """Words for the user when a GPU is there but another program fills it, else None."""
    from scandalous import gpu
    room = gpu.room()
    if room is None or room[0] >= gpu.NEED:
        return None
    return ("The GPU is busy with another program (%.1f of %.0f GB free), so the model will be built on the CPU: "
            "slower, same result." % (room[0] / 2**30, room[1] / 2**30))
