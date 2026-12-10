# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU, when there is one. The mesher's heavy array work runs on it through CuPy and on the CPU through numpy
otherwise; the two give the same numbers to rounding. CuPy is optional (`uv sync --group gpu`) and nothing else in
the core imports it.

    out = gpu.run(f, a, b)     # f(xp, a, b) with xp = cupy, or numpy with no GPU, SCANDALOUS_GPU=0 or a failed GPU run
    a = gpu.cpu(a)             # back as a numpy array, whichever it was
    gpu.hold(not gpu.roomy())  # too full for a scan: leave the device alone, so nothing is tried there only to fail
"""
import os
import threading

import numpy as np

_cupy = False        # False: not looked for yet; None: not there
_lock = threading.Lock()
_held = False        # True: there is a GPU, but it is left alone for now
NEED = 8 << 30       # bytes free for meshing a scan of about a million points (its normals alone take near 6 GB)


def cupy():
    """The cupy module when a GPU can be used, else None. Asked once; SCANDALOUS_GPU=0 turns the GPU off (the old
    HXSCAN_GPU=0 is still honoured when SCANDALOUS_GPU is not set)."""
    global _cupy
    with _lock:                                                        # the app looks from two threads
        if _cupy is False:
            found = None
            if os.environ.get("SCANDALOUS_GPU", os.environ.get("HXSCAN_GPU", "1")) != "0":
                try:
                    import cupy as cp
                    if cp.cuda.runtime.getDeviceCount() > 0:
                        cp.linalg.eigh(cp.eye(3))                      # the device, the compiler and the solver all work
                        found = cp
                except Exception:
                    found = None
            _cupy = found
    return None if _held else _cupy


def room():
    """(free, total) bytes on the GPU right now, or None when there is none. Other programs share the device."""
    global _held
    was, _held = _held, False
    try:
        cp = cupy()
        return None if cp is None else tuple(int(v) for v in cp.cuda.Device().mem_info)
    except Exception:
        return None
    finally:
        _held = was


def roomy(need=NEED):
    """Whether the GPU has room for a scan. True too when there is no GPU: then there is nothing to be short of."""
    r = room()
    return r is None or r[0] >= need


def hold(yes=True):
    """Leave the GPU alone (everything runs on the CPU) until hold(False)."""
    global _held
    _held = bool(yes)


def xp():
    return cupy() or np


def on_gpu():
    return cupy() is not None


def cpu(a):
    """Any array -> numpy."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def free():
    """Give the device's memory back between stages."""
    cp = cupy()
    if cp is not None:
        cp.get_default_memory_pool().free_all_blocks()


def run(f, *args, **kw):
    """f(xp, ...) on the GPU when there is one, and on the CPU when there is not or the GPU run fails: the device may
    be full (other programs share it) or its libraries may refuse. A fault of f's own then shows on the CPU run."""
    cp = cupy()
    if cp is not None:
        try:
            return f(cp, *args, **kw)
        except Exception:
            pass
        finally:
            free()
    return f(np, *args, **kw)


def reset():
    """Look for the GPU again (tests switch it off and on)."""
    global _cupy, _held
    _cupy, _held = False, False
