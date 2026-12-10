# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.gpu: the mesher's array work runs on the GPU when there is one and on the CPU otherwise, with the same numbers.

The first tests need no GPU (CI has none). The last ones compare the two and are skipped without one."""
from types import SimpleNamespace

import numpy as np
import pytest

from scandalous.geometry import fusion
from scandalous import gpu
from scandalous.geometry import fuse as cloud
from scandalous.geometry import mesh
from test_fusion import stripes_on


@pytest.fixture()
def no_gpu(monkeypatch):
    monkeypatch.setenv("HXSCAN_GPU", "0")
    gpu.reset()
    yield
    monkeypatch.undo()
    gpu.reset()


def test_switched_off_everything_is_numpy(no_gpu):
    assert gpu.cupy() is None and gpu.xp() is np and not gpu.on_gpu()
    assert gpu.run(lambda xp, a: xp.asarray(a) * 2, [1, 2]).tolist() == [2, 4]
    assert isinstance(gpu.cpu(np.arange(3)), np.ndarray)


def test_the_old_hxscan_gpu_switch_still_turns_the_gpu_off(monkeypatch):
    monkeypatch.setenv("HXSCAN_GPU", "0")
    monkeypatch.delenv("SCANDALOUS_GPU", raising=False)
    gpu.reset()
    assert gpu.cupy() is None and gpu.xp() is np and not gpu.on_gpu()


def test_scandalous_gpu_wins_when_both_are_set(monkeypatch):
    monkeypatch.setenv("HXSCAN_GPU", "0")
    monkeypatch.setenv("SCANDALOUS_GPU", "1")
    gpu.reset()
    try:
        # with the new switch on, the old one is ignored: the GPU is looked for as usual (none in CI)
        assert gpu.cupy() is None and gpu.xp() is np
    finally:
        gpu.reset()


def test_scandalous_gpu_alone_turns_the_gpu_off(monkeypatch):
    monkeypatch.setenv("SCANDALOUS_GPU", "0")
    monkeypatch.delenv("HXSCAN_GPU", raising=False)
    gpu.reset()
    assert gpu.cupy() is None and gpu.xp() is np and not gpu.on_gpu()


def test_a_failure_on_the_device_falls_back_to_the_cpu(monkeypatch):
    class Full(Exception):
        pass
    freed = []
    fake = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=Full)),
                           get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: freed.append(1)))
    monkeypatch.setattr(gpu, "_cupy", fake)
    seen = []

    def work(xp, a):
        seen.append(xp)
        if xp is fake:
            raise Full("device full")
        return xp.asarray(a).sum()

    assert gpu.run(work, [1, 2, 3]) == 6 and seen == [fake, np] and freed
    with pytest.raises(ValueError):                                            # a fault of the work's own still shows
        gpu.run(lambda xp, a: (_ for _ in ()).throw(ValueError("bug")), 1)


def test_a_full_device_is_left_alone(monkeypatch, no_gpu):
    # 2026-11-28: another program held 29 of 32 GB; every step tried the GPU, ran out of memory and started again
    assert gpu.room() is None and gpu.roomy()                                  # no GPU: nothing to be short of
    fake = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(mem_info=(1 << 30, 32 << 30))),
                           get_default_memory_pool=lambda: SimpleNamespace(free_all_blocks=lambda: None))
    monkeypatch.setattr(gpu, "_cupy", fake)
    assert gpu.room() == (1 << 30, 32 << 30) and not gpu.roomy() and gpu.roomy(need=1 << 29)
    seen = []
    gpu.hold(not gpu.roomy())
    assert gpu.cupy() is None and gpu.xp() is np
    assert gpu.run(lambda xp, a: seen.append(xp) or a, 5) == 5 and seen == [np]    # nothing is tried on the device
    assert gpu.room() == (1 << 30, 32 << 30)                                   # its room can still be asked while held
    gpu.hold(False)
    assert gpu.cupy() is fake


def test_the_mesher_runs_without_a_gpu(no_gpu):
    P, O, FR = stripes_on(lambda x, y: np.zeros_like(x), n_frames=8)
    field = fusion.fuse(P, O, FR, voxel=0.3, min_weight=0)
    assert field is not None and len(cloud.fuse(P, FR, O, cell=0.5)["points"]) > 100
    n, flat = mesh.estimate_normals(P, O, 16, radius=1.0)
    assert np.abs(n[:, 2]).mean() > 0.95


needs_gpu = pytest.mark.skipif(not gpu.on_gpu(), reason="no GPU here")


def both(f):
    """f() on the GPU and on the CPU."""
    import os
    g = f()
    old = os.environ.get("HXSCAN_GPU")
    os.environ["HXSCAN_GPU"] = "0"; gpu.reset()
    try:
        c = f()
    finally:
        os.environ.pop("HXSCAN_GPU") if old is None else os.environ.__setitem__("HXSCAN_GPU", old)
        gpu.reset()
    return g, c


@needs_gpu
def test_fusion_gives_the_same_field_on_the_gpu():
    P, O, FR = stripes_on(lambda x, y: 0.05 * x + 0.02 * y * y, n_frames=20)
    g, c = both(lambda: fusion.fuse(P, O, FR, voxel=0.2, min_weight=0))
    assert np.array_equal(g["key"], c["key"]) and np.array_equal(g["frames"], c["frames"])
    assert np.allclose(g["sdf"], c["sdf"], atol=1e-9) and np.allclose(g["weight"], c["weight"], atol=1e-9)


@needs_gpu
def test_normals_and_the_cloud_are_the_same_on_the_gpu():
    P, O, FR = stripes_on(lambda x, y: 0.05 * x + 0.02 * y * y, n_frames=20)
    (ng, fg), (nc, fc) = both(lambda: mesh.estimate_normals(P, O, 16, radius=1.0))
    assert np.allclose(ng, nc, atol=1e-6) and np.allclose(fg, fc, atol=1e-9)
    g, c = both(lambda: cloud.fuse(P, FR, O, cell=0.5))
    assert g["points"].shape == c["points"].shape and np.allclose(g["points"], c["points"], atol=1e-5)


@needs_gpu
def test_the_closed_surface_is_the_same_on_the_gpu():
    r = np.random.default_rng(0)
    N = r.normal(size=(20000, 3)); N /= np.linalg.norm(N, axis=1, keepdims=True)
    (Vg, Fg), (Vc, Fc) = both(lambda: mesh.poisson_surface(10 * N, N, voxel=0.5))    # a 10 mm ball
    assert abs(len(Vg) - len(Vc)) <= 0.01 * len(Vc)
    assert abs(np.linalg.norm(Vg, axis=1).mean() - np.linalg.norm(Vc, axis=1).mean()) < 1e-3
