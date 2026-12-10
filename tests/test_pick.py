# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the point-picking helpers (scandalous/geometry/pick.py) and the PointPickDialog state."""
import importlib.util
import os
import unittest.mock as mock

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

# ---------------------------------------------------------------------------
# scandalous.geometry.pick – pure-NumPy functions
# ---------------------------------------------------------------------------

from scandalous.geometry.pick import nearest_on_ray, unproject_ray


# --- nearest_on_ray ---------------------------------------------------------

def test_nearest_on_ray_empty_cloud_returns_minus_one():
    pts = np.zeros((0, 3), float)
    idx, dist = nearest_on_ray([0, 0, 0], [0, 0, 1], pts)
    assert idx == -1
    assert dist == float("inf")


def test_nearest_on_ray_exact_hit_distance_is_zero():
    pts = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    idx, dist = nearest_on_ray([0, 0, 0], [0, 0, 1], pts)
    assert idx == 0
    assert dist == pytest.approx(0.0, abs=1e-9)


def test_nearest_on_ray_picks_closest_perpendicular():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-50, 50, (500, 3))
    # Ray along z axis from origin
    origin = np.array([0.0, 0.0, 0.0])
    direction = np.array([0.0, 0.0, 1.0])
    idx, dist = nearest_on_ray(origin, direction, pts)
    # Verify: the returned index really is the closest-to-ray point
    v = pts - origin
    t = v @ direction
    closest = origin + t[:, None] * direction
    expected_dists = np.linalg.norm(pts - closest, axis=1)
    assert expected_dists[idx] == pytest.approx(dist, abs=1e-9)
    assert expected_dists[idx] == pytest.approx(expected_dists.min(), abs=1e-9)


def test_nearest_on_ray_direction_need_not_be_unit():
    pts = np.array([[0.0, 0.0, 10.0]])
    # Double-length direction; result should be the same
    idx1, d1 = nearest_on_ray([0, 0, 0], [0, 0, 1], pts)
    idx2, d2 = nearest_on_ray([0, 0, 0], [0, 0, 2], pts)
    assert idx1 == idx2 == 0
    assert d1 == pytest.approx(d2, abs=1e-9)


def test_nearest_on_ray_ray_beside_all_points():
    pts = np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 5.0]])
    # Ray is along z through origin; both pts are 10 units to the side
    idx, dist = nearest_on_ray([0, 0, 0], [0, 0, 1], pts)
    assert idx in (0, 1)
    assert dist == pytest.approx(10.0, abs=1e-9)


def test_nearest_on_ray_zero_direction_returns_minus_one():
    pts = np.array([[1.0, 0.0, 0.0]])
    idx, dist = nearest_on_ray([0, 0, 0], [0, 0, 0], pts)
    assert idx == -1
    assert dist == float("inf")


def test_nearest_on_ray_1d_input_rejected():
    """Non-(N,3) input returns -1."""
    idx, dist = nearest_on_ray([0, 0, 0], [0, 0, 1], np.array([1.0, 2.0, 3.0]))
    assert idx == -1
    assert dist == float("inf")


# --- unproject_ray ----------------------------------------------------------

def test_unproject_ray_identity_mvp_center_is_straight_ahead():
    """With an identity MVP the screen centre maps to a ray pointing in +z."""
    mvp_inv = np.eye(4)
    # Screen centre: (W/2, H/2) → NDC (0, 0)
    origin, direction = unproject_ray(50, 50, 100, 100, mvp_inv)
    assert direction == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


def test_unproject_ray_output_is_unit_length():
    rng = np.random.default_rng(42)
    # Random invertible matrix
    M = rng.standard_normal((4, 4))
    M[3, 3] = 1.0   # keep homogeneous row well-conditioned
    _, direction = unproject_ray(30, 70, 200, 150, M)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-9)


def test_unproject_ray_top_left_differs_from_bottom_right():
    # With an identity MVP inverse the ray direction is always [0,0,1] (no
    # perspective divergence), but the ray *origins* map to different world
    # positions – verify the two corners produce distinct origins.
    mvp_inv = np.eye(4)
    o_tl, _ = unproject_ray(0, 0, 100, 100, mvp_inv)
    o_br, _ = unproject_ray(100, 100, 100, 100, mvp_inv)
    assert not np.allclose(o_tl, o_br)


def test_unproject_ray_viewport_scaling():
    """Doubling both screen coords and viewport size gives the same ray."""
    mvp_inv = np.eye(4)
    _, d1 = unproject_ray(30, 40, 100, 100, mvp_inv)
    _, d2 = unproject_ray(60, 80, 200, 200, mvp_inv)
    assert d1 == pytest.approx(d2, abs=1e-6)


# ---------------------------------------------------------------------------
# PointPickDialog state (no GL rendering required)
# ---------------------------------------------------------------------------

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="session")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_pick", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _fake_scan(n=200, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-30, 30, (n, 3)).astype(np.float32)
    return {"points": pts, "origins": pts + rng.uniform(-5, 5, pts.shape).astype(np.float32),
            "frames": np.zeros(n, np.int32), "board": np.zeros(0)}


@pytest.fixture()
def dlg(qapp, hxmod):
    """Return a PointPickDialog built with two fake scans.  No GL rendering needed."""
    d = hxmod.PointPickDialog(_fake_scan(), _fake_scan(seed=1))
    yield d
    d.close()


# --- initial state ----------------------------------------------------------

def test_dialog_starts_with_no_picks(dlg):
    assert dlg._fixed_picks == []
    assert dlg._moving_picks == []


def test_align_btn_disabled_at_start(dlg):
    assert not dlg._align_btn.isEnabled()


def test_accept_btn_disabled_at_start(dlg):
    assert not dlg._accept_btn.isEnabled()


def test_undo_btn_disabled_at_start(dlg):
    assert not dlg._undo_btn.isEnabled()


# --- adding picks -----------------------------------------------------------

def _pt(x, y, z):
    return np.array([x, y, z], float)


def test_add_fixed_pick_increments_list(dlg):
    dlg._add_fixed_pick(_pt(1, 0, 0))
    assert len(dlg._fixed_picks) == 1


def test_add_moving_pick_increments_list(dlg):
    dlg._add_moving_pick(_pt(0, 1, 0))
    assert len(dlg._moving_picks) == 1


def test_undo_btn_enabled_after_first_pick(dlg):
    dlg._add_fixed_pick(_pt(0, 0, 0))
    assert dlg._undo_btn.isEnabled()


def test_align_btn_disabled_with_fewer_than_min_pairs(dlg):
    for i in range(dlg.MIN_PAIRS - 1):
        dlg._add_fixed_pick(_pt(i, 0, 0))
        dlg._add_moving_pick(_pt(i, 1, 0))
    assert not dlg._align_btn.isEnabled()


def test_align_btn_enabled_at_min_pairs(dlg):
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i), 0, 0))
        dlg._add_moving_pick(_pt(float(i), 1, 0))
    assert dlg._align_btn.isEnabled()


def test_align_btn_enabled_requires_both_sides(dlg):
    # 3 fixed but 0 moving → Align should still be disabled
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i), 0, 0))
    assert not dlg._align_btn.isEnabled()


# --- undo -------------------------------------------------------------------

def test_undo_removes_from_longer_list(dlg):
    dlg._add_fixed_pick(_pt(0, 0, 0))
    dlg._add_fixed_pick(_pt(1, 0, 0))  # fixed now longer
    dlg._add_moving_pick(_pt(0, 1, 0))
    dlg._undo()
    assert len(dlg._fixed_picks) == 1
    assert len(dlg._moving_picks) == 1


def test_undo_removes_last_added_when_equal(dlg):
    # fixed then moving → moving was last-added, so undo removes moving
    dlg._add_fixed_pick(_pt(0, 0, 0))
    dlg._add_moving_pick(_pt(0, 1, 0))
    dlg._undo()
    assert len(dlg._fixed_picks) == 1
    assert len(dlg._moving_picks) == 0


def test_undo_removes_fixed_when_last_added_is_fixed(dlg):
    # moving then fixed → fixed was last-added, so undo removes fixed
    dlg._add_moving_pick(_pt(0, 1, 0))
    dlg._add_fixed_pick(_pt(0, 0, 0))
    dlg._undo()
    assert len(dlg._fixed_picks) == 0
    assert len(dlg._moving_picks) == 1


def test_undo_all_disables_undo_btn(dlg):
    dlg._add_fixed_pick(_pt(0, 0, 0))
    dlg._undo()
    assert not dlg._undo_btn.isEnabled()


def test_undo_on_empty_state_does_nothing(dlg):
    # Should not raise
    dlg._undo()
    assert dlg._fixed_picks == []


def test_undo_invalidates_alignment(dlg, hxmod):
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i * 10), 0, 0))
        dlg._add_moving_pick(_pt(float(i * 10), 5, 0))
    # Fake an alignment result
    dlg._R = np.eye(3)
    dlg._t = np.zeros(3)
    dlg._refresh_ui()
    assert dlg._accept_btn.isEnabled()
    dlg._undo()
    assert dlg._R is None
    assert not dlg._accept_btn.isEnabled()


# --- alignment (mocked) -----------------------------------------------------

def test_align_calls_align_from_pairs_and_sets_R(dlg, hxmod):
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i * 10), 0, 0))
        dlg._add_moving_pick(_pt(float(i * 10), 5, 0))

    fake_R = np.eye(3)
    fake_t = np.array([0.0, 5.0, 0.0])
    with mock.patch("scandalous.geometry.merge.align_from_pairs", return_value=(fake_R, fake_t)) as af, \
         mock.patch("scandalous.geometry.merge.refine_pairs_icp", return_value=(fake_R, fake_t)):
        dlg._align()
        af.assert_called_once()

    assert dlg._R is not None
    assert dlg._accept_btn.isEnabled()


def test_align_failure_shows_message_and_leaves_R_none(dlg, hxmod):
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i * 10), 0, 0))
        dlg._add_moving_pick(_pt(float(i * 10), 5, 0))

    with mock.patch("scandalous.geometry.merge.align_from_pairs", side_effect=ValueError("bad")), \
         mock.patch.object(QtWidgets.QMessageBox, "warning"):
        dlg._align()

    assert dlg._R is None
    assert not dlg._accept_btn.isEnabled()


# --- pair_spec --------------------------------------------------------------

def test_pair_spec_none_before_alignment(dlg):
    for i in range(dlg.MIN_PAIRS):
        dlg._add_fixed_pick(_pt(float(i), 0, 0))
        dlg._add_moving_pick(_pt(float(i), 1, 0))
    assert dlg.pair_spec() is None


def test_pair_spec_has_correct_shape_after_alignment(dlg):
    pts_f = [_pt(float(i * 10), 0, 0) for i in range(dlg.MIN_PAIRS)]
    pts_m = [_pt(float(i * 10), 5, 0) for i in range(dlg.MIN_PAIRS)]
    for pf, pm in zip(pts_f, pts_m):
        dlg._add_fixed_pick(pf)
        dlg._add_moving_pick(pm)
    # Inject alignment directly
    dlg._R = np.eye(3)
    dlg._t = np.zeros(3)
    dlg._refresh_ui()
    spec = dlg.pair_spec()
    assert spec is not None
    n = dlg.MIN_PAIRS
    assert np.asarray(spec["fixed"]).shape == (n, 3)
    assert np.asarray(spec["moving"]).shape == (n, 3)


def test_pair_spec_uses_min_of_both_lists(dlg):
    for i in range(dlg.MIN_PAIRS + 1):
        dlg._add_fixed_pick(_pt(float(i), 0, 0))
    for i in range(dlg.MIN_PAIRS):
        dlg._add_moving_pick(_pt(float(i), 1, 0))
    dlg._R = np.eye(3)
    dlg._t = np.zeros(3)
    dlg._refresh_ui()
    spec = dlg.pair_spec()
    assert len(spec["fixed"]) == dlg.MIN_PAIRS


# ---------------------------------------------------------------------------
# Main window: pick button state and open_pick_dialog integration
# ---------------------------------------------------------------------------

class _FakeSourceForPick(QtCore.QObject):
    """Minimal stand-in for Source used in Main-window tests (pick module)."""
    frame = QtCore.Signal(object, object)
    points = QtCore.Signal(object, dict)
    info = QtCore.Signal(dict)
    error = QtCore.Signal(str)
    button = QtCore.Signal(str)
    note = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, preset, replay=None, reconstruct=False, session=None):
        super().__init__()
        self.preset = preset
        self.replay = replay
        self.session = session
        self.paused = False
        self.running = True
        self.brightness = 8
        self.sc = None
        self.recording = None
        self._started = False

    def start(self):
        self._started = True

    def wait(self, timeout=None):
        pass

    def isRunning(self):
        return False

    def set_paused(self, p):
        self.paused = p

    def set_brightness(self, l):
        self.brightness = l
        return l


def setup_function(fn):
    """Re-establish the `driver` point when a test in another file (test_ext.py's `ext._reset()`) cleared the
    global point registry, so the Main-window tests do not depend on test ordering. Re-importing scandalous.interfaces.driver would
    not re-run its module-level `ext.declare` (the module is already cached), so the point is declared again here."""
    from scandalous import ext
    if "driver" not in ext._POINTS:
        from scandalous.interfaces.driver import ScannerDriver
        ext.declare("driver", ScannerDriver, "fake")


@pytest.fixture(scope="session")
def _win_mod(hxmod):
    """The hxmod with Source swapped out for the fake; restored on teardown."""
    import app.window.scanning as scanning                # where the window looks Source up
    original_source = scanning.Source
    scanning.Source = _FakeSourceForPick
    yield hxmod
    scanning.Source = original_source


@pytest.fixture()
def win(_win_mod, qapp, monkeypatch):
    from scandalous_plugins.drivers.einscan_hx import HxDriver
    monkeypatch.setattr("scandalous.interfaces.driver.get_driver", lambda settings=None: HxDriver())
    w = _win_mod.Main()
    yield w
    w.close()


def test_pick_btn_disabled_with_fewer_than_two_scans(win):
    win.series = []
    win.update_series()
    assert not win.series_pick_btn.isEnabled()

    win.series = [_fake_scan()]
    win.update_series()
    assert not win.series_pick_btn.isEnabled()


def test_pick_btn_enabled_with_two_scans(win):
    win.series = [_fake_scan(), _fake_scan(seed=1)]
    win.update_series()
    assert win.series_pick_btn.isEnabled()


def test_pick_btn_disabled_while_busy(win):
    win.series = [_fake_scan(), _fake_scan(seed=1)]

    class _FakeWorker:
        def isRunning(self):
            return True

    win.series_worker = _FakeWorker()
    win.update_series()
    assert not win.series_pick_btn.isEnabled()
    win.series_worker = None


def test_open_pick_dialog_stores_pair_spec(win, _win_mod):
    win.series = [_fake_scan(), _fake_scan(seed=1)]
    win._series_pair_spec = None
    n = 4
    fake_spec = {
        "fixed": np.zeros((n, 3)),
        "moving": np.zeros((n, 3)),
    }
    with mock.patch.object(_win_mod.PointPickDialog, "exec", return_value=QtWidgets.QDialog.Accepted), \
         mock.patch.object(_win_mod.PointPickDialog, "pair_spec", return_value=fake_spec):
        win.open_pick_dialog()
    assert win._series_pair_spec is fake_spec


def test_open_pick_dialog_cancel_leaves_pair_spec_none(win, _win_mod):
    win.series = [_fake_scan(), _fake_scan(seed=1)]
    win._series_pair_spec = None
    with mock.patch.object(_win_mod.PointPickDialog, "exec", return_value=QtWidgets.QDialog.Rejected):
        win.open_pick_dialog()
    assert win._series_pair_spec is None


def test_clear_series_resets_pair_spec(win):
    win.series = [_fake_scan(), _fake_scan(seed=1)]
    win._series_pair_spec = {"fixed": np.zeros((3, 3)), "moving": np.zeros((3, 3))}
    win.clear_series()
    assert win._series_pair_spec is None


def test_on_fixed_pick_shows_error_when_gl_unavailable(dlg, hxmod):
    """_on_fixed_pick must set a visible error message when _gl_mvp_inv returns None."""
    with mock.patch("app.view_helpers._gl_mvp_inv", return_value=None):
        dlg._on_fixed_pick(50, 50)
    assert "Pick failed" in dlg._status_lbl.text()


def test_on_moving_pick_shows_error_when_gl_unavailable(dlg, hxmod):
    """_on_moving_pick must set a visible error message when _gl_mvp_inv returns None."""
    with mock.patch("app.view_helpers._gl_mvp_inv", return_value=None):
        dlg._on_moving_pick(50, 50)
    assert "Pick failed" in dlg._status_lbl.text()


def test_pair_spec_always_stored_in_last_pairs_slot(win, _win_mod):
    """run_merge must put _series_pair_spec into pairs[-1] regardless of series length."""
    scans = [_fake_scan(seed=i) for i in range(4)]   # 4 scans → 3 extra slots
    win.series = scans
    spec = {"fixed": np.zeros((3, 3)), "moving": np.zeros((3, 3))}
    win._series_pair_spec = spec

    captured = {}

    def fake_worker(series, path, res, picks, cache, pairs=None, sessions=()):
        captured["pairs"] = pairs
        w = mock.MagicMock()
        w.isRunning.return_value = False
        return w

    with mock.patch("app.window.series.SeriesMergeWorker", side_effect=fake_worker):
        win.run_merge()

    pairs = captured.get("pairs")
    assert pairs is not None
    assert len(pairs) == 3           # one slot per extra scan
    assert pairs[-1] is spec         # the picked spec ends up in the last slot
    assert pairs[0] is None          # earlier slots left for rotation search
    assert pairs[1] is None


def test_series_merge_worker_passes_pairs_to_merge_scans(win, _win_mod, tmp_path):
    """SeriesMergeWorker must forward the pairs argument to merge_scans."""
    pairs = [{"fixed": np.zeros((3, 3)), "moving": np.zeros((3, 3))}]
    worker = _win_mod.SeriesMergeWorker(
        [_fake_scan(), _fake_scan(seed=1)],
        str(tmp_path / "out.stl"),
        (0.5, 2.0),
        [],
        {},
        pairs=pairs,
    )
    called_with = {}

    def fake_merge(scans, picks, cache, pairs, log):
        called_with["pairs"] = pairs
        # Return a minimal result so the worker doesn't crash
        import numpy as _np
        scan = {"points": _np.zeros((10, 3), _np.float32),
                "origins": _np.zeros((10, 3), _np.float32),
                "frames": _np.zeros(10, _np.int32),
                "board": _np.zeros(0), "level": _np.zeros(0)}
        return {"scan": scan, "fits": [], "picks": []}

    with mock.patch("scandalous.geometry.merge.merge_scans", side_effect=fake_merge):
        worker.run()

    assert called_with.get("pairs") == pairs


# ---- ray_mesh / project: pinning a note on the shown mesh

def test_ray_mesh_hits_the_nearer_of_two_triangles_and_says_where():
    from scandalous.geometry.pick import ray_mesh
    V = np.array([[0, 0, 5.0], [4, 0, 5], [0, 4, 5], [0, 0, 2.0], [4, 0, 2], [0, 4, 2]])
    F = np.array([[0, 1, 2], [3, 4, 5]])
    i, u, v = ray_mesh([1.0, 1.0, 0.0], [0, 0, 1.0], V, F)
    assert i == 1                                                              # z = 2 is met first
    a, b, c = V[F[i]]
    assert np.allclose(a * (1 - u - v) + b * u + c * v, [1, 1, 2])


def test_ray_mesh_misses_beside_and_behind():
    from scandalous.geometry.pick import ray_mesh
    V, F = np.array([[0, 0, 5.0], [4, 0, 5], [0, 4, 5]]), np.array([[0, 1, 2]])
    assert ray_mesh([9.0, 9.0, 0.0], [0, 0, 1.0], V, F) is None
    assert ray_mesh([1.0, 1.0, 0.0], [0, 0, -1.0], V, F) is None
    assert ray_mesh([1.0, 1.0, 0.0], [0, 0, 1.0], V, np.zeros((0, 3), int)) is None


def test_project_is_the_inverse_of_unproject_ray():
    from scandalous.geometry.pick import project, unproject_ray
    f, n = 100.0, 1.0                                                          # a plain perspective looking down -z
    M = np.array([[1.5, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]])
    xy, front = project([[0.3, -0.2, -10.0], [0.0, 0.0, 5.0]], M, 800, 600)
    assert front.tolist() == [True, False]
    o, d = unproject_ray(xy[0, 0], xy[0, 1], 800, 600, np.linalg.inv(M))
    t = (-10.0 - o[2]) / d[2]
    assert np.allclose(o + t * d, [0.3, -0.2, -10.0], atol=1e-6)


# ---- Surface / refine: the pointer and the brush on a large mesh

def bumpy(n=60):
    """A wavy sheet of 2 n^2 small triangles with one far larger triangle beside it."""
    x, y = np.meshgrid(np.linspace(0, 30, n + 1), np.linspace(0, 30, n + 1), indexing="ij")
    V = np.c_[x.ravel(), y.ravel(), 2 * np.sin(x.ravel() / 3) * np.cos(y.ravel() / 4)]
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]).ravel()
    F = np.vstack([np.c_[i, i + n + 1, i + 1], np.c_[i + 1, i + n + 1, i + n + 2]])
    V = np.vstack([V, [[40, 0, 0.0], [70, 0, 0], [40, 30, 0]]])
    return V, np.vstack([F, [[len(V) - 3, len(V) - 2, len(V) - 1]]])


def test_a_surface_gives_the_same_hits_as_a_search_of_every_triangle():
    from scandalous.geometry.pick import Surface, ray_mesh
    V, F = bumpy()
    S = Surface(V, F)
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(200):
        o = np.array([15, 15, 0.0]) + rng.normal(size=3) * 80
        d = rng.uniform([-5, -5, -3], [75, 35, 3]) - o
        a, b = ray_mesh(o, d / np.linalg.norm(d), V, F), S.hit(o, d)
        assert (a is None) == (b is None)
        if a is not None:
            hits += 1
            assert a[0] == b[0] and np.allclose(a[1:], b[1:])
    assert hits > 50
    assert S.hit([55.0, 5.0, 50.0], [0, 0, -1.0])[0] == len(F) - 1              # the large triangle is found too
    near = S.near(np.array([[15.0, 15.0, V[:, 2].mean()]]), 3.0)
    assert len(near) and np.linalg.norm(V[near] - [15.0, 15.0, V[:, 2].mean()], axis=1).max() <= 3.0


def test_refine_splits_long_triangles_and_keeps_the_surface():
    from scandalous.geometry.pick import refine
    V = np.array([[0, 0, 0.0], [10, 0, 0], [10, 10, 0], [0, 10, 0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    W, G = refine(V, F, 1.0)
    T = W[G]
    assert np.linalg.norm(T - T[:, [1, 2, 0]], axis=2).max() <= 1.0 + 1e-9
    assert np.isclose(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum(), 100.0)
    assert np.allclose(W[:4], V) and np.all(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2] > 0)   # same winding
    assert len(np.unique(np.round(W, 9), axis=0)) == len(W)                    # the diagonal's midpoints are shared
