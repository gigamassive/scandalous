# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Starting a marker map, and the laser switching that goes with pausing a scan."""
import numpy as np
import pytest

from scandalous.geometry.mesh import estimate_normals, mesh_points
from scandalous.geometry.merge import main_clusters
from scandalous.geometry.mesh import safe_voxel
from scandalous_plugins.drivers.einscan_hx.modes import PRESETS, set_laser, set_projector
from scandalous.scanning.recon import bad_pose_frames, refine_frames, surface_consensus
from scandalous.scanning.scan import RESOLUTIONS, HandheldSession, RangeGate, level_on_board, mesh_scan
from scandalous.scanning.tracking import MarkerMap, board_axes, view_angles


class FakeControl:
    def __init__(self):
        self.modes = []
        self.projector = []

    def laser_work_mode(self, v):
        self.modes.append(v)

    def projector_control(self, v):
        self.projector.append(v)


def markers(n):
    """n markers with distinct spacing, on a plane 400 mm from the camera."""
    a = np.arange(n, dtype=float)
    return np.c_[17.0 * a, 11.0 * a ** 1.5, 400.0 + 0.0 * a]


def test_map_is_not_started_from_too_few_markers():
    m = MarkerMap()
    ok, *_ = m.update(markers(MarkerMap.MIN_SEED - 1))
    assert not ok and len(m.pts) == 0


def test_map_starts_at_the_first_frame_with_enough_markers():
    m = MarkerMap()
    m.update(markers(3))
    ok, *_ = m.update(markers(MarkerMap.MIN_SEED))
    assert ok and len(m.pts) == MarkerMap.MIN_SEED
    assert m.update(markers(MarkerMap.MIN_SEED))[0]


def test_pausing_turns_only_the_laser_off_and_resuming_restores_the_preset_mode():
    ctl = FakeControl()
    set_laser(ctl, PRESETS["handheld"], False)
    set_laser(ctl, PRESETS["handheld"], True)
    assert ctl.modes == [1, 4]


def test_presets_without_a_laser_never_touch_it():
    ctl = FakeControl()
    set_laser(ctl, PRESETS["preview"], True)
    set_laser(ctl, PRESETS["preview_led"], False)
    assert ctl.modes == []


def test_pausing_turns_only_the_projector_off_and_resuming_restores_the_preset_mode():
    ctl = FakeControl()
    set_projector(ctl, PRESETS["led_scan"], False)
    set_projector(ctl, PRESETS["led_scan"], True)
    assert ctl.projector == [1, 3]


def test_presets_without_a_projector_never_touch_it():
    ctl = FakeControl()
    set_projector(ctl, PRESETS["preview"], True)
    set_projector(ctl, PRESETS["handheld"], False)
    assert ctl.projector == []


def test_view_angles_look_from_the_scanner_position():
    assert view_angles((0, 0, 10), (0, 0, 0))[0] == 90
    assert view_angles((10, 0, 0), (0, 0, 0)) == (0, 0)
    assert view_angles((0, 10, 0), (0, 0, 0)) == (0, 90)


def test_board_up_is_the_scanner_side_before_any_laser_points():
    grid = np.array([[x * 40.0, y * 40.0, 500.0] for x in range(5) for y in range(5)])
    for side in (-1, 1):
        session = HandheldSession(recon=object())
        session.map.pts = grid
        session.scanner_path = [np.array([80.0, 80.0, 500.0 + side * 300.0])]
        assert session.board()[1][2] * side > 0.99


def test_board_up_ignores_one_bad_scanner_pose():
    grid = np.array([[x * 40.0, y * 40.0, 0.0] for x in range(5) for y in range(5)])
    session = HandheldSession(recon=object())
    session.map.pts = grid
    session.scanner_path = [np.array([0.0, 0.0, 300.0])] * 5 + [np.array([0.0, 0.0, -900.0])]
    assert session.board()[1][2] > 0.99


def test_board_axes_stay_right_handed_and_do_not_spin_when_the_plane_is_refined():
    first = board_axes([0.0, 0.0, 1.0])
    again = board_axes([0.01, 0.0, 1.0], first[:, 0])
    assert np.isclose(np.linalg.det(again), 1.0)
    assert first[:, 0] @ again[:, 0] > 0.999


def test_mesh_grid_is_coarsened_to_fit_memory():
    P = np.array([[0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]])
    fitted = safe_voxel(P, 0.2, max_voxels=50_000_000)
    assert fitted > 0.2 and np.prod(np.ptp(P, axis=0) / fitted + 11) <= 50_000_000
    assert safe_voxel(P / 100, 0.2, max_voxels=50_000_000) == 0.2


def test_stray_points_far_from_the_object_are_dropped():
    rng = np.random.default_rng(0)
    obj = rng.uniform(0, 60, (5000, 3))
    stray = rng.uniform(0, 3, (20, 3)) + 400
    keep = main_clusters(np.vstack([obj, stray]))
    assert keep[:5000].all() and not keep[5000:].any()


def test_impossible_scanner_jump_is_found_and_a_pause_is_not():
    frames = np.arange(60)
    path = np.c_[frames * 2.0, np.zeros((60, 2))]
    path[30] += 80
    path[40:] += 300                                     # moved during a pause: frames 40+ are a separate run
    frames = np.r_[frames[:40], frames[40:] + 100]
    assert list(bad_pose_frames(path, frames)) == [30]


def test_surface_consensus_drops_a_line_off_the_surface_other_passes_agree_on():
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(0, 30, 6000), rng.uniform(0, 30, 6000), rng.normal(0, 0.05, 6000)]
    frames = rng.integers(0, 400, 6000)
    stray = np.c_[np.linspace(5, 25, 80), np.full(80, 15.0), np.full(80, 1.5)]
    keep = surface_consensus(np.vstack([plane, stray]), np.r_[frames, np.full(80, 500)])
    assert keep[:6000].mean() > 0.97 and not keep[6000:].any()


def test_normals_span_neighbouring_laser_lines():
    """Lines 1.5 mm apart on a flat plate: a patch of one line alone cannot tell which way the plate faces."""
    x, y = np.meshgrid(np.arange(0, 30, 1.5), np.arange(0, 30, 0.1))
    P = np.c_[x.ravel(), y.ravel(), np.random.default_rng(0).normal(0, 0.03, x.size)]
    n, _ = estimate_normals(P, P + [0, 0, 400.0])
    assert np.median(n[:, 2]) > 0.99


def box_mesh(size):
    V = np.array([[x, y, z] for x in (0, size[0]) for y in (0, size[1]) for z in (0, size[2])], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def signed_volume(V, F):
    return np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6


def test_saved_mesh_lies_flat_on_the_board_with_size_and_winding_unchanged():
    V, F = box_mesh((40.0, 115.0, 58.0))
    R = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    R = R if np.linalg.det(R) > 0 else -R
    tilted = (V + [5, -8, 1.5]) @ R.T + [30, -200, 410]
    board = np.r_[np.array([5.0, -8, 0]) @ R.T + [30, -200, 410], R[:, 2]]
    level = level_on_board(tilted, board)
    assert np.ptp(level, axis=0) == pytest.approx([115, 40, 58], abs=1e-6)
    assert level[:, 2].min() == pytest.approx(0) and level[:, :2].mean(0) == pytest.approx([0, 0], abs=1e-6)
    assert signed_volume(level, F) == pytest.approx(signed_volume(V, F))


def test_mesh_without_a_board_plane_is_left_alone():
    V, _ = box_mesh((1.0, 2.0, 3.0))
    assert np.array_equal(level_on_board(V, np.zeros(0)), V)


def test_refine_frames_removes_offsets_between_frames_and_keeps_the_surface_in_place():
    rng = np.random.default_rng(1)
    frames = np.repeat(np.arange(240), 250)
    P = np.c_[rng.uniform(0, 60, len(frames)), rng.uniform(0, 60, len(frames)), rng.normal(0, 0.02, len(frames))]
    offsets = rng.normal(0, 0.12, 240)                   # typical pose error; much larger patches are not treated as flat
    moved = P + np.c_[np.zeros((len(P), 2)), offsets[frames]]
    fixed, _ = refine_frames(moved, frames)
    spread = [fixed[frames == f, 2].mean() for f in range(240)]
    assert np.std(spread) < 0.3 * np.std(offsets)
    assert abs(fixed[:, 2].mean() - moved[:, 2].mean()) < 0.05


def test_refine_frames_drops_a_frame_too_far_off_to_be_pose_error():
    """A frame offset by more than max_mm is dropped entirely rather than left untouched."""
    rng = np.random.default_rng(2)
    frames = np.repeat(np.arange(120), 250)
    P = np.c_[rng.uniform(0, 40, len(frames)), rng.uniform(0, 40, len(frames)), rng.normal(0, 0.02, len(frames))]
    P[frames == 60, 2] += 2.0                            # 2 mm offset exceeds max_mm=1.5: frame is dropped
    result, fids = refine_frames(P, frames)
    assert 60 not in np.unique(fids)                     # bad frame removed from the cloud
    assert len(result) < len(P)
    assert result[:, 2].max() < 0.5                      # no stray points near z=2 remain


def test_refine_frames_explicit_radii_reduce_offsets():
    """The radii parameter is honoured: explicit radii list drives the joint passes and
    reduces inter-frame offsets just as the default schedule does."""
    rng = np.random.default_rng(10)
    frames = np.repeat(np.arange(120), 250)
    P = np.c_[rng.uniform(0, 60, len(frames)), rng.uniform(0, 60, len(frames)), rng.normal(0, 0.02, len(frames))]
    offsets = rng.normal(0, 0.12, 120)
    P[:, 2] += offsets[frames]
    fixed, _ = refine_frames(P, frames, radii=[2.5, 2.0, 1.5])   # three explicit passes
    per_frame_z = [fixed[frames == f, 2].mean() for f in range(120)]
    assert np.std(per_frame_z) < 0.3 * np.std(offsets)


def test_refine_frames_anchor_does_not_degrade_alignment():
    """Providing marker poses as anchors preserves inter-frame alignment quality."""
    rng = np.random.default_rng(1)
    n_frames = 60
    frames = np.repeat(np.arange(n_frames), 250)
    P = np.c_[rng.uniform(0, 40, len(frames)), rng.uniform(0, 40, len(frames)), rng.normal(0, 0.02, len(frames))]
    offsets = rng.normal(0, 0.12, n_frames)
    P[:, 2] += offsets[frames]
    # Fake poses: identity rotation, zero translation
    poses = {f: (np.eye(3), np.zeros(3)) for f in range(n_frames)}
    fixed, _ = refine_frames(P.copy(), frames, poses=poses)
    spread = np.std([fixed[frames == f, 2].mean() for f in range(n_frames)])
    assert spread < 0.3 * np.std(offsets)               # anchor does not prevent alignment


def feed(gate, values):
    return [gate.update(v) for v in values]


def test_range_gate_needs_several_frames_and_a_margin_to_come_back():
    g = RangeGate()
    assert feed(g, [350, 350]) == ["ok", "ok"] and g.update(350) == "too close"
    assert feed(g, [365, 365, 365])[-1] == "too close"               # inside the band, but not past the margin yet
    assert feed(g, [380, 380, 380])[-1] == "ok"
    assert feed(g, [600, 600, 600])[-1] == "too far"


def test_range_gate_ignores_a_single_bad_reading_and_unknown_distance():
    g = RangeGate()
    assert feed(g, [300, 450, 300, 450]) == ["ok"] * 4
    feed(g, [300, 300, 300])
    assert g.update(float("nan")) == "too close"


class FakeRecon:
    """Laser lines on a surface `height` mm above the markers, wherever the scanner is."""
    rig = None

    def __init__(self, height=0.0):
        self.height, self.calls, self.distance = height, 0, None

    def __call__(self, mono):
        self.calls += 1
        return np.c_[np.zeros((50, 2)), np.full(50, self.distance["z"] - self.height)], {}


def session_at(monkeypatch, recon):
    distance = {"z": 450.0}
    recon.distance = distance
    monkeypatch.setattr("scandalous.scanning.scan.stereo_left_right", lambda mono: (np.zeros((4, 4)), np.zeros((4, 4))))
    monkeypatch.setattr("scandalous.scanning.scan.triangulate", lambda rig, l, r: markers(8) + [0, 0, distance["z"] - 400])
    return HandheldSession(recon=recon), distance


def test_too_close_adds_no_points_and_scanning_resumes_in_range(monkeypatch):
    recon = FakeRecon()
    s, distance = session_at(monkeypatch, recon)
    assert len(s.process(None, 0)[0]) == 50
    distance["z"] = 320.0
    results = [s.process(None, i) for i in range(1, 5)]
    assert results[-1][1]["range"] == "too close" and len(results[-1][0]) == 0
    calls = recon.calls
    s.process(None, 5)
    assert recon.calls == calls                                      # the laser pipeline is not even run
    distance["z"] = 450.0
    results = [s.process(None, i) for i in range(6, 10)]
    assert results[-1][1]["range"] == "ok" and len(results[-1][0]) == 50


def test_distance_is_measured_to_the_object_not_the_board_under_it(monkeypatch):
    s, distance = session_at(monkeypatch, FakeRecon(height=60.0))
    distance["z"] = 460.0
    for i in range(40):
        s.process(None, i)
    distance["z"] = 415.0                                            # markers look fine; the surface is at 355 mm
    assert [s.process(None, 40 + i)[1]["range"] for i in range(4)][-1] == "too close"


def test_mesh_resolution_reaches_the_mesher(monkeypatch):
    seen = {}
    monkeypatch.setattr("scandalous.geometry.mesh.solid_mesh", lambda P, O, **kw: seen.update(kw) or (P, O))
    voxel, radius = RESOLUTIONS["High (0.2 mm)"]
    mesh_scan({"points": np.zeros((5, 3)), "origins": np.ones((5, 3)), "board": np.zeros(0)}, voxel=voxel, normal_radius=radius)
    assert seen == {"voxel": 0.2, "normal_radius": 1.0, "extra": None}


def test_finer_resolution_gives_a_finer_mesh():
    rng = np.random.default_rng(4)
    d = rng.normal(size=(60000, 3))
    P = 20 * d / np.linalg.norm(d, axis=1, keepdims=True)
    coarse = mesh_points(P, P * 20, voxel=0.8, normal_radius=2.0)[1]
    fine = mesh_points(P, P * 20, voxel=0.4, normal_radius=2.0)[1]
    assert len(fine) > 3 * len(coarse)


def test_the_led_scan_flashes_the_mono_led_ring_so_markers_are_tracked():
    """Projector only, the right camera finds 0-4 markers and nothing is tracked (measured 2026-11-23)."""
    steps = PRESETS["led_scan"].steps
    assert ("mono_strobe_mode", (2,)) in steps and ("led_strobe_light_time_us", (0, 1500)) in steps
    assert ("projector_control", (3,)) in steps
    assert not any(method == "laser_work_mode" for method, _ in steps)      # no laser in this mode
