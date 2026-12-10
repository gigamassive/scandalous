# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for scandalous.ai.cleanup — AI-guided scan cleanup.

All tests use a fake Anthropic client (no network, no API key required).
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import scandalous.ai.cleanup as ai_mod


# ---------------------------------------------------------------------------
# Minimal synthetic scan (box on a plane, like in test_agent.py)
# ---------------------------------------------------------------------------

def _rng(seed=0):
    return np.random.default_rng(seed)


def _plane_pts(n, z=0.0, size=100.0, rng=None):
    rng = rng or _rng()
    xy = rng.uniform(-size / 2, size / 2, (n, 2))
    return np.c_[xy, np.full(n, z)].astype(np.float32)


def _box_pts(n, lo=(-15.0, -15.0, 5.0), hi=(15.0, 15.0, 45.0), rng=None):
    rng = rng or _rng()
    pts = []
    lo_a, hi_a = np.array(lo), np.array(hi)
    for axis in range(3):
        for val in (lo_a[axis], hi_a[axis]):
            others = [a for a in range(3) if a != axis]
            u = rng.uniform(lo_a[others[0]], hi_a[others[0]], n // 6)
            v = rng.uniform(lo_a[others[1]], hi_a[others[1]], n // 6)
            p = np.empty((n // 6, 3))
            p[:, axis] = val
            p[:, others[0]] = u
            p[:, others[1]] = v
            pts.append(p)
    return np.vstack(pts).astype(np.float32)


def _make_scan(rng=None):
    rng = rng or _rng(42)
    P = np.vstack([_plane_pts(5000, rng=rng), _box_pts(3000, rng=rng)])
    N = len(P)
    return {
        "points": P,
        "origins": (P + np.array([0, 0, 300])).astype(np.float32),
        "frames": np.arange(N, dtype=np.int32) // 100,
        "board": np.zeros(0),
    }


def _segment(scan):
    from scandalous.geometry.segment import segment
    return segment(scan)


# ---------------------------------------------------------------------------
# Fake Anthropic client helpers
# ---------------------------------------------------------------------------

class _FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _FakeUsage:
    def __init__(self):
        self.input_tokens = 1500
        self.output_tokens = 300


class _FakeMsg:
    """Simulates an Anthropic beta.messages.create response."""
    def __init__(self, plan_dict=None, stop_reason="end_turn", stop_details=None,
                 raw_text=None):
        self.stop_reason = stop_reason
        self.stop_details = stop_details
        if raw_text is not None:
            self.content = [_FakeTextBlock(raw_text)]
        elif plan_dict is not None:
            self.content = [_FakeTextBlock(json.dumps(plan_dict))]
        else:
            self.content = []
        self._request_id = "fake-req-abc123"
        self.usage = _FakeUsage()


class _FakeBetaMessages:
    def __init__(self, fn):
        self._fn = fn

    def create(self, **kwargs):
        return self._fn(**kwargs)


class _FakeBeta:
    def __init__(self, fn):
        self.messages = _FakeBetaMessages(fn)


class _FakeClient:
    def __init__(self, fn):
        self.beta = _FakeBeta(fn)


def _client_ok(plan_dict):
    """Fake client that always returns a valid plan."""
    msg = _FakeMsg(plan_dict)
    return _FakeClient(lambda **kw: msg)


def _client_refusal(explanation="I cannot help with that"):
    """Fake client that returns a refusal stop_reason."""
    details = SimpleNamespace(explanation=explanation)
    msg = _FakeMsg(stop_reason="refusal", stop_details=details)
    return _FakeClient(lambda **kw: msg)


def _client_max_tokens():
    """Fake client that returns max_tokens stop_reason."""
    msg = _FakeMsg(stop_reason="max_tokens")
    return _FakeClient(lambda **kw: msg)


def _client_raises(exc_instance):
    """Fake client that raises the given exception."""
    def _raise(**kw):
        raise exc_instance
    return _FakeClient(_raise)


# ---------------------------------------------------------------------------
# cleanup_plan tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def seg_data():
    """Shared segmentation of the synthetic scan (expensive but fast enough for tests)."""
    scan = _make_scan()
    labels, regions = _segment(scan)
    return scan, labels, regions


def _valid_plan(regions):
    """A valid plan dict that keeps the largest region and removes the rest."""
    all_lbl = [r["label"] for r in regions]
    return {
        "keep": all_lbl[:1],
        "remove": all_lbl[1:],
        "clip": None,
        "explanation": "Keep region 1, remove the rest.",
    }


def test_cleanup_plan_valid(seg_data):
    scan, labels, regions = seg_data
    plan_dict = _valid_plan(regions)
    client = _client_ok(plan_dict)
    result = ai_mod.cleanup_plan(scan, labels, regions, "keep the main object", client=client)
    assert result["keep"] == plan_dict["keep"]
    assert result["remove"] == plan_dict["remove"]
    assert result["clip"] is None
    assert isinstance(result["explanation"], str) and result["explanation"]
    assert result["_request_id"] == "fake-req-abc123"
    assert result["_usage"]["input_tokens"] == 1500


def test_cleanup_plan_refusal_raises(seg_data):
    scan, labels, regions = seg_data
    client = _client_refusal("I cannot help with that request.")
    with pytest.raises(RuntimeError, match="refused"):
        ai_mod.cleanup_plan(scan, labels, regions, "do something bad", client=client)


def test_cleanup_plan_max_tokens_raises(seg_data):
    scan, labels, regions = seg_data
    client = _client_max_tokens()
    with pytest.raises(RuntimeError, match="max_tokens"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_unknown_label_raises(seg_data):
    scan, labels, regions = seg_data
    bad_plan = {
        "keep": [9999],     # label 9999 does not exist
        "remove": [],
        "clip": None,
        "explanation": "Keep the impossible region",
    }
    client = _client_ok(bad_plan)
    with pytest.raises(RuntimeError, match="unknown region label"):
        ai_mod.cleanup_plan(scan, labels, regions, "keep region 9999", client=client)


def test_cleanup_plan_unknown_clip_label_raises(seg_data):
    scan, labels, regions = seg_data
    bad_plan = {
        "keep": [],
        "remove": [],
        "clip": {"from_region": 9999, "keep": "above"},
        "explanation": "Clip at a nonexistent region",
    }
    client = _client_ok(bad_plan)
    with pytest.raises(RuntimeError, match="unknown clip region label"):
        ai_mod.cleanup_plan(scan, labels, regions, "clip", client=client)


def test_cleanup_plan_auth_error_raises(seg_data):
    import anthropic
    scan, labels, regions = seg_data
    client = _client_raises(anthropic.AuthenticationError.__new__(anthropic.AuthenticationError))
    with pytest.raises(RuntimeError, match="authentication"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_rate_limit_raises(seg_data):
    import anthropic
    scan, labels, regions = seg_data
    client = _client_raises(anthropic.RateLimitError.__new__(anthropic.RateLimitError))
    with pytest.raises(RuntimeError, match="rate limit"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_connection_error_raises(seg_data):
    import anthropic
    scan, labels, regions = seg_data
    client = _client_raises(anthropic.APIConnectionError.__new__(anthropic.APIConnectionError))
    with pytest.raises(RuntimeError, match="[Cc]onnect|reach"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_bad_json_raises(seg_data):
    scan, labels, regions = seg_data
    msg = _FakeMsg(raw_text="not valid json {{{{")
    client = _FakeClient(lambda **kw: msg)
    with pytest.raises(RuntimeError, match="[Jj][Ss][Oo][Nn]|parse"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_no_text_block_raises(seg_data):
    scan, labels, regions = seg_data
    msg = _FakeMsg(stop_reason="end_turn")
    msg.content = []   # no text block
    client = _FakeClient(lambda **kw: msg)
    with pytest.raises(RuntimeError, match="[Nn]o text block"):
        ai_mod.cleanup_plan(scan, labels, regions, "clean", client=client)


def test_cleanup_plan_sends_no_pii(seg_data):
    """The request content must not include file paths, hostnames or emails."""
    scan, labels, regions = seg_data
    captured = {}

    def _capture(**kw):
        captured["messages"] = kw.get("messages", [])
        return _FakeMsg(_valid_plan(regions))

    client = _FakeClient(_capture)
    ai_mod.cleanup_plan(scan, labels, regions, "keep region 1", client=client)

    # Only renders, region summaries and instruction should appear in content
    assert captured["messages"]
    for block in captured["messages"][0]["content"]:
        if block.get("type") == "text":
            text = block["text"]
            # No file paths (absolute or relative with /)
            assert "/home" not in text and "/root" not in text
            # No hostnames or emails (simple check)
            assert "@" not in text


# ---------------------------------------------------------------------------
# apply_plan tests
# ---------------------------------------------------------------------------

def test_apply_plan_remove(seg_data):
    scan, labels, regions = seg_data
    all_lbl = [r["label"] for r in regions]
    plan = {"keep": all_lbl[:1], "remove": all_lbl[1:], "clip": None, "explanation": ""}
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    # Points belonging to removed regions should be gone
    assert len(new_scan["points"]) < len(scan["points"])
    # All per-point arrays must be aligned
    n = len(new_scan["points"])
    assert len(new_scan["origins"]) == n
    assert len(new_scan["frames"]) == n


def test_apply_plan_clip_by_points(seg_data):
    scan, labels, regions = seg_data
    # Clip at z=25 (above the ground plane, through the box)
    plan = {
        "keep": [],
        "remove": [],
        "clip": {"points": [[0, 0, 25], [10, 0, 25], [0, 10, 25]], "keep": "above"},
        "explanation": "Keep above z=25",
    }
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    pts = np.asarray(new_scan["points"])
    assert float(pts[:, 2].min()) >= 24.9
    assert len(new_scan["origins"]) == len(pts)


def test_apply_plan_clip_by_region(seg_data):
    scan, labels, regions = seg_data
    plane_regions = [r for r in regions if r["kind"] == "plane"]
    if not plane_regions:
        pytest.skip("no plane region in test scan")
    pr = plane_regions[0]
    # The ground plane sits at z≈0 with normal pointing up (+z).
    # "keep below" (dist ≤ 0) retains only the ground-level points and removes
    # the box (z=5..45), so the filtered scan must be strictly smaller.
    plan = {
        "keep": [],
        "remove": [],
        "clip": {"from_region": pr["label"], "keep": "below"},
        "explanation": "Keep only the ground plane, remove the box above it",
    }
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    # Box points (z=5..45) must have been removed
    assert len(new_scan["points"]) < len(scan["points"])
    assert len(new_scan["origins"]) == len(new_scan["points"])


def test_apply_plan_no_op(seg_data):
    scan, labels, regions = seg_data
    plan = {"keep": [], "remove": [], "clip": None, "explanation": "Nothing"}
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    assert len(new_scan["points"]) == len(scan["points"])


def test_apply_plan_preserves_board_key(seg_data):
    scan, labels, regions = seg_data
    all_lbl = [r["label"] for r in regions]
    plan = {"keep": all_lbl[:1], "remove": all_lbl[1:], "clip": None, "explanation": ""}
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    # 'board' is not a per-point array and must be preserved as-is
    assert "board" in new_scan
    np.testing.assert_array_equal(new_scan["board"], scan["board"])


# ---------------------------------------------------------------------------
# App-level tests (require Qt; use offscreen platform set by the Makefile)
# ---------------------------------------------------------------------------

import importlib.util

_APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app", "scandalous.py")


@pytest.fixture(scope="module")
def hxmod():
    spec = importlib.util.spec_from_file_location("hxscan_app", os.path.abspath(_APP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qapp():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture()
def win(hxmod, qapp, tmp_path):
    """Main window with a unique bridge socket so tests don't conflict."""
    w = hxmod.Main(bridge_path=str(tmp_path / "bridge.sock"))
    yield w
    w.close()
    w._bridge.wait(1000)


def test_app_has_claude_button(win):
    """Main window must have a 'claude_btn' and 'undo_ai_btn' attribute."""
    assert hasattr(win, "claude_btn"), "Main is missing claude_btn"
    assert hasattr(win, "undo_ai_btn"), "Main is missing undo_ai_btn"


def test_claude_button_disabled_without_key(hxmod, qapp, tmp_path, monkeypatch):
    """claude_btn is disabled when ANTHROPIC_API_KEY is not set."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    w = hxmod.Main(bridge_path=str(tmp_path / "bridge2.sock"))
    try:
        assert not w.claude_btn.isEnabled(), "claude_btn should be disabled without an API key"
        assert w.claude_btn.toolTip(), "claude_btn should have a tooltip explaining why"
    finally:
        w.close()
        w._bridge.wait(1000)


def test_cleanup_with_claude_no_scan(win):
    """cleanup_with_claude shows a status message when _last_scan is None."""
    win._last_scan = None
    win.cleanup_with_claude()          # must not raise


def test_app_apply_plan_updates_last_scan(win, seg_data):
    """_on_ai_apply replaces _last_scan and enables undo."""
    scan, labels, regions = seg_data
    win._last_scan = dict(scan)

    all_lbl = [r["label"] for r in regions]
    plan = {"keep": all_lbl[:1], "remove": all_lbl[1:], "clip": None, "explanation": "Remove extras"}
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)

    win._on_ai_apply(new_scan, "AI cleanup applied: test")

    assert len(win._last_scan["points"]) == len(new_scan["points"])
    assert win.undo_ai_btn.isEnabled()


def test_app_undo_ai_cleanup_restores(win, seg_data):
    """undo_ai_cleanup restores the previous _last_scan."""
    scan, labels, regions = seg_data
    orig_n = len(scan["points"])
    win._last_scan = dict(scan)

    all_lbl = [r["label"] for r in regions]
    plan = {"keep": all_lbl[:1], "remove": all_lbl[1:], "clip": None, "explanation": ""}
    new_scan = ai_mod.apply_plan(scan, labels, regions, plan)
    win._on_ai_apply(new_scan, "Applied")
    assert len(win._last_scan["points"]) < orig_n

    win.undo_ai_cleanup()
    assert len(win._last_scan["points"]) == orig_n
    assert not win.undo_ai_btn.isEnabled()


def test_app_cancel_clears_preview(win):
    """_on_ai_dialog_closed removes any preview scatter item."""
    import pyqtgraph.opengl as gl
    pts = np.zeros((10, 3), np.float32)
    win._ai_preview_item = gl.GLScatterPlotItem(pos=pts, size=2.0, color=(1, 0, 0, 1))
    win.view3d.addItem(win._ai_preview_item)

    win._on_ai_dialog_closed()
    assert win._ai_preview_item is None


def test_output_schema_uses_only_what_the_api_accepts():
    # the first live call (2026-11-23) was refused: "Schema type 'oneOf' is not supported"
    text = json.dumps(ai_mod.OUTPUT_SCHEMA)
    for word in ("oneOf", "minItems", "maxItems"):
        assert word not in text


def test_what_the_app_shows_names_no_one_vendor_for_the_ai_model(win):
    """The AI model is a plugin: the cleanup button, its dialog and the status lines say AI, and only the provider's
    own name says whose model it is."""
    import re
    assert win.claude_btn.text() == "Clean up with AI…"
    root = os.path.join(os.path.dirname(__file__), "..")
    shown = []
    for folder in ("app", os.path.join("scandalous", "geometry")):
        for d, _, names in os.walk(os.path.join(root, folder)):
            for n in (n for n in names if n.endswith(".py")):
                src = open(os.path.join(d, n)).read()
                src = re.sub(r'"""[\s\S]*?"""', "", src)
                shown += [(n, s) for s in re.findall(r'"[^"\n]*Claude[^"\n]*"', src)]
    assert shown == []
    from scandalous.keys import load_api_key
    assert "Claude" not in load_api_key("/nonexistent/key", {})
