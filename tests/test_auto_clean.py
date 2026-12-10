# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""scandalous.geometry.auto_clean: geometry settles the clear groups, a (fake) model the ambiguous ones. No network."""
import json
import re
from types import SimpleNamespace

import numpy as np

from scandalous.geometry.auto_clean import auto_clean, classify, groups


def _box(r, n, lo, hi):
    return r.uniform(lo, hi, (n, 3))


def _scan(seed=0, stand=True):
    """A 40 mm block on a board, a few specks seen once, and a stand 30 mm away seen in a fifth of the frames."""
    r = np.random.default_rng(seed)
    parts = [(np.c_[r.uniform(-80, 80, (4000, 2)), r.normal(0, 0.1, 4000)], np.arange(4000) % 100),      # board
             (_box(r, 20000, (-20, -20, 2), (20, 20, 40)), np.arange(20000) % 100),                       # object
             (_box(r, 30, (60, 60, 50), (62, 62, 52)), np.full(30, 7)),                                   # speck
             (_box(r, 80, (-70, 10, 30), (-67, 13, 33)), np.full(80, 9))]                               # reflection
    if stand:
        parts.append((_box(r, 3000, (50, -10, 2), (60, 10, 60)), np.arange(3000) % 20))
    P = np.vstack([p for p, _ in parts]).astype(np.float32)
    FR = np.concatenate([f for _, f in parts]).astype(np.int32)
    return {"points": P, "origins": P + np.float32([0, 0, 400]), "frames": FR,
            "board": np.array([0, 0, 0, 0, 0, 1.0]), "markers": np.zeros((5, 3), np.float32)}


class _Client:
    """Stands in for anthropic.Anthropic: answers with a fixed plan and records what it was sent."""
    def __init__(self, remove):
        self.remove, self.calls = remove, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        text = kw["messages"][0]["content"][-1]["text"]
        labels = [int(k) for k in re.findall(r'"label": (\d+)', text)]
        plan = {"keep": [k for k in labels if k not in self.remove], "remove": [k for k in labels if k in self.remove],
                "clip": None, "explanation": "A block; the post beside it is a stand."}
        return SimpleNamespace(stop_reason="end_turn", usage=None, content=[SimpleNamespace(type="text", text=json.dumps(plan))])


def test_geometry_finds_the_object_the_specks_and_the_unclear_stand():
    scan = _scan()
    labels, X, regions = groups(scan)
    main, verdict = classify(labels, X, regions)
    assert main == 1 and regions[0]["point_count"] == 20000
    assert (labels[:4000] == 0).all()                                   # the board is nobody's group
    assert sorted(verdict.values()) == ["object", "stray", "stray", "unsure"]
    stand = next(r for r in regions if verdict[r["label"]] == "unsure")
    assert stand["point_count"] == 3000 and 25 < stand["gap"] < 35 and abs(stand["frames"] - 0.2) < 0.01


def test_the_model_decides_the_unclear_group_and_only_sees_what_it_must():
    scan = _scan()
    client = _Client(remove={2})
    out, report = auto_clean(scan, client=client, log=lambda m: None)
    assert report["asked_model"] and report["decided_by"][2] == "model" and report["removed"] == [2, 3, 4]
    assert len(out["points"]) == 24000 and len(out["frames"]) == 24000 and len(out["markers"]) == 5
    assert report["removed_points"] == 3110 and "stand" in report["summary"]
    sent = client.calls[0]["messages"][0]["content"]
    assert sum(c["type"] == "image" for c in sent) == 4
    assert "region 3" not in sent[-1]["text"]                           # clear strays are not shown or mentioned
    keep_it, report = auto_clean(scan, client=_Client(remove=set()), log=lambda m: None)
    assert report["kept"] == [1, 2] and len(keep_it["points"]) == 27000


def test_the_model_cannot_remove_the_main_object():
    out, report = auto_clean(_scan(), client=_Client(remove={1, 2}), log=lambda m: None)
    assert 1 in report["kept"] and report["removed"] == [2, 3, 4]


def test_no_key_or_a_failed_call_falls_back_to_the_size_rule_and_says_so(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    scan = _scan()
    out, report = auto_clean(scan, log=lambda m: None)
    assert not report["asked_model"] and report["decided_by"][2] == "size rule" and "no API key" in report["summary"]
    assert 2 in report["kept"]                                          # 3000 of 20000 points is over the 2% rule

    class Broken(_Client):
        def _create(self, **kw):
            raise ConnectionError("offline")
    out, report = auto_clean(scan, client=Broken(set()), log=lambda m: None)
    assert "offline" in report["model_error"] and "AI model unavailable" in report["summary"] and len(out["points"]) == 27000


def test_a_clean_scan_costs_no_call_and_is_returned_as_it_is():
    scan = _scan(stand=False)
    scan["points"], scan["origins"], scan["frames"] = scan["points"][:24000], scan["origins"][:24000], scan["frames"][:24000]
    client = _Client(set())
    out, report = auto_clean(scan, client=client, log=lambda m: None)
    assert out is scan and client.calls == [] and report["summary"] == "Cleanup: no stray groups"
