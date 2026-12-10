# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The model provider as a plugin: the app talks to a Provider, not to a vendor SDK.

A fake provider (a plain scandalous.interfaces.provider.Provider) drives the recogniser end to end; a provider that lacks a
capability turns a feature off with a stated reason; and the model log names the provider and the model, with no key
in any logged file. No network, no key, no vendor SDK (the Anthropic provider is the only module that imports it, and
it is not imported here).
"""
import base64
import json

import pytest

from scandalous.cad import describe_ai as A
from scandalous.interfaces.provider import Answer, Provider, default_provider, feature_unavailable, image_block
from test_describe import cloud, slab
import cadquery as cq
from scandalous.cad import describe as D


# ---------------------------------------------------------------------------
# A fake provider: a plain Provider, the way a third party would write one
# ---------------------------------------------------------------------------

class FakeProvider(Provider):
    """Answers with the queued JSON in turn and keeps what it was sent. No vendor SDK in sight."""
    name = "fake"
    settings = {"key": "FAKE_API_KEY", "model": "fake-model-1", "base_url": "https://fake.example"}
    capabilities = {"pictures": True, "structured_output": True, "tools": True}

    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def answer(self, content, schema=None, system=None, **kwargs):
        self.sent.append({"content": content, "schema": schema, "system": system})
        a = self.answers.pop(0)
        if isinstance(a, Answer):
            return a
        return Answer(text=json.dumps(a), usage={"input_tokens": 1, "output_tokens": 1},
                      request_id="fake-req-1", stop_reason="end_turn", served_by="fake-model-1")


class TextOnlyProvider(Provider):
    """A provider that cannot take pictures or give structured output: the app must say so, not fail."""
    name = "text-only"
    settings = {"key": "TEXT_API_KEY", "model": "text-model", "base_url": "https://text.example"}
    capabilities = {"pictures": False, "structured_output": False, "tools": False}

    def answer(self, content, schema=None, system=None, **kwargs):
        raise NotImplementedError


@pytest.fixture(scope="module")
def part():
    solid = slab().union(cq.Workplane("XY").center(-9, 3).rect(10, 8).extrude(13.5).edges("|Z").fillet(2.0))
    P, _ = cloud(solid, turn=0.0, move=(0.0, 0.0))
    body = D.fit_body(P)
    return P, body, D.candidates(P, body)


def _answer():
    return {"seen": "a slab with a raised island", "object": "slab", "edges": "round", "edges_where": "top",
            "top": "flat", "features": [{"name": "island", "kind": "boss", "form": "prism",
                                         "outline": "rounded_rectangle", "profile": "cone", "curve": "auto",
                                         "top_edge": "measure", "all": False, "candidates": [1], "at": []}],
            "rules": [], "ignore": [], "questions": []}


# ---------------------------------------------------------------------------
# The extension point
# ---------------------------------------------------------------------------

def test_the_default_provider_is_anthropic_and_names_what_it_needs():
    p = default_provider()
    assert p.name == "anthropic"
    assert p.capabilities["pictures"] and p.capabilities["structured_output"]
    assert p.settings["key"] == "ANTHROPIC_API_KEY"
    assert p.settings["model"] == "claude-opus-5-5" and "base_url" in p.settings


def test_a_provider_names_what_it_supports_and_a_missing_capability_is_a_reason_not_an_error():
    reason = feature_unavailable(TextOnlyProvider(), "pictures", "the CAD model")
    assert "the CAD model" in reason and "text-only" in reason and "pictures" in reason


# ---------------------------------------------------------------------------
# A fake provider drives the recogniser end to end
# ---------------------------------------------------------------------------

def test_a_fake_provider_drives_model_scan_and_revise(part):
    P, body, cands = part
    p = FakeProvider(_answer(), _answer())
    r = A.model_scan(P, client=p, rounds=2)
    assert r["description"]["features"][0]["name"] == "island" and r["grade"]["within2"] > 0.97
    assert r["description"]["_provider"] == "fake" and r["description"]["_request_id"] == "fake-req-1"
    assert len(p.sent) >= 1
    # the provider was given our schema and guide, and the answer followed the schema
    assert p.sent[0]["schema"] is A.SCHEMA and p.sent[0]["system"] == A.GUIDE
    # the user's correction goes through the same provider
    r2 = A.revise(r, P, "the island is a button", client=p)
    assert r2["description"]["_provider"] == "fake" and r2["solid"].isValid()


def test_the_model_log_names_the_provider_and_the_model_and_no_key_is_logged(part):
    P, body, cands = part
    p = FakeProvider(_answer())
    record = []
    A.model_scan(P, client=p, rounds=1, record=record)
    files = A.log_files(record, {"scan": "hx_test"})
    session = json.loads(files["session.json"])
    call = session["calls"][0]
    assert call["provider"] == "fake" and call["model"] == "fake-model-1"
    # no key is ever logged: nothing in any logged file carries the key's name or a secret
    for name, data in files.items():
        text = data.decode("utf-8", "replace")
        assert "FAKE_API_KEY" not in text and "sk-ant" not in text
        assert "fake-model-1" not in text or name == "session.json"   # the model is the session's, not sent to the model


def test_a_provider_without_pictures_turns_the_feature_off_with_a_reason(part):
    P, body, cands = part
    with pytest.raises(RuntimeError, match="takes pictures"):
        A.write_description(body, cands, client=TextOnlyProvider())


def test_a_provider_without_structured_output_turns_the_feature_off_with_a_reason(part):
    P, body, cands = part

    class NoStructure(Provider):
        name = "no-structure"
        settings = {}
        capabilities = {"pictures": True, "structured_output": False, "tools": False}

        def answer(self, content, schema=None, system=None, **kwargs):
            raise NotImplementedError

    with pytest.raises(RuntimeError, match="structured output"):
        A.write_description(body, cands, client=NoStructure())


# ---------------------------------------------------------------------------
# image_block: the one home for the base64-PNG content block
# ---------------------------------------------------------------------------

def test_image_block_from_png_bytes_round_trips():
    png = b"\x89PNG\r\n\x1a\n" + b"fake-payload"
    b = image_block(png)
    assert b["type"] == "image"
    assert b["source"]["type"] == "base64" and b["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(b["source"]["data"]) == png


def test_image_block_from_an_image_encodes_a_png():
    import cv2
    import numpy as np
    img = (np.zeros((40, 30, 3), np.uint8))
    img[:, :, 2] = 255
    b = image_block(img)
    assert b["source"]["media_type"] == "image/png"
    raw = base64.standard_b64decode(b["source"]["data"])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert dec.shape == (40, 30, 3) and dec[0, 0, 2] == 255


def test_image_block_downscales_over_max_px():
    import cv2
    import numpy as np
    img = np.zeros((2000, 1000, 3), np.uint8)
    b = image_block(img, max_px=1500)
    dec = cv2.imdecode(np.frombuffer(base64.standard_b64decode(b["source"]["data"]), np.uint8), cv2.IMREAD_COLOR)
    assert max(dec.shape[:2]) == 1500


def test_the_provider_is_a_declared_point_and_anthropic_is_a_plugin_file():
    """`provider` is an extension point like the others: its interface is in scandalous/interfaces/, the Anthropic
    provider is a file in plugins/providers/, and a raw client is handed to the chosen provider's class."""
    import pathlib

    from scandalous import ext
    repo = pathlib.Path(__file__).resolve().parent.parent
    assert (repo / "plugins" / "providers" / "anthropic.py").is_file()
    assert not (repo / "scandalous" / "model_provider.py").exists() and not (repo / "scandalous" / "providers").exists()
    entries = {e["name"]: e for e in ext.list_implementations("provider", settings={})}
    assert list(entries) == ["anthropic"] and entries["anthropic"]["source"] == "folder" and entries["anthropic"]["chosen"]
    raw = object()
    p = default_provider(raw)
    assert type(p).__module__ == "scandalous_plugins.providers.anthropic" and p.client is raw and isinstance(p, Provider)

    class Other(Provider):
        name = "other"

        def __init__(self, client=None):
            self.client = client
    ext.register("provider", "other", "Other", "0.1", Other)
    assert type(default_provider(settings={"provider": "other"})) is Other
    assert default_provider(raw, settings={"provider": "other"}).client is raw
    assert type(default_provider(raw, settings={"provider": "nothing-by-that-name"})).__name__ == "AnthropicProvider"
