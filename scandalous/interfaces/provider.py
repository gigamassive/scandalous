# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The model provider: the extension point between the app and the LLM it talks to.

The core never sees a vendor SDK. It asks a provider for one thing: answer a request of text and pictures with JSON
that follows a given schema. Implementations are in plugins/providers/, one file each: subclass Provider, implement
`answer`, state the capabilities.

    provider = default_provider()            # the chosen one
    answer = provider.answer(content, schema=SCHEMA, system=GUIDE)      # an Answer

What a provider must do:
- Report the usage and a request id with every answer, and say what it supports (pictures, structured output,
  tools), so the app can turn a feature off with a reason instead of failing.
- Raise RuntimeError when the model could not be reached or it was refused (authentication, rate limit, an HTTP
  error, a connection error, or a stop reason that is not an answer: max_tokens, refusal, ...), and ValueError when
  it answered but the answer cannot be used (not JSON, ...). The app handles both.
- Leave the guide text, the schema and the checks on the answer to the core: the provider is told the schema and
  the system text, and the core validates what comes back.
- Name the settings it needs (key, model, base URL) in `settings`, and never log any of them.
"""
from dataclasses import dataclass
from typing import Optional

from scandalous import ext


@dataclass
class Answer:
    """What a provider returns for one request.

    text        the model's answer, as text (the caller parses and checks it against the schema)
    usage       what it cost: a dict like {"input_tokens": 1500, "output_tokens": 300}, or None
    request_id  the provider's id for the request, for looking it up afterwards, or None
    stop_reason how the answer ended ("end_turn", "max_tokens", "refusal", ...), or None
    served_by   which model actually answered, when the provider can say, or None
    thinking    the model's thinking, as a list of strings, or None
    explanation what the model said when it did not answer (a refusal), or None
    """
    text: Optional[str] = None
    usage: Optional[dict] = None
    request_id: Optional[str] = None
    stop_reason: Optional[str] = None
    served_by: Optional[str] = None
    thinking: Optional[list] = None
    explanation: Optional[str] = None


class Provider(ext.ExtensionPoint):
    """The extension point. Subclass it to talk to another model.

    `name` is what the model log records (which provider answered). `settings` names what the provider needs
    to work — key, model, base URL — as {setting: value}: the app shows the names, never the values.
    `capabilities` say what the provider supports: pictures, structured output, tools. The app turns a feature
    off with a reason when its provider lacks what the feature needs, instead of failing in the middle of it.
    """
    name = "provider"
    settings: dict = {}
    capabilities = {"pictures": True, "structured_output": True, "tools": False}

    def answer(self, content, schema=None, system=None, **kwargs) -> Answer:
        """Answer one request. `content` is the Messages-style content: a list of {"type": "text"|"image", ...}
        blocks (or a string). `schema`, when the provider supports structured output, is the JSON schema the
        answer must follow; `system` is the guide text. -> an Answer. Raises RuntimeError when the model could
        not be reached or refused, ValueError when it answered but the answer cannot be used."""
        raise NotImplementedError


def default_provider(client=None, settings=None) -> Provider:
    """The provider the app uses: the one chosen for the `provider` point (the first one: Anthropic). `client`, a
    raw vendor client or a test's stand-in for one, is handed to the provider instead of it building its own."""
    if client is None:
        return ext.get("provider", settings=settings)
    return ext.factory("provider", settings=settings)(client)


def feature_unavailable(provider: Provider, capability: str, feature: str):
    """A provider that lacks what a feature needs: the feature is unavailable with a stated reason, not an
    exception. -> the reason, in words."""
    return "%s: the model provider '%s' does not support %s" % (feature, provider.name, capability)


def image_block(png, max_px=1500):
    """A Messages-API image block from a PNG. `png` is either a BGR image (encoded and, over `max_px` pixels on
    a side, downscaled first) or PNG bytes (used as they are). -> {"type": "image", "source": {...}}."""
    import base64
    if isinstance(png, (bytes, bytearray)):
        data = base64.standard_b64encode(bytes(png)).decode("ascii")
    else:
        import cv2
        h, w = png.shape[:2]
        if max(h, w) > max_px:
            k = max_px / max(h, w)
            png = cv2.resize(png, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        data = base64.standard_b64encode(cv2.imencode(".png", png)[1].tobytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


ext.declare("provider", Provider, "anthropic", title="AI model", group="CAD model")
