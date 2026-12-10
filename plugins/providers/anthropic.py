# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Anthropic model provider (the Claude Messages API).

The only module in the codebase that imports the vendor SDK. It implements scandalous.interfaces.provider.Provider: the
request is a list of text and image blocks, the answer is JSON that follows the schema the core gives it, and the token
usage and the request id come back with it.

Its settings are the key (ANTHROPIC_API_KEY or the ant-auth profile), the model and the base URL. None is ever logged.
"""
import anthropic

from scandalous.interfaces.provider import Answer, Provider

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000


class AnthropicProvider(Provider):
    """Claude, through the Anthropic Messages API. The key comes from ANTHROPIC_API_KEY (set by scandalous.keys from
    ~/.config/scandalous/anthropic_key) or from an ant-auth profile; the base URL from ANTHROPIC_BASE_URL."""
    name = "anthropic"                  # the identifier: the key file and the model log are named for it
    display = "Claude (Anthropic)"
    settings = {"key": "ANTHROPIC_API_KEY", "model": MODEL, "base_url": "https://api.anthropic.com"}
    capabilities = {"pictures": True, "structured_output": True, "tools": True}

    def __init__(self, client=None):
        # `client` stands in for anthropic.Anthropic in tests; None builds one from the environment.
        self.client = client if client is not None else anthropic.Anthropic()

    def answer(self, content, schema=None, system=None, **kwargs) -> Answer:
        """One request to the Messages API. -> an Answer. RuntimeError when it could not be reached or refused
        (authentication, rate limit, an HTTP error, a connection error, a stop reason that is not an answer);
        ValueError when it answered but the answer cannot be used."""
        try:
            resp = self.client.beta.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS, thinking={"type": "adaptive"}, system=system,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=[{"role": "user", "content": content}])
        except anthropic.AuthenticationError as exc:
            raise RuntimeError(
                "Anthropic authentication failed.\n"
                "Set ANTHROPIC_API_KEY or run `ant auth login`.\n"
                f"Detail: {exc}"
            ) from exc
        except anthropic.RateLimitError as exc:
            raise RuntimeError(
                f"Anthropic rate limit reached.  Try again in a moment.\nDetail: {exc}"
            ) from exc
        except anthropic.APIStatusError as exc:
            raise RuntimeError(
                f"Anthropic API error (HTTP {exc.status_code}): {exc.message}"
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise RuntimeError(
                f"Could not reach the Anthropic API: {exc}"
            ) from exc

        rid = getattr(resp, "_request_id", None)
        usage = getattr(resp, "usage", None)
        stop = resp.stop_reason
        if stop == "max_tokens":
            raise RuntimeError(
                f"ran out of output tokens (stop_reason=max_tokens).  Request ID: {rid}"
            )
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        expl = ""
        sd = getattr(resp, "stop_details", None)
        if sd is not None:
            expl = getattr(sd, "explanation", "") or ""

        return Answer(
            text=text,
            usage={k: getattr(usage, k) for k in ("input_tokens", "output_tokens")
                   if isinstance(getattr(usage, k, None), int)},
            request_id=rid,
            stop_reason=stop,
            served_by=getattr(resp, "model", None),
            thinking=[b.thinking for b in resp.content
                      if getattr(b, "type", None) == "thinking" and getattr(b, "thinking", None)],
            explanation=expl,
        )
