# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Claude API key for Scandalous's agent features, read at startup from a private file outside the repo.

    ~/.config/scandalous/anthropic_key      one line, the key; chmod 600

An ANTHROPIC_API_KEY already in the environment wins. The key is never logged, shown or written anywhere.
"""
import os

from scandalous import paths

KEY_FILE = os.path.join(paths.config_dir(), "anthropic_key")


def load_api_key(path=None, env=None):
    """Put the key from the file into the environment if none is set. -> a note for the status line ("" when all is
    well): no key, an empty file, or a file other users can read."""
    env = os.environ if env is None else env
    path = path or KEY_FILE
    if env.get("ANTHROPIC_API_KEY"):
        return ""
    try:
        with open(path) as f:
            key = f.read().strip()
        mode = os.stat(path).st_mode & 0o077
    except OSError:
        return f"No API key for the AI model: put it in {path} (chmod 600) to turn on the agent features"
    if not key:
        return f"{path} is empty: the agent features stay off"
    env["ANTHROPIC_API_KEY"] = key
    return f"{path} can be read by other users: run chmod 600 on it" if mode else ""
