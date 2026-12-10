# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
import os

from scandalous.keys import load_api_key


def test_key_file_is_loaded_unless_the_environment_has_one(tmp_path):
    f = tmp_path / "anthropic_key"
    f.write_text("sk-test-123\n")
    os.chmod(f, 0o600)
    env = {}
    assert load_api_key(str(f), env) == "" and env["ANTHROPIC_API_KEY"] == "sk-test-123"
    env = {"ANTHROPIC_API_KEY": "from-env"}
    assert load_api_key(str(f), env) == "" and env["ANTHROPIC_API_KEY"] == "from-env"


def test_missing_empty_or_exposed_key_files_give_a_note_without_the_key(tmp_path):
    env = {}
    assert "No API key for the AI model" in load_api_key(str(tmp_path / "none"), env) and not env
    f = tmp_path / "anthropic_key"
    f.write_text("\n")
    assert "empty" in load_api_key(str(f), env) and not env
    f.write_text("sk-test-456")
    os.chmod(f, 0o644)
    note = load_api_key(str(f), env)
    assert "chmod 600" in note and "sk-test-456" not in note and env["ANTHROPIC_API_KEY"] == "sk-test-456"
