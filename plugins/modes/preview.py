# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The cameras with no light on."""
from scandalous.interfaces.mode import ScanMode


class Preview(ScanMode):
    id, name, version = "preview", "Preview (no lights)", "1.0"
