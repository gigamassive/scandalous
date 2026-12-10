# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Put the repo root on sys.path so a tools/ script can import the core (scandalous) as a package.

Every tools/ script imports this first; none of them needs to spell the path out itself.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
