# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Put the repo root on sys.path so a script in this folder can import the core (scandalous) and the driver
(scandalous_plugins.drivers.einscan_hx) as packages.

Every script here imports this first; none of them needs to spell the path out itself.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

import scandalous.interfaces.driver  # noqa: E402,F401  (declares the driver point, which makes the plugin packages importable)
