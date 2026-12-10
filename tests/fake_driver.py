# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The fake driver's class for tests: it is a plugin file (plugins/drivers/fake.py), so it is reached through the
extension point, not imported from the core."""
from scandalous import ext
import scandalous.interfaces.driver  # noqa: F401  (declares the point)

FakeDriver = type(ext.get("driver", settings={"driver": "fake"}))
