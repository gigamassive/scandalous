# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""3D scanning on Linux, from scan to CAD model.

The scanner itself is a driver plugin (plugins/drivers/einscan_hx/): the core imports
nothing from it, and the app asks the registry (scandalous.interfaces.driver.get_driver) for a driver. The scan pipeline's stages
(scandalous.pipeline) are extension points too (plugins/stages/): the app's workers run them through scandalous.pipeline,
and the data between them is documented there.
"""
