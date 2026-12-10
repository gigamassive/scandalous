# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""A test that clears the extension registry does not take the rest of the suite's points with it (tests/conftest.py).
This file sorts after tests/test_ext.py, whose every test clears the registry."""
from scandalous import ext
from scandalous.interfaces.driver import get_driver


def test_a_point_declared_before_a_test_cleared_the_registry_is_there_for_the_next_test():
    assert get_driver(settings={}) is not None            # declares the `driver` point, if nothing has yet
    ext._reset()                                          # what tests/test_ext.py and tests/test_settings.py do


def test_the_driver_point_is_still_declared_after_that():
    assert "driver" in ext._POINTS
    assert get_driver(settings={}) is not None
