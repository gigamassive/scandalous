# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Scandalous application. app/scandalous.py is the entry point; the rest is this package:
  source.py           the capture thread (frames from the scanner or a recording)
  workers/            one background worker per module: arguments in, signals out, never a reference to the window
  widgets/, dialogs/  one widget per module; the Settings window, the point-pick dialog, the AI clean-up dialog
  view_helpers.py     thumbnails, the brush cursor, the GL matrices for picking
  bridge_server.py    the socket server the agent's tools reach the app through
  window/             the main window: main.py builds the interface, each other module is one part of it
"""
