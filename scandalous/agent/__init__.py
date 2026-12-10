# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools for an agent working on scans and meshes (no model calls, no scanner access).

    from scandalous.agent import Workspace, call, describe_tools
    ws = Workspace("~/hx_agent")
    call(ws, "load", {"path": "part_scan.npz"})
"""
from scandalous.agent.tools import REGISTRY, call, describe_tools
from scandalous.agent.workspace import Workspace, WorkspaceError

__all__ = ["REGISTRY", "Workspace", "WorkspaceError", "call", "describe_tools"]
