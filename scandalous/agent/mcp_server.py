# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scandalous's scan and mesh tools as an MCP server, so Claude Code or Claude Desktop can work on scans.

    bin/scandalous-mcp [--workdir ~/hx_agent] [--live]

Speaks MCP over stdio and serves every tool in scandalous.agent.REGISTRY. Files are read from and written to the
workdir only. `--live` loads the running app's objects over its Unix-socket bridge and pushes each change back; with
no app running it works on files only. It makes no model calls, needs no API key and never imports or opens the scanner.
"""
import argparse
import json
import os
import sys

import anyio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from scandalous.agent.tools import REGISTRY, call
from scandalous.agent.workspace import Workspace

DEFAULT_WORKDIR = "~/hx_agent"
INSTRUCTIONS = (
    "Tools for EinScan HX scans and meshes, in mm. Start with list_objects, or load a *_scan.npz scan or an .stl mesh "
    "from the workspace folder. Look at shapes with render_views before measuring or cutting. mesh_scan turns a scan "
    "into a closed, printable mesh; merge_scans aligns scans of one object taken in different orientations. save_stl "
    "writes inside the workspace folder only. undo reverts the last change.")
INSTRUCTIONS_LIVE = INSTRUCTIONS + (
    " [live mode] Objects were pre-loaded from the running Scandalous app; every edit is pushed back and shown in the "
    "3D view immediately.")


def tool_list():
    return [types.Tool(name=t["name"], description=t["description"], input_schema=t["input_schema"])
            for t in REGISTRY.values()]


def to_result(result):
    """A tool's dict -> MCP CallToolResult: errors flagged, images as image content, the rest as JSON text."""
    if "error" in result:
        return types.CallToolResult(content=[types.TextContent(text=str(result["error"]))], is_error=True)
    images = result.get("images")
    if images:
        meta = {k: v for k, v in result.items() if k != "images"}
        meta["views"] = [i["view"] for i in images]
        content = [types.TextContent(text=json.dumps(meta))]
        content += [types.ImageContent(data=i["png_base64"], mime_type=i.get("mime_type", "image/png")) for i in images]
        return types.CallToolResult(content=content)
    return types.CallToolResult(content=[types.TextContent(text=json.dumps(result))], structured_content=result)


def build_server(workdir=DEFAULT_WORKDIR, live_path=None):
    """Build the MCP server over the workspace folder `workdir` (made if missing).

    `live_path` is the app's bridge socket: when given, the app's objects are loaded into the workspace and every
    change is pushed back. With None, or when the app cannot be reached, the server works on files only.
    """
    root = os.path.expanduser(workdir)
    os.makedirs(root, exist_ok=True)
    ws = Workspace(root)
    lock = anyio.Lock()             # one tool at a time: the workspace is not shared between threads

    # Try to connect the live bridge (best-effort: fall back silently if the app is not running).
    live_bridge = None
    instructions = INSTRUCTIONS
    if live_path is not None:
        try:
            from scandalous.agent.bridge import LiveBridge
            bridge = LiveBridge(live_path)
            names = bridge.load_into(ws)
            live_bridge = bridge
            instructions = INSTRUCTIONS_LIVE
            print(f"[scandalous-mcp] live mode: loaded {len(names)} object(s) from the app", file=sys.stderr)
        except Exception as exc:
            print(f"[scandalous-mcp] live mode: could not connect to the app ({exc}); using file-only mode", file=sys.stderr)

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tool_list())

    async def on_call_tool(ctx, params):
        async with lock:            # tools are numpy-heavy: run them off the event loop
            result = await anyio.to_thread.run_sync(call, ws, params.name, dict(params.arguments or {}))
            if live_bridge is not None and "error" not in result:
                await anyio.to_thread.run_sync(live_bridge.push_changes, ws, params.name)
        return to_result(result)

    server = Server("scandalous", version="0.1.0", instructions=instructions,
                    on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    server.workspace = ws
    server.live_bridge = live_bridge
    return server


async def serve(workdir, live_path=None):
    server = build_server(workdir, live_path=live_path)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
    if server.live_bridge is not None:
        server.live_bridge.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Scandalous tools as an MCP server over stdio")
    ap.add_argument("--workdir", default=DEFAULT_WORKDIR, help="folder the tools read from and write to (default %(default)s)")
    ap.add_argument("--live", action="store_true",
                    help="connect to the running Scandalous app and push every edit back in real time")
    ap.add_argument("--live-socket", default=None, metavar="PATH",
                    help="override the bridge socket path (default: $XDG_RUNTIME_DIR/scandalous.sock)")
    a = ap.parse_args(argv)
    live_path = None
    if a.live:
        from scandalous.agent.bridge import default_socket_path
        live_path = a.live_socket or default_socket_path()
    anyio.run(serve, a.workdir, live_path)


if __name__ == "__main__":
    main()
