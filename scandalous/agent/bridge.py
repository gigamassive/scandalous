# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unix-socket bridge between Scandalous and scandalous-mcp / other clients.

Newline-delimited JSON over a local Unix socket at $XDG_RUNTIME_DIR/scandalous.sock, created with mode 0600; no
networking. A client may ask for the app's objects, push an edited object back, or undo the last bridge edit (the
messages are listed at PERMITTED_CLIENT_TYPES). Any other message type is answered with "error" and the connection
is closed. A numpy array travels as {"__ndarray__": true, "dtype": "float32", "shape": [N, 3], "data": "<base64>"}.
"""
import base64
import json
import os
import socket as _socket

import numpy as np

SOCKET_NAME = "scandalous.sock"

# Only these types are permitted from clients. Everything else is treated as a
# scanner-control attempt and rejected.
#   {"type": "get_objects"}                             -> {"type": "objects", "objects": [{"name", "kind", "data"}]}
#   {"type": "update", "name", "tool", "data": {...}}   -> {"type": "ack", "name": ...}
#   {"type": "undo"}                                    -> {"type": "ack", "name": <what was undone>}
# Instead of an ack: {"type": "busy", "message": ...} while a scan runs, {"type": "error", "message": ...} when refused.
PERMITTED_CLIENT_TYPES = frozenset({"get_objects", "update", "undo"})


def _login_runtime_dir():
    return f"/run/user/{os.getuid()}"


def default_socket_path():
    """$XDG_RUNTIME_DIR/scandalous.sock, or /run/user/<uid>/scandalous.sock. On a machine with neither (a container,
    a bare ssh session) it is <temp folder>/scandalous-<uid>/scandalous.sock, the folder made here and closed to
    other users."""
    runtime = os.environ.get("XDG_RUNTIME_DIR") or _login_runtime_dir()
    if not os.environ.get("XDG_RUNTIME_DIR") and not os.path.isdir(runtime):
        import tempfile
        runtime = os.path.join(tempfile.gettempdir(), f"scandalous-{os.getuid()}")
        os.makedirs(runtime, mode=0o700, exist_ok=True)
        os.chmod(runtime, 0o700)
    return os.path.join(runtime, SOCKET_NAME)


# ---------------------------------------------------------------------------
# Wire encoding
# ---------------------------------------------------------------------------

def _ndarray_default(obj):
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True, "dtype": str(obj.dtype),
                "shape": list(obj.shape),
                "data": base64.b64encode(np.ascontiguousarray(obj).tobytes()).decode()}
    raise TypeError(type(obj))


def _ndarray_hook(d):
    if isinstance(d, dict) and d.get("__ndarray__"):
        arr = np.frombuffer(base64.b64decode(d["data"]), dtype=d["dtype"])
        return arr.reshape(d["shape"])
    return d


def encode_msg(msg: dict) -> bytes:
    """Encode a message dict to newline-terminated JSON bytes."""
    return (json.dumps(msg, default=_ndarray_default) + "\n").encode()


def decode_msg(line: bytes) -> dict:
    """Decode a JSON line to a message dict (numpy arrays restored)."""
    return json.loads(line, object_hook=_ndarray_hook)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BridgeError(Exception):
    pass


class BridgeBusy(BridgeError):
    pass


# ---------------------------------------------------------------------------
# Server-side connection handler (called from the app's BridgeServer thread)
# ---------------------------------------------------------------------------

def handle_connection(conn, get_snapshot, apply_update, do_undo, is_scanning):
    """Serve one client connection until it closes or sends a message that is not permitted (blocking: the app runs
    it in a daemon thread).

    `conn` is an accepted socket. `get_snapshot()` returns the objects as a list of {"name", "kind", "data"} dicts.
    `apply_update(name, tool, data)` stores an edit and may raise BridgeError or BridgeBusy. `do_undo()` returns a
    description and may raise BridgeError. `is_scanning()` is True while a scan runs: updates are then answered "busy".
    """
    buf = b""
    with conn:
        conn.settimeout(60.0)
        while True:
            try:
                while b"\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                line, buf = buf.split(b"\n", 1)
                msg = decode_msg(line)
            except (OSError, json.JSONDecodeError):
                return

            msg_type = msg.get("type")

            if msg_type not in PERMITTED_CLIENT_TYPES:
                # Scanner-control attempt or unknown type: reject and close.
                try:
                    conn.sendall(encode_msg({
                        "type": "error",
                        "message": f"message type {msg_type!r} is not permitted",
                    }))
                except OSError:
                    pass
                return

            if msg_type == "get_objects":
                try:
                    objects = get_snapshot()
                    conn.sendall(encode_msg({"type": "objects", "objects": objects}))
                except (BridgeError, ValueError, TypeError) as e:
                    try:
                        conn.sendall(encode_msg({"type": "error", "message": str(e)}))
                    except OSError:
                        return
                except OSError:
                    return

            elif msg_type == "update":
                if is_scanning():
                    try:
                        conn.sendall(encode_msg({"type": "busy", "message": "scanner is running"}))
                    except OSError:
                        return
                    continue
                name = msg.get("name", "")
                tool = msg.get("tool", "")
                data = msg.get("data", {})
                try:
                    apply_update(name, tool, data)
                    conn.sendall(encode_msg({"type": "ack", "name": name}))
                except (BridgeBusy,) as e:
                    try:
                        conn.sendall(encode_msg({"type": "busy", "message": str(e)}))
                    except OSError:
                        return
                except (BridgeError, ValueError, KeyError, TypeError) as e:
                    try:
                        conn.sendall(encode_msg({"type": "error", "message": str(e)}))
                    except OSError:
                        return
                except OSError:
                    return

            elif msg_type == "undo":
                try:
                    desc = do_undo()
                    conn.sendall(encode_msg({"type": "ack", "name": desc}))
                except (BridgeError, ValueError) as e:
                    try:
                        conn.sendall(encode_msg({"type": "error", "message": str(e)}))
                    except OSError:
                        return
                except OSError:
                    return


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class BridgeClient:
    """Synchronous client for the Scandalous bridge socket.

    Use as a context manager or call connect() / close() explicitly::

        with BridgeClient() as c:
            objects = c.get_objects()
    """

    def __init__(self, path=None):
        self.path = path or default_socket_path()
        self._sock = None
        self._buf = b""

    # --- context manager -------------------------------------------------

    def connect(self):
        s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        s.connect(self.path)
        self._sock = s
        return self

    def close(self):
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *_):
        self.close()

    # --- low-level I/O ---------------------------------------------------

    def _send(self, msg: dict):
        self._sock.sendall(encode_msg(msg))

    def _recv(self) -> dict:
        while b"\n" not in self._buf:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise BridgeError("bridge connection closed")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return decode_msg(line)

    # --- protocol --------------------------------------------------------

    def get_objects(self) -> list:
        """Request the current scan / mesh / series objects from the app."""
        self._send({"type": "get_objects"})
        reply = self._recv()
        if reply.get("type") == "objects":
            return reply.get("objects", [])
        raise BridgeError(reply.get("message", f"unexpected reply: {reply.get('type')!r}"))

    def push_update(self, name: str, data: dict, tool: str = "") -> str:
        """Push an edited object to the app.  Returns the acknowledged name."""
        self._send({"type": "update", "name": name, "tool": tool, "data": data})
        reply = self._recv()
        if reply.get("type") == "ack":
            return reply.get("name", name)
        if reply.get("type") == "busy":
            raise BridgeBusy(reply.get("message", "scanner is running"))
        raise BridgeError(reply.get("message", f"unexpected reply: {reply.get('type')!r}"))

    def undo(self) -> str:
        """Undo the last bridge edit.  Returns the description of what was undone."""
        self._send({"type": "undo"})
        reply = self._recv()
        if reply.get("type") == "ack":
            return reply.get("name", "")
        raise BridgeError(reply.get("message", f"unexpected reply: {reply.get('type')!r}"))


# ---------------------------------------------------------------------------
# LiveBridge: MCP-side helper that syncs workspace edits to the running app
# ---------------------------------------------------------------------------

class LiveBridge:
    """Connects to the running Scandalous app and syncs workspace edits after each tool call.

    If the app is not running (socket missing) the constructor raises BridgeError;
    callers should catch that and fall back to file-only mode.
    """

    def __init__(self, path=None):
        self._client = BridgeClient(path)
        self._client.connect()
        self._last_pushed = {}   # name -> obj reference last pushed to the app

    def load_into(self, ws) -> list:
        """Load the app's current objects into *ws* and return the object names."""
        objects = self._client.get_objects()
        names = []
        for item in objects:
            name = item.get("name", "")
            data = item.get("data", {})
            if not name or not isinstance(data, dict):
                continue
            ws.put(name, data, f"loaded from app ({name})")
            self._last_pushed[name] = ws.objects[name]
            names.append(name)
        return names

    def push_changes(self, ws, tool_name: str = "") -> list:
        """Push any objects that changed since the last push.  Returns pushed names."""
        pushed = []
        for name, obj in list(ws.objects.items()):
            if obj is not self._last_pushed.get(name):
                try:
                    self._client.push_update(name, obj, tool=tool_name)
                    self._last_pushed[name] = obj
                    pushed.append(name)
                except (BridgeError, OSError):
                    pass
        return pushed

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
