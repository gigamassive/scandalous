# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The socket server the agent's MCP tools reach the app through."""
import os
import socket as _socket
import threading

from PySide6 import QtCore

from scandalous.agent.bridge import BridgeError, handle_connection



def _kind_of(data: dict) -> str:
    """Return 'mesh' or 'scan' based on the keys present in a data dict."""
    return "mesh" if "F" in data else "scan"


class BridgeServer(QtCore.QThread):
    """Background Unix-socket server for live MCP editing (read-only toward the hardware).

    Call ``set_snapshot(objects)`` from the UI thread whenever the app's objects change;
    connect ``update_received`` to show changes in the 3D view.
    """

    # Emitted in the UI thread (queued connection) when an MCP client pushes an edit.
    # Arguments: name (str), tool (str), data (dict)
    update_received = QtCore.Signal(str, str, object)

    def __init__(self, path: str, is_scanning_fn):
        """
        Parameters
        ----------
        path
            Filesystem path for the Unix socket.
        is_scanning_fn
            Callable() -> bool: returns True while a scan is running.
        """
        super().__init__()
        self.path = path
        self._is_scanning_fn = is_scanning_fn
        self.running = True
        self._lock = threading.Lock()
        self._objects: dict = {}           # name -> {"name", "kind", "data"}
        self._bridge_history: list = []    # [(name, prev_entry)] for undo

    # --- called from the UI thread ---------------------------------------

    def set_snapshot(self, objects: list):
        """Replace the published objects.  Call from the UI thread."""
        with self._lock:
            self._objects = {o["name"]: o for o in objects}

    # --- callbacks for handle_connection (called from worker threads) ----

    def _get_snapshot(self) -> list:
        with self._lock:
            return list(self._objects.values())

    def _apply_update(self, name: str, tool: str, data: dict):
        with self._lock:
            prev = self._objects.get(name)
            entry = {"name": name, "kind": _kind_of(data), "data": data}
            self._objects[name] = entry
            self._bridge_history.append((name, prev))
        # Signal the UI thread to show the update (queued connection is thread-safe).
        self.update_received.emit(name, tool, data)

    def _do_undo(self) -> str:
        with self._lock:
            if not self._bridge_history:
                raise BridgeError("nothing to undo")
            name, prev = self._bridge_history.pop()
            if prev is None:
                self._objects.pop(name, None)
            else:
                self._objects[name] = prev
            restored_data = (prev or {}).get("data")
        tool = "undo"
        if restored_data is not None:
            self.update_received.emit(name, tool, restored_data)
        return name

    def _is_scanning(self) -> bool:
        return self._is_scanning_fn()

    # --- background thread -----------------------------------------------

    def run(self):
        try:
            os.unlink(self.path)
        except OSError:
            pass
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as srv:
            srv.bind(self.path)
            os.chmod(self.path, 0o600)
            srv.listen(4)
            srv.settimeout(0.5)
            while self.running:
                try:
                    conn, _ = srv.accept()
                except _socket.timeout:
                    continue
                except OSError:
                    break
                t = threading.Thread(
                    target=handle_connection,
                    args=(conn, self._get_snapshot, self._apply_update,
                          self._do_undo, self._is_scanning),
                    daemon=True,
                )
                t.start()
        try:
            os.unlink(self.path)
        except OSError:
            pass
