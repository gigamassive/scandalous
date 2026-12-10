# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the Unix-socket live bridge.

Three suites:
1. Protocol tests: a fake server over a tmp socket, exercised via BridgeClient.
2. App-side tests: Scandalous loaded with QT_QPA_PLATFORM=offscreen (no show()).
3. Scanner isolation: the scanner driver (plugins/drivers/einscan_hx) must never be imported.
"""
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from scandalous.agent.bridge import BridgeClient, BridgeBusy, BridgeError, decode_msg, encode_msg, handle_connection, LiveBridge


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tmp_sock(tmp_path):
    return str(tmp_path / "test.sock")


def _make_server(sock_path, *, objects=None, is_scanning=False):
    """Start a fake bridge server in a daemon thread.  Returns (thread, state)."""
    state = {
        "objects": list(objects or []),
        "history": [],         # [(name, prev)]
        "updates": [],         # [(name, tool, data)]
        "undos": 0,
    }
    _scanning = threading.Event()
    if is_scanning:
        _scanning.set()

    def get_snapshot():
        return list(state["objects"])

    def apply_update(name, tool, data):
        prev = next((o for o in state["objects"] if o["name"] == name), None)
        state["history"].append((name, prev))
        state["objects"] = [o for o in state["objects"] if o["name"] != name]
        state["objects"].append({"name": name, "kind": "mesh" if "F" in data else "scan", "data": data})
        state["updates"].append((name, tool, data))

    def do_undo():
        if not state["history"]:
            raise BridgeError("nothing to undo")
        name, prev = state["history"].pop()
        state["objects"] = [o for o in state["objects"] if o["name"] != name]
        if prev is not None:
            state["objects"].append(prev)
        state["undos"] += 1
        return name

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    srv.settimeout(2.0)

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                break
            except OSError:
                break
            handle_connection(conn, get_snapshot, apply_update, do_undo, _scanning.is_set)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    return t, state, srv


def _mesh_data(n=4):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    F = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    return {"V": V, "F": F}


def _scan_data(n=100):
    pts = np.random.default_rng(42).random((n, 3)).astype(np.float32)
    return {"points": pts, "origins": pts + 1.0, "frames": np.zeros(n, np.int32), "board": np.zeros(0)}


# ---------------------------------------------------------------------------
# Suite 1: protocol tests over a temporary socket
# ---------------------------------------------------------------------------

def test_both_ends_share_one_socket_name(monkeypatch):
    """The app and the MCP server take the socket from the one constant in scandalous.agent.bridge: scandalous.sock under
    $XDG_RUNTIME_DIR."""
    from scandalous.agent.bridge import SOCKET_NAME, default_socket_path
    assert SOCKET_NAME == "scandalous.sock"
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert default_socket_path() == "/run/user/1000/scandalous.sock"
    # the MCP server's --live path comes from this same default_socket_path (scandalous/agent/mcp_server.py imports it)
    import scandalous.agent.mcp_server as mcp_server
    import inspect
    src = inspect.getsource(mcp_server.main)
    assert "default_socket_path" in src


def test_get_objects_returns_published_data(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    mesh = _mesh_data()
    _make_server(sock_path, objects=[{"name": "mesh", "kind": "mesh", "data": mesh}])
    with BridgeClient(sock_path) as c:
        objects = c.get_objects()
    assert len(objects) == 1
    obj = objects[0]
    assert obj["name"] == "mesh" and obj["kind"] == "mesh"
    assert np.allclose(obj["data"]["V"], mesh["V"])
    assert np.array_equal(obj["data"]["F"], mesh["F"])


def test_push_update_roundtrip(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    _, state, _ = _make_server(sock_path)
    mesh = _mesh_data()
    with BridgeClient(sock_path) as c:
        ack = c.push_update("my_mesh", mesh, tool="mesh_scan")
    assert ack == "my_mesh"
    assert len(state["updates"]) == 1
    name, tool, data = state["updates"][0]
    assert name == "my_mesh" and tool == "mesh_scan"
    assert np.allclose(data["V"], mesh["V"])


def test_numpy_arrays_survive_roundtrip(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    scan = _scan_data()
    _, state, _ = _make_server(sock_path)
    with BridgeClient(sock_path) as c:
        c.push_update("scan", scan, tool="transform")
    _, _, received = state["updates"][0]
    assert np.allclose(received["points"], scan["points"])
    assert np.array_equal(received["frames"], scan["frames"])
    assert received["board"].shape == (0,)


def test_undo(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    mesh = _mesh_data()
    _, state, _ = _make_server(sock_path, objects=[{"name": "m", "kind": "mesh", "data": mesh}])
    new_mesh = _mesh_data()
    new_mesh["V"] = new_mesh["V"] * 2
    with BridgeClient(sock_path) as c:
        c.push_update("m", new_mesh, tool="transform")
        undone = c.undo()
    assert undone == "m"
    assert state["undos"] == 1
    # object should be restored
    assert any(o["name"] == "m" for o in state["objects"])
    orig = next(o for o in state["objects"] if o["name"] == "m")
    assert np.allclose(orig["data"]["V"], mesh["V"])


def test_busy_while_scanning_refuses_update(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    _make_server(sock_path, is_scanning=True)
    with BridgeClient(sock_path) as c:
        with pytest.raises(BridgeBusy):
            c.push_update("mesh", _mesh_data())


def test_scanner_control_message_is_rejected(tmp_path):
    """Any type outside PERMITTED_CLIENT_TYPES must be rejected with 'error'."""
    sock_path = _tmp_sock(tmp_path)
    _make_server(sock_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        s.sendall(encode_msg({"type": "start_scan"}))
        # Server should send an error then close the connection.
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
        msg = decode_msg(data.split(b"\n")[0])
    assert msg["type"] == "error"
    assert "not permitted" in msg["message"]


def test_unknown_message_type_is_rejected(tmp_path):
    sock_path = _tmp_sock(tmp_path)
    _make_server(sock_path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        s.sendall(encode_msg({"type": "configure_emitters", "power": 100}))
        data = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            data += chunk
    msg = decode_msg(data.split(b"\n")[0])
    assert msg["type"] == "error"


def test_get_objects_then_update_then_get_again(tmp_path):
    """After an update the app's snapshot reflects the new object."""
    sock_path = _tmp_sock(tmp_path)
    scan = _scan_data()
    _make_server(sock_path, objects=[{"name": "scan", "kind": "scan", "data": scan}])
    mesh = _mesh_data()
    with BridgeClient(sock_path) as c:
        orig = c.get_objects()
        c.push_update("scan", mesh, tool="mesh_scan")
        updated = c.get_objects()
    assert orig[0]["kind"] == "scan"
    new = next(o for o in updated if o["name"] == "scan")
    assert new["kind"] == "mesh"


# ---------------------------------------------------------------------------
# Suite 2: app-side tests (offscreen Qt, no show())
# ---------------------------------------------------------------------------

def _qt_available():
    try:
        import PySide6.QtWidgets  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _qt_available(), reason="PySide6 not installed")
def test_app_bridge_receives_mesh_and_shows_it(tmp_path):
    """Load scandalous.py via importlib; the app shows a bridge mesh in the 3D view."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sock_path = str(tmp_path / "app.sock")

    # Load the app module without running main().
    import importlib.util as ilu
    repo = os.path.dirname(os.path.dirname(__file__))
    spec = ilu.spec_from_file_location("hxscan_app", os.path.join(repo, "app", "scandalous.py"))
    app_mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    from PySide6 import QtWidgets
    qt_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    # Create Main with a custom bridge socket path (no show()).
    win = app_mod.Main(bridge_path=sock_path)
    # Give the bridge thread a moment to bind.
    deadline = time.time() + 2.0
    while not os.path.exists(sock_path) and time.time() < deadline:
        time.sleep(0.05)
    assert os.path.exists(sock_path), "bridge socket did not appear"

    mesh = _mesh_data()
    with BridgeClient(sock_path) as c:
        ack = c.push_update("mesh", mesh, tool="transform")
    assert ack == "mesh"

    # Process Qt events so the queued signal is delivered.
    for _ in range(20):
        qt_app.processEvents()
        time.sleep(0.02)

    # The mesh item should now exist in the 3D view.
    assert win.mesh_item is not None, "mesh_item not set after bridge update"

    win._bridge.running = False
    win._bridge.wait(2000)


@pytest.mark.skipif(not _qt_available(), reason="PySide6 not installed")
def test_app_bridge_rejects_scanner_control(tmp_path):
    """The app's bridge rejects a scanner-control message type."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sock_path = str(tmp_path / "app2.sock")

    import importlib.util as ilu
    repo = os.path.dirname(os.path.dirname(__file__))
    spec = ilu.spec_from_file_location("hxscan_app2", os.path.join(repo, "app", "scandalous.py"))
    app_mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    from PySide6 import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    win = app_mod.Main(bridge_path=sock_path)
    deadline = time.time() + 2.0
    while not os.path.exists(sock_path) and time.time() < deadline:
        time.sleep(0.05)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        s.sendall(encode_msg({"type": "stop_scan"}))
        data = b""
        s.settimeout(2.0)
        try:
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        except socket.timeout:
            pass
    assert data, "no response from app bridge"
    msg = decode_msg(data.split(b"\n")[0])
    assert msg["type"] == "error"

    win._bridge.running = False
    win._bridge.wait(2000)


@pytest.mark.skipif(not _qt_available(), reason="PySide6 not installed")
def test_app_bridge_refuses_edit_while_scanning(tmp_path):
    """While a 'scan' is in progress the bridge replies busy."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sock_path = str(tmp_path / "app3.sock")

    import importlib.util as ilu
    repo = os.path.dirname(os.path.dirname(__file__))
    spec = ilu.spec_from_file_location("hxscan_app3", os.path.join(repo, "app", "scandalous.py"))
    app_mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    from PySide6 import QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

    win = app_mod.Main(bridge_path=sock_path)
    # Simulate a running source by assigning a truthy sentinel.
    win.source = object()

    deadline = time.time() + 2.0
    while not os.path.exists(sock_path) and time.time() < deadline:
        time.sleep(0.05)

    with BridgeClient(sock_path) as c:
        with pytest.raises(BridgeBusy):
            c.push_update("mesh", _mesh_data())

    win.source = None
    win._bridge.running = False
    win._bridge.wait(2000)


# ---------------------------------------------------------------------------
# Suite 3: the scanner driver must never be opened
# ---------------------------------------------------------------------------

def test_importing_bridge_never_opens_scanner():
    code = (
        "import sys\n"
        "import scandalous.agent.bridge\n"
        "from scandalous.agent.bridge import BridgeClient, LiveBridge, handle_connection\n"
        "print(sorted(m for m in sys.modules if m.startswith('scandalous_plugins.drivers.einscan_hx')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", f"scanner drivers were imported: {out.strip()}"


def test_mcp_server_with_live_flag_never_opens_scanner(tmp_path):
    """build_server(live_path=...) that cannot connect must not open the scanner."""
    code = (
        "import sys\n"
        "import scandalous.agent.mcp_server as S\n"
        f"S.build_server('{tmp_path}', live_path='/nonexistent/sock')\n"
        "print(sorted(m for m in sys.modules if m.startswith('scandalous_plugins.drivers.einscan_hx')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", f"scanner drivers were imported: {out.strip()}"


# ---------------------------------------------------------------------------
# Suite 4: live bridge MCP integration (file-only fallback)
# ---------------------------------------------------------------------------

def test_live_bridge_fallback_when_app_not_running(tmp_path):
    """build_server with an unreachable socket must still work in file-only mode."""
    from scandalous.agent.mcp_server import build_server
    server = build_server(str(tmp_path), live_path=str(tmp_path / "no_such.sock"))
    assert server.live_bridge is None


def test_live_bridge_loads_app_objects_and_pushes_edits(tmp_path):
    """LiveBridge.load_into populates the workspace; push_changes sends edits back."""
    from scandalous.agent.workspace import Workspace

    sock_path = _tmp_sock(tmp_path)
    mesh = _mesh_data()
    _, state, _ = _make_server(sock_path, objects=[{"name": "mesh", "kind": "mesh", "data": mesh}])

    ws = Workspace(str(tmp_path / "work"))

    with LiveBridge(sock_path) as lb:
        names = lb.load_into(ws)
        assert "mesh" in names
        assert "mesh" in ws.objects

        # Simulate a tool that modifies the mesh.
        old_obj = ws.objects["mesh"]
        V2 = np.asarray(old_obj["V"], float) * 2
        ws.put("mesh", {"V": V2, "F": old_obj["F"]}, "scale 2x")

        pushed = lb.push_changes(ws, tool_name="transform")

    assert "mesh" in pushed
    assert len(state["updates"]) == 1
    name, tool, data = state["updates"][0]
    assert name == "mesh" and tool == "transform"
    assert np.allclose(data["V"], mesh["V"] * 2)


def test_live_bridge_push_skips_unchanged_objects(tmp_path):
    """push_changes must not send objects that haven't changed."""
    from scandalous.agent.workspace import Workspace

    sock_path = _tmp_sock(tmp_path)
    scan = _scan_data()
    _, state, _ = _make_server(sock_path, objects=[{"name": "scan", "kind": "scan", "data": scan}])

    ws = Workspace(str(tmp_path / "work"))
    with LiveBridge(sock_path) as lb:
        lb.load_into(ws)
        # No changes.
        lb.push_changes(ws, tool_name="list_objects")

    assert len(state["updates"]) == 0


def test_the_socket_has_a_home_on_a_machine_with_no_runtime_folder(tmp_path, monkeypatch):
    """With no XDG_RUNTIME_DIR and no /run/user/<uid> (a container, a bare ssh session) the socket goes in a folder
    of the user's own under the temp folder, made on the spot and closed to others, so the app's server can bind it
    and scandalous-mcp finds the same path."""
    import stat
    import tempfile

    from scandalous.agent import bridge
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(bridge, "_login_runtime_dir", lambda: str(tmp_path / "absent"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    path = bridge.default_socket_path()
    folder = os.path.dirname(path)
    assert folder == str(tmp_path / f"scandalous-{os.getuid()}") and os.path.basename(path) == bridge.SOCKET_NAME
    assert os.path.isdir(folder) and stat.S_IMODE(os.stat(folder).st_mode) == 0o700
    assert bridge.default_socket_path() == path                       # the same place every time
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))      # a runtime folder that is named still wins
    assert bridge.default_socket_path() == str(tmp_path / "run" / bridge.SOCKET_NAME)
