# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The real HxControl.transact/command against a scripted fake device on a socket pair (one datagram = one HID report)."""
import os
import socket
import threading
import time

import pytest

from scandalous_plugins.drivers.einscan_hx import hid
from scandalous_plugins.drivers.einscan_hx.hid import HxControl, HxError

OK = bytes.fromhex("07 21 01 05 0d 0a")
FAIL = bytes.fromhex("07 21 00 00 0d 0a")


class Device(threading.Thread):
    """Answers each request with the next script entry: a list of (delay_s, report)."""

    def __init__(self, sock, script):
        super().__init__(daemon=True)
        self.sock, self.script, self.requests = sock, list(script), []

    def run(self):
        while self.script:
            try:
                req = self.sock.recv(hid.REPORT_LEN)
            except OSError:
                return
            if not req:
                return
            self.requests.append(req)
            for delay, rep in self.script.pop(0):
                time.sleep(delay)
                self.sock.send(rep)


@pytest.fixture
def link():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    c = HxControl.__new__(HxControl)
    c.path, c.fd, c.timeout, c.emitters_unlocked = "fake", os.dup(a.fileno()), 0.3, False
    c._lock, c.on_unsolicited = threading.Lock(), None
    yield c, b
    c.close(); a.close(); b.close()


def run(link, script):
    c, b = link
    d = Device(b, script); d.start()
    return c, d


def test_request_framing(link):
    c, d = run(link, [[(0, OK)]])
    c.transact(0x25, (2,))
    d.join(1)
    assert d.requests[0][:5] == bytes([0x02, 0x25, 2, 0x0D, 0x0A]) and len(d.requests[0]) == hid.REPORT_LEN


def test_late_reply_is_superseded_by_the_newest_report(link):
    # 2026-11-17: a late answer was read as the next reply, and every reply after it was one behind
    stale, fresh = bytes.fromhex("07 21 aa 0d 0a"), bytes.fromhex("07 21 bb 0d 0a")
    c, _ = run(link, [[(0, stale), (0.002, fresh)]])
    assert c.transact(0x26)[2] == 0xBB


def test_superseded_report_goes_to_on_unsolicited(link):
    seen = []
    c, _ = run(link, [[(0, FAIL), (0.002, OK)]])
    c.on_unsolicited = seen.append
    assert c.transact(0x26)[2] == 0x01 and seen == [FAIL]


def test_command_recovers_from_a_desynced_reply(link):
    c, d = run(link, [[(0, FAIL)], [(0, OK)]])
    assert c.command(0x26) == bytes([5])
    d.join(1)
    assert len(d.requests) == 2


def test_command_raises_when_the_retry_fails_too(link):
    c, d = run(link, [[(0, FAIL)], [(0, FAIL)]])
    with pytest.raises(HxError, match="opcode 26 failed"):
        c.command(0x26)
    d.join(1)
    assert len(d.requests) == 2


def test_no_reply_raises(link):
    c, _ = run(link, [[]])
    with pytest.raises(HxError, match="no reply"):
        c.transact(0x26)


def test_malformed_reply_raises(link):
    c, _ = run(link, [[(0, bytes.fromhex("05 00 01"))]])
    with pytest.raises(HxError, match="unexpected reply"):
        c.transact(0x26)


def test_forbidden_list_is_exactly_the_dangerous_opcodes():
    assert hid.FORBIDDEN == {0xEE, 0xEF, 0xF3, 0xF6}


@pytest.mark.parametrize("op", sorted(hid.FORBIDDEN))
def test_forbidden_opcodes_never_reach_the_device(link, op):
    c, b = link
    with pytest.raises(HxError, match="forbidden"):
        c.transact(op)
    b.setblocking(False)
    with pytest.raises(BlockingIOError):
        b.recv(hid.REPORT_LEN)
