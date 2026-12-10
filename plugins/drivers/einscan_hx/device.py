# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scanner = HID control + UVC capture, with the bring-up sequence confirmed on hardware."""
from .frames import split_frame
from .hid import HxControl
from .v4l2 import Capture

POWER_ON_TRIGGER = 5   # free run: the camera sends nothing in this mode
SYNC_1TO1 = 2          # alternating mono pair / colour frames


class Scanner:
    def __init__(self, hid_path=None, video_path=None):
        self.ctl = HxControl(hid_path)
        self.cap = Capture(video_path)

    def info(self):
        return {"firmware": self.ctl.firmware_version(), "serial": self.ctl.serial(),
                "heartbeat": self.ctl.heartbeat().hex(), **self.ctl.status()}

    def start(self, trigger_mode=SYNC_1TO1):
        self.ctl.safe_idle()
        self.cap.start()
        self.ctl.trigger_mode(trigger_mode)  # frames start flowing on this write

    def frames(self, timeout=1.0):
        """Yield (seq, ts, kind, images) forever; skips timeouts."""
        while True:
            r = self.cap.read(timeout)
            if r is None:
                continue
            seq, ts, buf = r
            kind, imgs = split_frame(buf)
            yield seq, ts, kind, imgs

    def stop(self):
        try:
            self.ctl.safe_idle()
            self.ctl.trigger_mode(POWER_ON_TRIGGER)
        finally:
            self.cap.stop()

    def close(self):
        try:
            self.stop()
        finally:
            self.cap.close()
            self.ctl.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
