# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal V4L2 mmap capture (x86_64 struct layouts), no external dependencies.

The HX exposes one format: Y16 1280x1024, which is really packed 8-bit data (see frames.py), so we take
the raw bytes and skip any conversion.
"""
import fcntl
import mmap
import os
import select
import struct

_IOC = lambda d, t, nr, size: (d << 30) | (size << 16) | (ord(t) << 8) | nr
_IOW = lambda nr, size: _IOC(1, "V", nr, size)
_IOWR = lambda nr, size: _IOC(3, "V", nr, size)

BUF_TYPE_VIDEO_CAPTURE, MEMORY_MMAP = 1, 1
REQBUF_FMT = "IIIIB3x"            # count type memory capabilities flags reserved[3] -> 20
BUFFER_FMT = "IIIII4xqq16sII Q II I4x"  # 88 bytes on x86_64
BUFFER_FMT = BUFFER_FMT.replace(" ", "")
assert struct.calcsize(REQBUF_FMT) == 20 and struct.calcsize(BUFFER_FMT) == 88

VIDIOC_REQBUFS = _IOWR(8, 20)
VIDIOC_QUERYBUF = _IOWR(9, 88)
VIDIOC_QBUF = _IOWR(15, 88)
VIDIOC_DQBUF = _IOWR(17, 88)
VIDIOC_STREAMON = _IOW(18, 4)
VIDIOC_STREAMOFF = _IOW(19, 4)
VIDIOC_G_CTRL = _IOWR(27, 8)
VIDIOC_S_CTRL = _IOWR(28, 8)
VIDIOC_QUERYCTRL = _IOWR(36, 68)
QUERYCTRL_FMT = "II32siiiiI8x"   # id type name min max step default flags reserved[2] -> 68
assert struct.calcsize(QUERYCTRL_FMT) == 68

# UVC Processing Unit controls as uvcvideo maps them. Exposure is set through PU Brightness when the
# vendor extension unit is not available, and gain through PU Gain.
CID_BRIGHTNESS = 0x00980900
CID_GAIN = 0x00980913


def find_video(vid="3267", pid="5752"):
    import glob
    for p in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            dev = os.path.realpath(p + "/device")
            usb = os.path.dirname(dev)
            if open(usb + "/idVendor").read().strip() == vid and open(usb + "/idProduct").read().strip() == pid \
                    and open(p + "/index").read().strip() == "0":
                return "/dev/" + os.path.basename(p)
        except OSError:
            pass
    return None


class Capture:
    def __init__(self, path=None, nbufs=6):
        self.path = path or find_video()
        if not self.path:
            raise RuntimeError("HX camera not found")
        self.fd = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
        req = bytearray(struct.pack(REQBUF_FMT, nbufs, BUF_TYPE_VIDEO_CAPTURE, MEMORY_MMAP, 0, 0))
        fcntl.ioctl(self.fd, VIDIOC_REQBUFS, req)
        n = struct.unpack(REQBUF_FMT, req)[0]
        self.maps = []
        for i in range(n):
            b = self._buf(i)
            fcntl.ioctl(self.fd, VIDIOC_QUERYBUF, b)
            f = struct.unpack(BUFFER_FMT, b)
            offset, length = f[10] & 0xFFFFFFFF, f[11]
            self.maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset))
            fcntl.ioctl(self.fd, VIDIOC_QBUF, b)
        self.streaming = False

    def _buf(self, i=0):
        return bytearray(struct.pack(BUFFER_FMT, i, BUF_TYPE_VIDEO_CAPTURE, 0, 0, 0, 0, 0, b"", 0, MEMORY_MMAP, 0, 0, 0, 0))

    def start(self):
        fcntl.ioctl(self.fd, VIDIOC_STREAMON, struct.pack("I", BUF_TYPE_VIDEO_CAPTURE))
        self.streaming = True

    def stop(self):
        if self.streaming:
            fcntl.ioctl(self.fd, VIDIOC_STREAMOFF, struct.pack("I", BUF_TYPE_VIDEO_CAPTURE))
            self.streaming = False

    def read(self, timeout=1.0):
        """Return (sequence, timestamp_s, bytes) or None on timeout."""
        if not select.select([self.fd], [], [], timeout)[0]:
            return None
        b = self._buf()
        fcntl.ioctl(self.fd, VIDIOC_DQBUF, b)
        f = struct.unpack(BUFFER_FMT, b)
        idx, used, seq = f[0], f[2], f[8]
        ts = f[5] + f[6] / 1e6
        data = bytes(self.maps[idx][:used])
        fcntl.ioctl(self.fd, VIDIOC_QBUF, b)
        return seq, ts, data

    def query_ctrl(self, cid):
        """-> dict(name, min, max, step, default) or None if the control does not exist."""
        buf = bytearray(struct.pack(QUERYCTRL_FMT, cid, 0, b"", 0, 0, 0, 0, 0))
        try:
            fcntl.ioctl(self.fd, VIDIOC_QUERYCTRL, buf)
        except OSError:
            return None
        _, _, name, lo, hi, step, default, flags = struct.unpack(QUERYCTRL_FMT, buf)
        return {"name": name.split(b"\0")[0].decode(), "min": lo, "max": hi, "step": step, "default": default,
                "flags": flags}

    def get_ctrl(self, cid):
        buf = bytearray(struct.pack("Ii", cid, 0))
        fcntl.ioctl(self.fd, VIDIOC_G_CTRL, buf)
        return struct.unpack("Ii", buf)[1]

    def set_ctrl(self, cid, value):
        fcntl.ioctl(self.fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", cid, int(value))))
        return self.get_ctrl(cid)

    def close(self):
        self.stop()
        for m in self.maps:
            m.close()
        os.close(self.fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
