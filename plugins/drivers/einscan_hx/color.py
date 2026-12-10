# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour for laser scans from a colour pass: colour camera frames posed by the same marker tracking as the scan.

The HX's colour camera ("tex" in calib/cameras.json) sits beside the left mono camera. Its raw frames are Bayer GB and
stored upside down. A colour frame has no marker pose of its own (3 mono : 1 colour), so its pose is interpolated
between the tracked mono frames on either side. Each point gets the average colour of the frames that see it. With the
vendor's ParaDark/ParaCCM files in the calibration folder, dark-frame subtraction and a colour-correction matrix (CCM)
replace the grey-world fallback.
"""
import os
import struct
from dataclasses import dataclass, field

import cv2
import numpy as np

from .ccf import load_camera, stereo

SIZE = (1280, 1024)


def load_para_dark(path):
    """Load a ParaDark_* vendor file: the dark-current frame, taken with the sensor covered.

    Returns a float32 array of shape (H, W), the per-pixel dark current of the colour sensor, in sensor orientation.
    Format: H×W uint16 LE values, single channel, row-major, the size of the colour sensor (1280×1024).
    Raises FileNotFoundError if *path* does not exist, ValueError if the file is not that size.
    """
    raw = open(path, "rb").read()
    n = len(raw) // 2
    h, w = SIZE[1], SIZE[0]
    if n != h * w:
        raise ValueError(f"ParaDark size mismatch: {n} uint16 values for {h}×{w} sensor ({path})")
    return np.frombuffer(raw, dtype="<u2").reshape(h, w).astype(np.float32)


def load_para_ccm(path):
    """Load a ParaCCM_* vendor file.

    Returns a float64 (3, 3) colour-correction matrix, rows in demosaiced RGB order (output = CCM @ input).
    Format: 9 float64 LE values, row-major.
    Raises FileNotFoundError if *path* does not exist, ValueError if the file is too short.
    """
    raw = open(path, "rb").read()
    if len(raw) < 9 * 8:
        raise ValueError(f"ParaCCM too short ({len(raw)} bytes, expected ≥72): {path}")
    return np.array(struct.unpack_from("<9d", raw, 0), dtype=np.float64).reshape(3, 3)


@dataclass
class ColorCamera:
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray           # left mono camera -> colour camera: x_color = R x_left + t (calibration units, mm)
    t: np.ndarray
    dark: np.ndarray = field(default=None, repr=False)   # (H, W) float32 dark frame, or None
    ccm: np.ndarray = field(default=None, repr=False)    # (3, 3) float64 CCM, or None

    @classmethod
    def from_calib(cls, folder):
        left, tex = load_camera(folder, "left"), load_camera(folder, "tex")
        R, t = stereo(left, tex)
        dark = _try_load(folder, "ParaDark_", load_para_dark)
        ccm = _try_load(folder, "ParaCCM_", load_para_ccm)
        return cls(tex.K, tex.dist, R, t, dark=dark, ccm=ccm)


def _try_load(folder, prefix, loader):
    """Return the loaded calibration object for the first file matching *prefix* in *folder*, or None."""
    try:
        entries = os.listdir(folder)
    except OSError:
        return None
    for name in sorted(entries):
        if name.startswith(prefix):
            try:
                return loader(os.path.join(folder, name))
            except Exception:
                pass
    return None


def demosaic(bayer, dark=None):
    """Raw colour frame (Bayer GB, upside down) -> RGB uint8, upright.

    If *dark* is a (H, W) float array it is subtracted from the raw Bayer values (clipped to ≥0) before
    demosaicing.  *dark* must be in sensor orientation (upside down, pre-flip), matching the raw frame.
    """
    b = np.asarray(bayer, np.float32) if dark is not None else np.asarray(bayer, np.uint8)
    if dark is not None:
        b = np.clip(b - dark, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(b, cv2.COLOR_BayerGB2RGB)[::-1, ::-1])


def _slerp(Ra, Rb, s):
    from scipy.spatial.transform import Rotation, Slerp
    return Slerp([0.0, 1.0], Rotation.from_matrix([Ra, Rb]))(s).as_matrix()


def pose_at(poses, frame_id, max_gap=8):
    """Interpolated (R, t) at frame_id from {mono frame id: (R, t)} (world = R x_left + t), or None when the nearest
    tracked frames on either side are missing or more than max_gap frames apart."""
    before = [k for k in poses if k < frame_id]
    after = [k for k in poses if k > frame_id]
    if not before or not after:
        return None
    a, b = max(before), min(after)
    if b - a > max_gap:
        return None
    (Ra, ta), (Rb, tb) = poses[a], poses[b]
    s = (frame_id - a) / (b - a)
    return _slerp(np.asarray(Ra, float), np.asarray(Rb, float), s), np.asarray(ta, float) + s * (np.asarray(tb, float) - np.asarray(ta, float))


def project(P, R, t, cam, scale=1.0):
    """World points -> (pixel uv Nx2, depth N) in the colour camera. `scale` is the factor applied to scan geometry
    after triangulation (scandalous.scanning.scan.SCALE); the calibration itself is in unscaled units."""
    X = ((np.asarray(P, float) - t) @ R) / scale @ cam.R.T + cam.t
    z = X[:, 2]
    uv = np.full((len(X), 2), -1.0)
    front = z > 1.0
    if front.any():
        u, _ = cv2.projectPoints(X[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)
        uv[front] = u.reshape(-1, 2)
    return uv, z


def apply_ccm(rgb_float, ccm):
    """Apply a (3, 3) colour-correction matrix to an Nx3 float array and return the result (a new array).

    The CCM is applied in linear space (output = CCM @ input per row).  Values are clipped to [0, 255].
    """
    return np.clip(rgb_float @ ccm.T, 0, 255)


def color_points(P, frames, poses, cam, scale=1.0, max_frames=60, cell=4, depth_tol=3.0, balance=True):
    """Per-point RGB (uint8 Nx3) and a mask of points that some colour frame saw.

    frames: list of (frame_id, raw Bayer frame); poses: {mono frame id: (R, t)}. Uses at most `max_frames` frames,
    evenly spread. Visibility: a point counts for a frame only if it lies within `depth_tol` mm of the nearest point
    in its `cell`-pixel block of that frame.

    cam.dark, when set, is subtracted from every frame; cam.ccm, when set, corrects the colours. Without a CCM,
    `balance` applies grey-world balance."""
    P = np.asarray(P, float)
    acc = np.zeros((len(P), 3)); cnt = np.zeros(len(P))
    if len(frames) > max_frames:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames).astype(int)]
    gw, gh = SIZE[0] // cell, SIZE[1] // cell
    dark = getattr(cam, "dark", None)
    ccm = getattr(cam, "ccm", None)
    for fid, raw in frames:
        pose = pose_at(poses, fid)
        if pose is None:
            continue
        uv, z = project(P, *pose, cam, scale)
        ok = (z > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] <= SIZE[0] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= SIZE[1] - 1)
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        cx = (uv[idx, 0] // cell).astype(int); cy = (uv[idx, 1] // cell).astype(int)
        key = cy * gw + cx
        near = np.full(gw * gh, np.inf)
        np.minimum.at(near, key, z[idx])
        vis = idx[z[idx] <= near[key] + depth_tol]
        img = demosaic(raw, dark).astype(float)
        u = np.clip(np.rint(uv[vis, 0]).astype(int), 0, SIZE[0] - 1)
        v = np.clip(np.rint(uv[vis, 1]).astype(int), 0, SIZE[1] - 1)
        acc[vis] += img[v, u]; cnt[vis] += 1
    seen = cnt > 0
    rgb = np.zeros((len(P), 3))
    rgb[seen] = acc[seen] / cnt[seen, None]
    if ccm is not None and seen.sum() > 0:
        rgb[seen] = apply_ccm(rgb[seen], ccm)
        hi = np.percentile(rgb[seen], 99)
        rgb[seen] *= 235.0 / max(hi, 1e-6)                          # use the full range
    elif balance and seen.sum() > 10:
        m = rgb[seen].mean(0)
        rgb[seen] *= m.mean() / np.maximum(m, 1e-6)                 # grey world fallback
        hi = np.percentile(rgb[seen], 99)
        rgb[seen] *= 235.0 / max(hi, 1e-6)                          # use the full range
    return np.clip(rgb, 0, 255).astype(np.uint8), seen


def vertex_colors(V, P, rgb, seen, k=4):
    """Mesh vertex colours from the nearest coloured points (all mid grey when no point was seen)."""
    from scipy.spatial import cKDTree
    out = np.full((len(V), 3), 128, np.uint8)
    if seen.sum() == 0:
        return out
    tree = cKDTree(np.asarray(P, float)[seen])
    d, i = tree.query(np.asarray(V, float), k=min(k, int(seen.sum())))
    if i.ndim == 1:
        i = i[:, None]
    out[:] = np.rint(rgb[seen][i].astype(float).mean(1)).astype(np.uint8)
    return out
