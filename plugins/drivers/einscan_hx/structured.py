# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Speckle structured-light reconstruction (the HX's LED/projector scan mode) for one stereo frame pair.

The projector throws one fixed random speckle pattern, with no stripe or
phase sequence to decode, so depth comes from stereo matching of the texture between the two mono cameras: both images
are rectified as on the laser path, a coarse disparity comes from semi-global matching at reduced resolution, and ZNCC
on a grid of sample pixels at full resolution refines it to sub-pixel. `SpeckleReconstructor` is a drop-in for
`LaserReconstructor`: same input, points in the left camera frame (mm).
"""
import time

import cv2
import numpy as np

from . import paths
from .ccf import load_camera
from .frames import stereo_left_right
from .laser import SIZE, StereoRig


class SpeckleReconstructor:
    """mono frame (slot A, slot B) -> (points Nx3 mm in the left camera frame, info).

    zmin, zmax  working depth band (mm); bounds the disparity search
    step        sample grid spacing in full-resolution rectified pixels (about 0.35 mm per pixel at 460 mm)
    scale       resolution of the coarse semi-global pass
    win         ZNCC window (pixels, odd) for the sub-pixel refinement
    search      integer disparities tried either side of the coarse one
    min_ncc     weakest accepted correlation peak
    min_std     least grey-level spread in the window (texture; the vendor's gradThread)
    margin      the peak must beat the best correlation outside +-2 px by this much (uniqueness)
    iters       Gauss-Newton steps of the tilted-window refinement (0 = parabola only)
    """

    def __init__(self, calib=paths.CALIB, zmin=330.0, zmax=650.0, step=4, scale=0.5, win=9, search=3,
                 min_ncc=0.6, min_std=6.0, margin=0.05, sgbm_block=5, iters=4):
        self.rig = StereoRig(load_camera(calib, "left"), load_camera(calib, "right"), zmin=zmin, zmax=zmax)
        self.step, self.scale, self.win, self.search = int(step), float(scale), int(win) | 1, int(search)
        self.min_ncc, self.min_std, self.margin, self.iters = min_ncc, min_std, margin, int(iters)
        rig = self.rig
        self.maps = [cv2.initUndistortRectifyMap(c.K, c.dist, R, P, SIZE, cv2.CV_32FC1)
                     for c, R, P in ((rig.L, rig.R1, rig.P1), (rig.R, rig.R2, rig.P2))]
        d = sorted(self.disparity(np.array([zmin, zmax])))
        self.dmin, self.dmax = d[0] - 2.0, d[1] + 2.0
        lo = int(np.floor(self.dmin * self.scale))
        n = int(np.ceil((self.dmax - self.dmin) * self.scale / 16.0)) * 16
        b = int(sgbm_block) | 1
        self.sgbm = cv2.StereoSGBM_create(minDisparity=lo, numDisparities=n, blockSize=b, P1=8 * b * b,
                                          P2=32 * b * b, disp12MaxDiff=1, uniquenessRatio=10,
                                          speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def disparity(self, z):
        """Rectified disparity (x_left - x_right, px) of depth z (mm)."""
        q = self.rig.Q
        return (q[2, 3] / np.asarray(z, float) - q[3, 3]) / q[3, 2]

    def rectify(self, left, right):
        return [cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR, borderValue=0)
                for img, (mx, my) in zip((left, right), self.maps)]

    def coarse(self, L, R):
        """Semi-global disparity at `scale`, in full-resolution pixels (NaN where it has none)."""
        s = self.scale
        if s != 1.0:
            size = (int(round(SIZE[0] * s)), int(round(SIZE[1] * s)))
            L, R = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in (L, R))
        D = self.sgbm.compute(L, R).astype(np.float32) / 16.0
        D[D < self.sgbm.getMinDisparity()] = np.nan
        return D / s

    def __call__(self, mono):
        t0 = time.time()
        left, right = stereo_left_right(mono)
        L, R = self.rectify(left, right)
        D = self.coarse(L, R)
        h = self.win // 2
        s = self.scale
        gy, gx = np.mgrid[h:SIZE[1] - h:self.step, h:SIZE[0] - h:self.step]
        ys, xs = gy.ravel(), gx.ravel()
        cy = np.minimum((ys * s).astype(int), D.shape[0] - 1)
        cx = np.minimum((xs * s).astype(int), D.shape[1] - 1)
        d0 = D[cy, cx]
        ok = np.isfinite(d0)
        info = {"samples": int(len(xs)), "coarse": int(ok.sum())}
        disp, ncc = np.full(len(xs), np.nan), np.full(len(xs), np.nan)
        disp[ok], ncc[ok] = self.refine(L, R, xs[ok], ys[ok], d0[ok])
        if self.iters:
            G = disp.reshape(gy.shape)
            sx, sy = (_slope(G, ax).ravel() / self.step for ax in (1, 0))
            ok = np.isfinite(disp)
            disp[ok], ncc[ok] = self.tilted(L, R, xs[ok], ys[ok], disp[ok], sx[ok], sy[ok])
        z = self.rig.depth(np.where(np.isfinite(disp), disp, 0.0))
        disp[~((z > self.rig.zmin) & (z < self.rig.zmax))] = np.nan
        ok = self.smooth(disp.reshape(gy.shape)).ravel()
        P = self.rig.to3d(xs[ok].astype(float), ys[ok].astype(float), disp[ok])
        info.update(points=int(len(P)), ncc=float(np.median(ncc[ok])) if ok.any() else float("nan"),
                    speckle_ms=(time.time() - t0) * 1000)
        return P, info

    def tilted(self, L, R, xs, ys, d, sx, sy):
        """Gauss-Newton refinement of (disparity, d disparity/dx, d disparity/dy) per sample, the window warped to
        follow a tilted surface, on zero-mean unit-variance windows (gain and offset free, like ZNCC). Parabola
        peaks lock to whole pixels, and a fixed window on a face turned 45 degrees spans ~3 px of disparity; both
        tripled the noise on a scan of dice. -> (disparity, NaN where it diverged; final correlation)."""
        n = len(xs)
        if n == 0:
            return np.zeros(0), np.zeros(0)
        h = self.win // 2
        o = np.arange(-h, h + 1, dtype=np.float32)
        v, u = [g.ravel() for g in np.meshgrid(o, o, indexing="ij")]
        Lf, Rf = L.astype(np.float32), R.astype(np.float32)
        RG = cv2.merge([Rf, cv2.Sobel(Rf, cv2.CV_32F, 1, 0, ksize=1) / 2])     # image and its x gradient
        a = Lf[ys[:, None] + v.astype(int)[None], xs[:, None] + u.astype(int)[None]]
        a = a - a.mean(1, keepdims=True)
        a /= np.maximum(np.sqrt((a * a).mean(1, keepdims=True)), 1e-6)
        p = np.stack([np.asarray(d, np.float32), sx.astype(np.float32), sy.astype(np.float32)], 1)
        yy = (ys[:, None] + v[None]).astype(np.float32)
        good = np.ones(n, bool)
        for _ in range(self.iters + 1):
            xr = xs[:, None] + u[None] - (p[:, :1] + p[:, 1:2] * u[None] + p[:, 2:3] * v[None])
            inside = (xr.min(1) >= 0) & (xr.max(1) < SIZE[0] - 1)
            good &= inside
            xr = np.clip(np.nan_to_num(xr), 0, SIZE[0] - 1.001)
            b, gb = _sample(RG, xr, yy)
            b = b - b.mean(1, keepdims=True)
            sb = np.maximum(np.sqrt((b * b).mean(1, keepdims=True)), 1e-6)
            b /= sb
            good &= sb[:, 0] >= self.min_std              # a flat (saturated) window: 1/sb makes the system singular
            c = (a * b).mean(1)
            if _ == self.iters:
                break
            g = -gb / sb                                   # d b_normalised / d disparity at each pixel
            J = np.stack([g, g * u[None], g * v[None]], 2)
            J -= J.mean(1, keepdims=True)
            r = a - b
            H = np.einsum("nki,nkj->nij", J, J) + 1e-3 * np.eye(3, dtype=np.float32)
            rhs = np.einsum("nki,nk->ni", J, r)
            good &= np.isfinite(H).all((1, 2)) & np.isfinite(rhs).all(1)
            H[~good], rhs[~good] = np.eye(3, dtype=np.float32), 0.0     # frozen: a diverged sample must not stop the frame
            step = np.linalg.solve(H, rhs[..., None])[..., 0]
            step[:, 0] = np.clip(step[:, 0], -0.5, 0.5)
            p += step
            p[:, 1:] = np.clip(p[:, 1:], -2.0, 2.0)
        good &= np.isfinite(p[:, 0]) & np.isfinite(c) & (np.abs(p[:, 0] - d) < 1.0)
        return np.where(good, p[:, 0], np.nan), c

    def smooth(self, G, tol=1.0, need=3):
        """Keep mask on the sample grid: the sample lies on a line through its neighbours in at least `need` of 12
        predictions (4 directions centred, 8 one-sided), within `tol` px. A surface is a patch of samples, tilted or
        not (a face turned 45 degrees changes disparity by a pixel or more from one sample to the next, measured
        on a scan of dice); a chance match stands alone."""
        H, W = G.shape
        pad = np.pad(G, 2, constant_values=np.nan)

        def at(dy, dx):
            return pad[2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
        agree = np.zeros(G.shape, int)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            agree += np.abs(G - (at(dy, dx) + at(-dy, -dx)) / 2) < tol
            for s in (1, -1):
                agree += np.abs(G - (2 * at(s * dy, s * dx) - at(2 * s * dy, 2 * s * dx))) < tol
        return np.isfinite(G) & (agree >= need)

    def refine(self, L, R, xs, ys, d0):
        """Full-resolution ZNCC around the coarse disparity -> (sub-pixel disparity or NaN, peak correlation)."""
        h, k = self.win // 2, self.search
        n = len(xs)
        if n == 0:
            return np.zeros(0), np.zeros(0)
        o = np.arange(-h, h + 1)
        Lf, Rf = L.astype(np.float32), R.astype(np.float32)
        rows = ys[:, None, None] + o[None, :, None]
        a = Lf[rows, xs[:, None, None] + o[None, None, :]].reshape(n, -1)
        sat = (a >= 250).mean(1)
        a = a - a.mean(1, keepdims=True)
        sa = np.sqrt((a * a).mean(1))
        base = np.rint(d0).astype(int)
        shifts = np.arange(-k, k + 1)
        C = np.full((n, len(shifts)), -1.0, np.float32)
        for j, dk in enumerate(shifts):
            xr = xs - (base + dk)                       # x_right = x_left - disparity
            inside = (xr >= h) & (xr < SIZE[0] - h)
            b = Rf[rows, np.clip(xr, h, SIZE[0] - h - 1)[:, None, None] + o[None, None, :]].reshape(n, -1)
            b = b - b.mean(1, keepdims=True)
            sb = np.sqrt((b * b).mean(1))
            c = (a * b).mean(1) / np.maximum(sa * sb, 1e-6)
            C[:, j] = np.where(inside & (sb >= self.min_std), c, -1.0)
        j = C.argmax(1)
        best = C[np.arange(n), j]
        interior = (j > 0) & (j < len(shifts) - 1)
        jj = np.clip(j, 1, len(shifts) - 2)
        cm, c0, cp = C[np.arange(n), jj - 1], C[np.arange(n), jj], C[np.arange(n), jj + 1]
        den = cm - 2 * c0 + cp
        frac = np.where(den < -1e-6, 0.5 * (cm - cp) / np.where(den < -1e-6, den, -1), 0.0)
        far = np.abs(shifts[None, :] - shifts[j][:, None]) > 2
        rival = np.where(far, C, -1.0).max(1)
        good = (interior & (best >= self.min_ncc) & (sa >= self.min_std) & (sat < 0.2)
                & (best - rival >= self.margin) & (np.abs(frac) <= 0.5))
        disp = np.where(good, base + shifts[j] + frac, np.nan)
        return disp, best


def _slope(G, axis):
    """Per-cell slope of a grid with gaps along `axis`: central where both neighbours exist, else one-sided, else 0.
    (NaN neighbours read as 0 would give slopes of +-30 px/px at the edge of every patch and bias a flat board by
    0.5 mm.)"""
    pad = np.pad(G, [(1, 1) if a == axis else (0, 0) for a in range(2)], constant_values=np.nan)
    sl = [slice(None)] * 2
    sl[axis] = slice(2, None); nxt = pad[tuple(sl)]
    sl[axis] = slice(None, -2); prv = pad[tuple(sl)]
    out = np.where(np.isfinite(nxt) & np.isfinite(prv), (nxt - prv) / 2,
                   np.where(np.isfinite(nxt), nxt - G, np.where(np.isfinite(prv), G - prv, 0.0)))
    return np.nan_to_num(out)


def _sample(img2, x, y, rows=30_000):
    """Bilinear samples of a 2-channel float image at (x, y) arrays of shape (n, k) -> two (n, k) arrays.
    cv2.remap, in chunks of rows (its maps are limited to 32767 rows)."""
    out = np.empty(x.shape + (2,), np.float32)
    for a in range(0, len(x), rows):
        out[a:a + rows] = cv2.remap(img2, x[a:a + rows].astype(np.float32), y[a:a + rows].astype(np.float32),
                                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out[..., 0], out[..., 1]
