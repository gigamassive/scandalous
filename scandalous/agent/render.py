# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Software rendering of scans and meshes to PNG, so an agent can look at a shape. numpy only, no OpenGL or display.

Orthographic views. Meshes are drawn by sampling each triangle densely enough to cover its pixels and keeping the nearest
sample per pixel (a z-buffer), lit by the face normal. Scans are drawn as points shaded by depth.
"""
import io

import numpy as np

# view name -> (direction the camera looks along, image up)
VIEWS = {
    "top": ((0, 0, -1), (0, 1, 0)),
    "bottom": ((0, 0, 1), (0, 1, 0)),
    "front": ((0, 1, 0), (0, 0, 1)),
    "back": ((0, -1, 0), (0, 0, 1)),
    "side": ((-1, 0, 0), (0, 0, 1)),
    "iso": ((-1, 1, -1), (0, 0, 1)),
}
MAX_SAMPLES = 6_000_000
BACKGROUND = 245


def camera(view):
    d, up = (np.asarray(v, float) for v in VIEWS[view])
    d /= np.linalg.norm(d)
    right = np.cross(d, up); right /= np.linalg.norm(right)
    up = np.cross(right, d)
    return np.stack([right, up, d])          # rows: image x, image y, depth (away from the camera)


def _project(X, R, lo, scale, size):
    Y = X @ R.T
    px = (Y[:, 0] - lo[0]) * scale + size * 0.05
    py = size - 1 - ((Y[:, 1] - lo[1]) * scale + size * 0.05)
    return px, py, Y[:, 2]


def _splat(px, py, depth, shade, size, radius=0):
    img = np.full((size, size), BACKGROUND, np.uint8)
    ix, iy = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
    if radius:
        offs = [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)]
        ix = np.concatenate([ix + dx for dx, _ in offs]); iy = np.concatenate([iy + dy for _, dy in offs])
        depth, shade = np.tile(depth, len(offs)), np.tile(shade, len(offs))
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    pix = iy[ok] * size + ix[ok]
    order = np.lexsort((depth[ok], pix))              # by pixel, nearest first
    pix, first = np.unique(pix[order], return_index=True)
    img.ravel()[pix] = shade[ok][order][first]
    return img


def _fit(X, R, size):
    Y = X @ R.T
    lo, hi = Y[:, :2].min(0), Y[:, :2].max(0)
    scale = size * 0.9 / max(float((hi - lo).max()), 1e-6)
    lo = lo - ((size * 0.9 / scale) - (hi - lo)) / 2          # centre the shape
    return lo, scale


def render_mesh(V, F, view, size=512):
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    R = camera(view)
    lo, scale = _fit(V, R, size)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-12)[:, None]
    light = -R[2] + 0.4 * R[1] - 0.3 * R[0]
    light /= np.linalg.norm(light)
    lit = np.abs(n @ light)                                  # two-sided, so open scans read too
    shade_f = (40 + 200 * lit).astype(np.uint8)
    # samples per triangle edge, from its longest projected edge in pixels
    P2 = (tri @ R[:2].T) * scale
    edge = np.max(np.linalg.norm(P2 - np.roll(P2, 1, axis=1), axis=2), axis=1)
    m = np.clip(np.ceil(edge * 2) + 1, 1, 400).astype(np.int64)
    while ((m + 1) * (m + 2) // 2).sum() > MAX_SAMPLES and m.max() > 1:
        m = np.maximum(1, m // 2)
    xs, ys, zs, ss = [], [], [], []
    for k in np.unique(m):
        sel = np.nonzero(m == k)[0]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        a, b = i[keep] / k, j[keep] / k
        w = np.stack([1 - a - b, a, b], 1)                  # barycentric weights
        S = np.einsum("sk,tkd->tsd", w, tri[sel]).reshape(-1, 3)
        px, py, d = _project(S, R, lo, scale, size)
        xs.append(px); ys.append(py); zs.append(d); ss.append(np.repeat(shade_f[sel], len(w)))
    return _splat(np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(ss), size)


def render_points(P, view, size=512):
    P = np.asarray(P, float)
    if len(P) > 400_000:
        P = P[np.random.default_rng(0).choice(len(P), 400_000, replace=False)]
    R = camera(view)
    lo, scale = _fit(P, R, size)
    px, py, d = _project(P, R, lo, scale, size)
    span = max(float(np.ptp(d)), 1e-6)
    shade = (40 + 180 * (d - d.min()) / span).astype(np.uint8)      # near = dark
    return _splat(px, py, d, shade, size, radius=1)


def png(img):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img, "L").save(buf, "PNG")
    return buf.getvalue()


def render_pair(fixed_pts, moving_pts, view, size=512):
    """Render two overlaid point clouds to an RGB PNG: fixed in grey, moving tinted orange.

    Both clouds share the same camera fit so their scale and position are directly comparable.
    Returns PNG bytes.
    """
    from PIL import Image

    fixed_pts = np.asarray(fixed_pts, float)
    moving_pts = np.asarray(moving_pts, float)
    rng = np.random.default_rng(0)
    if len(fixed_pts) > 300_000:
        fixed_pts = fixed_pts[rng.choice(len(fixed_pts), 300_000, replace=False)]
    if len(moving_pts) > 300_000:
        moving_pts = moving_pts[rng.choice(len(moving_pts), 300_000, replace=False)]

    all_pts = np.vstack([p for p in (fixed_pts, moving_pts) if len(p)])
    if len(all_pts) == 0:
        img_arr = np.full((size, size, 3), BACKGROUND, np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img_arr, "RGB").save(buf, "PNG")
        return buf.getvalue()

    R = camera(view)
    lo, scale = _fit(all_pts, R, size)

    img_r = np.full((size, size), BACKGROUND, np.uint8)
    img_g = np.full((size, size), BACKGROUND, np.uint8)
    img_b = np.full((size, size), BACKGROUND, np.uint8)
    z_buf = np.full(size * size, np.inf)

    def _splat_color(pts, r_fn, g_fn, b_fn):
        if len(pts) == 0:
            return
        px, py, d = _project(pts, R, lo, scale, size)
        span = max(float(np.ptp(d)), 1e-6)
        shade = 40 + 180 * (d - d.min()) / span
        ix, iy = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
        offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        iix = np.concatenate([ix + dx for dx, _ in offsets])
        iiy = np.concatenate([iy + dy for _, dy in offsets])
        dd = np.tile(d, len(offsets))
        ss = np.tile(shade, len(offsets))
        ok = (iix >= 0) & (iix < size) & (iiy >= 0) & (iiy < size)
        pix = iiy[ok] * size + iix[ok]
        dd_ok, ss_ok = dd[ok], ss[ok]
        order = np.lexsort((dd_ok, pix))
        pix_s, first = np.unique(pix[order], return_index=True)
        dep_s = dd_ok[order][first]
        shade_s = ss_ok[order][first]
        update = dep_s < z_buf[pix_s]
        pix_w = pix_s[update]
        z_buf[pix_w] = dep_s[update]
        sv = shade_s[update]
        img_r.ravel()[pix_w] = np.clip(r_fn(sv), 0, 255).astype(np.uint8)
        img_g.ravel()[pix_w] = np.clip(g_fn(sv), 0, 255).astype(np.uint8)
        img_b.ravel()[pix_w] = np.clip(b_fn(sv), 0, 255).astype(np.uint8)

    # fixed: grey
    _splat_color(fixed_pts, lambda s: s, lambda s: s, lambda s: s)
    # moving: orange tint (full red channel, ~55% green, ~15% blue)
    _splat_color(moving_pts, lambda s: s, lambda s: s * 0.55, lambda s: s * 0.15)

    rgb = np.stack([img_r, img_g, img_b], axis=2)
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, "PNG")
    return buf.getvalue()


# Distinct colours for up to ~20 regions; wraps for more.
_REGION_PALETTE = [
    (220, 50, 50), (50, 180, 50), (60, 100, 220), (200, 160, 30),
    (160, 50, 200), (30, 180, 180), (220, 100, 30), (100, 220, 100),
    (180, 80, 130), (80, 130, 220), (200, 200, 60), (60, 200, 160),
    (220, 130, 180), (130, 60, 60), (60, 130, 60), (60, 60, 130),
    (160, 160, 90), (90, 160, 160), (160, 90, 160), (120, 120, 120),
]


def render_regions(scan, labels, views=None, size=512):
    """Render a segmented scan with its regions coloured and numbered -> {view name: PNG bytes (RGB)}.

    `scan` is an (N,3) array or a dict with 'points'; `labels` is (N,) int32, 0 = unlabelled/background. `views` is
    a list of view names (default top, front, side, iso) and `size` the image side in pixels.
    """
    from PIL import Image, ImageDraw

    if isinstance(scan, dict):
        P = np.asarray(scan["points"], float)
    else:
        P = np.asarray(scan, float)
    labels = np.asarray(labels, np.int32)

    if views is None:
        views = ["top", "front", "side", "iso"]

    result = {}
    for view in views:
        R = camera(view)
        lo, scale = _fit(P, R, size)
        px_all, py_all, d_all = _project(P, R, lo, scale, size)

        # Build RGB image; background = light grey
        img_r = np.full((size, size), BACKGROUND, np.uint8)
        img_g = np.full((size, size), BACKGROUND, np.uint8)
        img_b = np.full((size, size), BACKGROUND, np.uint8)
        z_buf = np.full(size * size, np.inf)

        unique_labels = np.unique(labels)
        for lbl in unique_labels:
            mask = labels == lbl
            if lbl == 0:
                colour = (160, 160, 160)   # grey for unlabelled
            else:
                colour = _REGION_PALETTE[(lbl - 1) % len(_REGION_PALETTE)]

            px_l = px_all[mask]
            py_l = py_all[mask]
            d_l = d_all[mask]

            ix = np.round(px_l).astype(np.int64)
            iy = np.round(py_l).astype(np.int64)
            # splat with radius=1 (5-point cross)
            offsets = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
            iix = np.concatenate([ix + dx for dx, _ in offsets])
            iiy = np.concatenate([iy + dy for _, dy in offsets])
            dd = np.tile(d_l, len(offsets))
            ok = (iix >= 0) & (iix < size) & (iiy >= 0) & (iiy < size)
            pix = iiy[ok] * size + iix[ok]
            dd_ok = dd[ok]
            order = np.lexsort((dd_ok, pix))
            pix_s, first = np.unique(pix[order], return_index=True)
            dep_s = dd_ok[order][first]
            # only write if closer than existing z_buf
            update = dep_s < z_buf[pix_s]
            pix_w = pix_s[update]
            z_buf[pix_w] = dep_s[update]
            img_r.ravel()[pix_w] = colour[0]
            img_g.ravel()[pix_w] = colour[1]
            img_b.ravel()[pix_w] = colour[2]

        rgb = np.stack([img_r, img_g, img_b], axis=2)
        pil_img = Image.fromarray(rgb, "RGB")
        draw = ImageDraw.Draw(pil_img)

        # Draw label numbers at each region's visible centroid
        for lbl in unique_labels:
            if lbl == 0:
                continue
            mask = labels == lbl
            pts_lbl = P[mask]
            if len(pts_lbl) == 0:
                continue
            centroid = pts_lbl.mean(0)
            px_c, py_c, _ = _project(centroid[None], R, lo, scale, size)
            cx, cy = int(round(float(px_c[0]))), int(round(float(py_c[0])))
            # clamp to image
            cx = max(4, min(size - 4, cx))
            cy = max(4, min(size - 4, cy))
            colour = _REGION_PALETTE[(lbl - 1) % len(_REGION_PALETTE)]
            # dark outline then white text
            draw.text((cx - 1, cy - 1), str(lbl), fill=(0, 0, 0))
            draw.text((cx + 1, cy - 1), str(lbl), fill=(0, 0, 0))
            draw.text((cx - 1, cy + 1), str(lbl), fill=(0, 0, 0))
            draw.text((cx + 1, cy + 1), str(lbl), fill=(0, 0, 0))
            draw.text((cx, cy), str(lbl), fill=(255, 255, 255))

        buf = io.BytesIO()
        pil_img.save(buf, "PNG")
        result[view] = buf.getvalue()

    return result
