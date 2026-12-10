# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Phong shading for the live point cloud, so a scan in progress reads as a lit surface instead of a flat blob.

Each point gets a normal from its neighbours in the cloud so far (PCA of the nearest points), turned towards the
scanner that saw it, and a light-blue colour from a fixed key light, a weaker fill and a white highlight. Only points that arrived since the
last redraw are shaded, against a thinned copy of the cloud. The app does this off its UI thread (`light`): on a real
scan the neighbour searches take up to 2 s a redraw.
"""
import numpy as np
from scipy.spatial import cKDTree

KEY = np.array([0.35, -0.45, 0.82])         # GL frame: z up; light from above, a little in front and to the right
KEY /= np.linalg.norm(KEY)
FILL = np.array([-0.6, 0.3, 0.5])
FILL /= np.linalg.norm(FILL)
VIEW = np.array([0.0, -0.6, 0.8])           # roughly where the view starts from
VIEW /= np.linalg.norm(VIEW)
HALF = (KEY + VIEW) / np.linalg.norm(KEY + VIEW)
BASE = np.array([0.55, 0.74, 0.95])         # light blue
SHINE, SPEC = 24, 0.35                      # Phong highlight: exponent and strength (white)
UNLIT = np.r_[BASE * 0.6, 1.0].astype(np.float32)   # a point that has not been lit yet


def normals(P, context, k=20):
    """Unit normals of points P (N,3) from their k nearest neighbours in `context` (M,3, may include P)."""
    P = np.asarray(P, np.float64)
    if len(P) == 0:
        return np.zeros((0, 3))
    context = np.asarray(context, np.float64)
    k = int(min(k, len(context)))
    if k < 3:
        return np.tile([0.0, 0.0, 1.0], (len(P), 1))
    _, idx = cKDTree(context).query(P, k, workers=-1)
    Q = context[idx]
    Q = Q - Q.mean(1, keepdims=True)
    _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    return v[:, :, 0]


def facing(N, towards, P):
    """Normals N turned to face the scanner that saw their points P (`towards`: its position, or one per point)."""
    N = np.asarray(N, np.float64)
    flip = np.einsum("ij,ij->i", N, np.asarray(towards, np.float64) - np.asarray(P, np.float64)) < 0
    return np.where(flip[:, None], -N, N)


def shade(N, towards=None, P=None):
    """RGBA colours (N,4) for unit normals N in GL coordinates. `towards` (scanner position, or one per point) with
    points P flips each normal to face the scanner that saw it, so a surface is lit on the side that was scanned."""
    N = np.asarray(N, np.float64)
    if towards is not None and P is not None:
        N = facing(N, towards, P)
    # nothing goes near black: on the view's dark ground a point in shadow reads as a point gone
    lit = 0.5 + 0.45 * np.clip(N @ KEY, 0, 1) + 0.15 * np.clip(N @ FILL, 0, 1)
    spec = SPEC * np.clip(N @ HALF, 0, 1) ** SHINE
    rgb = np.clip(BASE[None] * lit[:, None] + spec[:, None], 0, 1)
    return np.c_[rgb, np.ones(len(N))].astype(np.float32)


def light(chunks, scanners, context):
    """Colours for several chunks of points at once: [(n_i, 4)]. chunks: [(n_i, 3)] in GL coordinates; scanners: where
    the scanner stood for each; context: a thinned copy of the whole cloud. One neighbour search serves them all."""
    return lit(chunks, scanners, context)[0]


def lit(chunks, scanners, context):
    """As light, and the normals the colours were made from, each facing the scanner that saw its point: the view
    leaves out points whose normal faces away from it. -> ([(n_i, 4) colours], [(n_i, 3) float32 normals])."""
    G = np.vstack(chunks)
    N = normals(G, np.vstack([context, G]))
    cols, norms, a = [], [], 0
    for g, at in zip(chunks, scanners):
        n = facing(N[a:a + len(g)], at, g)
        cols.append(shade(n))
        norms.append(n.astype(np.float32))
        a += len(g)
    return cols, norms
