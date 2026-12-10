# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scanner-independent point-cloud cleanup, used by every driver's reconstructor.

These helpers take a fused point cloud and its per-point frame ids and decide which points to keep or how to refine
the per-frame poses. They know nothing about a particular scanner: no calibration, no HID, no laser planes. The
EinScan HX driver uses them to clean the laser points it reconstructs, and the app's scan session
(scandalous.scanning.scan) uses them to clean any driver's output. They depend only on numpy and scipy.
"""
import os

import numpy as np

def remove_outliers(P, radius=2.0, min_neighbors=6, return_mask=False):
    """Drop points with fewer than `min_neighbors` others within `radius` mm (or return the keep mask)."""
    from scipy.spatial import cKDTree
    if len(P) == 0:
        return np.zeros(0, bool) if return_mask else P
    keep = cKDTree(P).query_ball_point(P, radius, return_length=True, workers=-1) > min_neighbors
    return keep if return_mask else P[keep]


def multi_frame_support(P, frame_ids, radius=1.5, k=64, min_frames=3, min_gap=20):
    """Keep mask: points that at least `min_frames` OTHER frames also hit within `radius` mm.

    A mispaired laser line exists in one frame only, while a real surface is crossed by lines from many frames during a
    handheld sweep, so cross-frame support separates the two without any geometric assumption. A slow-moving scanner
    can repeat the same mispair for a few consecutive frames, so supporting frames must be >= `min_gap` frames away.
    """
    from scipy.spatial import cKDTree
    if len(P) == 0:
        return np.zeros(0, bool)
    tree = cKDTree(P)
    keep = np.zeros(len(P), bool)
    for a in range(0, len(P), 200_000):
        _, idx = tree.query(P[a:a + 200_000], k, distance_upper_bound=radius, workers=-1)
        valid = idx < len(P)
        f = np.where(valid, frame_ids[np.minimum(idx, len(P) - 1)], -1)
        own = frame_ids[a:a + 200_000][:, None]
        f = np.where(np.abs(f - own) < min_gap, -1, f)
        f.sort(1)
        distinct = ((np.diff(f, axis=1) != 0) & (f[:, 1:] >= 0)).sum(1) + (f[:, 0] >= 0)
        keep[a:a + 200_000] = distinct >= min_frames
    return keep


def bad_pose_frames(origins, frame_ids, max_mm=25.0, window=11, max_gap=5):
    """Frame ids whose scanner position is more than `max_mm` off the local average path: a hand cannot jump like that, so
    the marker pose is wrong and its laser lines would land in the wrong place. Pauses split the path into separate runs."""
    u, first = np.unique(frame_ids, return_index=True)
    o = np.asarray(origins, float)[first]
    bad = []
    for run in np.split(np.arange(len(u)), np.nonzero(np.diff(u) > max_gap)[0] + 1):
        if len(run) < window:
            continue
        pad = np.pad(o[run], ((window // 2, window // 2), (0, 0)), mode="edge")
        path = np.stack([np.convolve(pad[:, a], np.ones(window) / window, "valid") for a in range(3)], 1)
        bad.append(u[run][np.linalg.norm(o[run] - path, axis=1) > max_mm])
    return np.concatenate(bad) if bad else np.zeros(0, u.dtype)


def surface_consensus(P, frame_ids, radius=2.5, k=40, min_gap=20, tol=0.6, min_support=10):
    """Keep mask: points lying within `tol` mm of the local surface formed by frames at least `min_gap` frames away.

    Mispaired line fragments and lines from a slightly wrong pose pass the multi-frame test when they cross a real
    surface; they still sit off the surface that the other passes agree on.
    """
    P = np.asarray(P, float)
    if len(P) == 0:
        return np.zeros(0, bool)
    c, normal, support, _ = _other_frames_surface(P, frame_ids, radius, k, min_gap)
    return (support >= min_support) & (np.abs(np.einsum("ij,ij->i", P - c, normal)) < tol)


def _other_frames_surface(P, frame_ids, radius=2.5, k=40, min_gap=20):
    """For every point, the local plane through nearby points of frames at least `min_gap` frames away:
    -> (centroid, unit normal, number of supporting points, flat: the neighbourhood really is a plane)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    frame_ids = np.asarray(frame_ids, np.int64)
    C, N = np.zeros_like(P), np.zeros_like(P)
    support, flat = np.zeros(len(P), np.int64), np.zeros(len(P), bool)

    def piece(a):                       # each piece writes its own rows; numpy lets the pieces run side by side
        b = a + 50_000
        d, idx = tree.query(P[a:b], k, distance_upper_bound=radius)
        valid = np.isfinite(d)
        idx = np.where(valid, idx, 0)
        valid &= np.abs(frame_ids[idx] - frame_ids[a:b][:, None]) >= min_gap
        n = valid.sum(1)
        w = valid[..., None].astype(float)
        Q = P[idx]
        c = (Q * w).sum(1) / np.maximum(n, 1)[:, None]
        A = (Q - c[:, None]) * w
        e, v = np.linalg.eigh(np.einsum("nki,nkj->nij", A, A) + 1e-9 * np.eye(3))
        C[a:b], N[a:b], support[a:b], flat[a:b] = c, v[:, :, 0], n, e[:, 0] < 0.15 * e[:, 1]
    starts = range(0, len(P), 50_000)
    if len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(piece, starts))
    else:
        piece(0)
    return C, N, support, flat


def refine_frames(P, frame_ids, poses=None, markers=None, passes=5, radii=None,
                  min_points=100, max_mm=1.5, max_deg=0.6, anchor_weight=1.0):
    """Joint refinement of all frame poses before fusion: (P (N,3) mm, frame_ids (N,)) -> the same, refined.

    Each pass solves every frame's correction from the current cloud and applies them together, so no ordering bias
    builds up between frames. The search radius shrinks over `radii` (mm, one per pass; default `passes` values from
    2.5 to 0.8). A frame with fewer than `min_points` usable matches is left as it is; one whose correction exceeds
    `max_mm` or `max_deg` in any pass is dropped, so fewer points may come back. `poses` ({frame_id: (R, t)} from
    marker tracking) anchors those frames' shifts with weight `anchor_weight`. `markers` is not used.
    """
    P = np.array(P, float)
    frame_ids = np.asarray(frame_ids, np.int64)
    if len(P) == 0:
        return P, frame_ids
    if radii is None:
        radii = np.linspace(2.5, 0.8, passes)

    for radius in radii:
        # -- build per-frame index groups from the CURRENT frame_ids ----------
        order = np.argsort(frame_ids, kind="stable")
        sorted_ids = frame_ids[order]
        unique_ids, splits = np.unique(sorted_ids, return_index=True)
        ends = np.append(splits[1:], len(order))
        frame_groups = {int(uid): order[s:e]
                        for uid, s, e in zip(unique_ids, splits, ends)}

        # -- per-point surface estimates from other frames at this radius -----
        C, N, support, flat = _other_frames_surface(P, frame_ids, radius=radius)
        usable_pts = (support >= 10) & flat

        # -- JOINT: compute ALL frame corrections before applying any ---------
        corrections = {}
        for fid, g in frame_groups.items():
            s = g[usable_pts[g]]
            if len(s) < min_points:
                continue
            x0 = P[s].mean(0)
            r_res = np.einsum("ij,ij->i", C[s] - P[s], N[s])
            w = 1 / np.maximum(np.abs(r_res) / 0.25, 1)          # long-range mismatches must not steer the fit
            A = np.c_[np.cross((P[s] - x0) / 50.0, N[s]), N[s]]
            H = (A * w[:, None]).T @ A
            rhs = (A * w[:, None]).T @ r_res
            if poses is not None and fid in poses:
                # Tikhonov anchor on the shift block: resist translation drift
                # from the marker-tracked pose.  rhs unchanged (zero shift
                # preferred relative to the current position).
                H[3:, 3:] += anchor_weight * np.eye(3)
            reg = np.eye(6) * 1e-3 * np.trace(H) / 6
            x = np.linalg.solve(H + reg, rhs)
            turn, shift = x[:3] / 50.0, x[3:]
            corrections[fid] = (turn, shift, x0, g)

        # -- Apply all corrections simultaneously; drop failures --------------
        to_drop = []
        for fid, (turn, shift, x0, g) in corrections.items():
            if np.linalg.norm(shift) > max_mm or np.degrees(np.linalg.norm(turn)) > max_deg:
                to_drop.append(fid)
            else:
                P[g] += np.cross(turn, P[g] - x0) + shift

        if to_drop:
            keep = ~np.isin(frame_ids, to_drop)
            P, frame_ids = P[keep], frame_ids[keep]

    return P, frame_ids


def write_ply(path, P, colors=None, normals=None):
    """Write a point cloud as a binary little-endian PLY (optionally with normals and/or colours)."""
    P = np.asarray(P, np.float32)
    fields, hdr = [("p", "<f4", 3)], ["ply", "format binary_little_endian 1.0", f"element vertex {len(P)}",
                                      "property float x", "property float y", "property float z"]
    if normals is not None:
        fields.append(("n", "<f4", 3))
        hdr += ["property float nx", "property float ny", "property float nz"]
    if colors is not None:
        fields.append(("c", "u1", 3))
        hdr += ["property uchar red", "property uchar green", "property uchar blue"]
    rec = np.zeros(len(P), dtype=fields)
    rec["p"] = P
    if normals is not None:
        rec["n"] = np.asarray(normals, np.float32)
    if colors is not None:
        rec["c"] = np.asarray(colors, np.uint8)
    with open(path, "wb") as f:
        f.write(("\n".join(hdr + ["end_header"]) + "\n").encode())
        f.write(rec.tobytes())
