# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Segment a point-cloud scan into labelled regions for AI-guided cleanup.

    labels, regions = segment(scan)         # fixed thresholds; labels (N,) int32, one dict per region
    result = segment_full(scan)             # thresholds from the scan's scale, creases split: a SegmentResult
    mask = box_crop(P, lo, hi)              # crop helpers give a boolean mask; also radius_crop(P, center, r)

Connected components on a voxel grid are pieces. Large planar patches are peeled off each piece ('plane'), what is left
of it is one 'surface', and tiny pieces are 'clump'. Labels run from 1, largest first; the output is deterministic."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# ---- tuneable parameters ------------------------------------------------

VOXEL_MM = 2.0          # connected-components grid cell
PLANE_TOL = 0.5         # RANSAC inlier distance (mm)
MIN_AREA_MM2 = 2000.0   # 20 cm² minimum plane patch area
CLUMP_FRAC = 0.005      # fraction of total points below which a component is a clump
CLUMP_ABS = 500         # absolute point count below which a component is a clump
RANSAC_ITERS = 200      # RANSAC iterations per plane extraction
RANSAC_SEED = 42

# crease splitting default
CREASE_ANGLE_DEG = 60.0  # normal-angle threshold to call an edge a crease


# ---- voxel helpers ------------------------------------------------------

def _voxel_coords(P, cell):
    lo = P.min(0)
    return np.floor((P - lo) / cell).astype(np.int32), lo


def _cc26(P, cell):
    """Connected components (26-neighbour voxel grid). Returns int32 component id per point (0-based)."""
    vc, _ = _voxel_coords(P, cell)
    # assign each point to its voxel
    shape = vc.max(0) + 1
    flat = vc[:, 0] * (shape[1] * shape[2]) + vc[:, 1] * shape[2] + vc[:, 2]
    occupied = np.zeros(shape, bool)
    occupied[vc[:, 0], vc[:, 1], vc[:, 2]] = True
    labelled, _n = ndimage.label(occupied, structure=np.ones((3, 3, 3), bool))
    comp = labelled[vc[:, 0], vc[:, 1], vc[:, 2]] - 1   # 0-based
    return comp, labelled, shape, vc, flat


# ---- RANSAC plane fit ---------------------------------------------------

def _fit_plane(pts):
    """Best-fit plane through pts via SVD. Returns (point_on_plane, unit_normal)."""
    c = pts.mean(0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
    n = Vt[-1]
    return c, n / np.linalg.norm(n)


def _ransac_plane(pts, tol, n_iters, rng):
    """RANSAC plane: returns (inlier_mask, point, normal) or None if fewer than 3 points."""
    N = len(pts)
    if N < 3:
        return None
    best_mask = np.zeros(N, bool)
    best_count = 0
    for _ in range(n_iters):
        idx = rng.integers(0, N, 3)
        if len(np.unique(idx)) < 3:
            continue
        c, n = _fit_plane(pts[idx])
        dist = np.abs((pts - c) @ n)
        mask = dist < tol
        if mask.sum() > best_count:
            best_count = mask.sum()
            best_mask = mask
    if best_count < 3:
        return None
    # refit on inliers
    c, n = _fit_plane(pts[best_mask])
    dist = np.abs((pts - c) @ n)
    inliers = dist < tol
    return inliers, c, n


def _plane_area(pts, c, n):
    """Approximate area (mm²) of a point patch on a plane via convex-hull-like bounding box."""
    # project onto the plane
    e1 = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = (pts - c) @ np.stack([e1, e2]).T
    lo, hi = uv.min(0), uv.max(0)
    side = hi - lo
    return float(side[0] * side[1])


# ---- connectivity-grown plane patches -----------------------------------

def _grow_plane_patches(comp_pts, comp_vc, tol, min_area, n_iters, rng):
    """Peel planar patches out of comp_pts one at a time (RANSAC + 26-neighbour grow).

    Returns list of (inlier_indices_into_comp_pts, point, normal, rms).
    'inlier_indices' are indices into comp_pts.
    """
    remaining = np.ones(len(comp_pts), bool)
    patches = []

    while remaining.sum() >= 3:
        idx_rem = np.where(remaining)[0]
        pts_rem = comp_pts[idx_rem]
        result = _ransac_plane(pts_rem, tol, n_iters, rng)
        if result is None:
            break
        inl_mask_rem, c, n = result

        # only keep voxel-connected component of inliers
        vc_rem = comp_vc[idx_rem]
        inl_vc = vc_rem[inl_mask_rem]
        if len(inl_vc) == 0:
            break

        # build a small boolean grid over the inliers for connectivity
        lo = vc_rem.min(0)
        rel = inl_vc - lo
        sh = vc_rem.max(0) - lo + 1
        grid = np.zeros(sh, bool)
        grid[rel[:, 0], rel[:, 1], rel[:, 2]] = True
        lbl, _ = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
        # pick the largest connected sub-patch
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        best_lab = int(counts.argmax())
        # map back: which inliers belong to this connected component?
        patch_in_grid = lbl[rel[:, 0], rel[:, 1], rel[:, 2]] == best_lab
        # inlier global indices in comp_pts
        patch_idx = idx_rem[inl_mask_rem][patch_in_grid]
        patch_pts = comp_pts[patch_idx]

        area = _plane_area(patch_pts, c, n)
        if area < min_area or len(patch_pts) < 3:
            # not large enough — stop peeling (remaining clutter will be surface)
            break

        # refit plane to this patch
        c2, n2 = _fit_plane(patch_pts)
        rms = float(np.sqrt(np.mean(((patch_pts - c2) @ n2) ** 2)))
        patches.append((patch_idx, c2, n2, rms))
        remaining[patch_idx] = False

    return patches


# ---- main segmentation --------------------------------------------------

def segment(scan, voxel=VOXEL_MM, plane_tol=PLANE_TOL, min_area=MIN_AREA_MM2,
            ransac_iters=RANSAC_ITERS, clump_frac=CLUMP_FRAC, clump_abs=CLUMP_ABS):
    """Segment a scan into labelled regions.

    scan: dict with 'points' (N, 3), or the array itself. voxel: cell of the connected-components grid (mm). plane_tol:
    RANSAC inlier distance (mm). min_area: smallest plane patch, by projected area (mm2). ransac_iters: per plane.
    clump_frac, clump_abs: a component of fewer than clump_abs points, or less than clump_frac of all, is a clump.
    -> (labels, regions). labels: int32 (N,), 1.. by falling size, 0 = unlabelled. regions: one dict per label: label,
    kind ('plane', 'surface' or 'clump'), point_count, centroid [3], bbox_size [3]; a plane also has plane_point [3],
    plane_normal [3], plane_rms."""
    if isinstance(scan, dict):
        P = np.asarray(scan["points"], float)
    else:
        P = np.asarray(scan, float)

    N = len(P)
    if N == 0:
        return np.zeros(0, np.int32), []

    rng = np.random.default_rng(RANSAC_SEED)
    labels = np.zeros(N, np.int32)

    # step 1: connected components
    comp_id, labelled_grid, grid_shape, vc, _ = _cc26(P, voxel)
    n_comp = int(comp_id.max()) + 1

    raw_regions = []   # list of (point_indices, kind, extra)

    for cid in range(n_comp):
        comp_mask = comp_id == cid
        comp_idx = np.where(comp_mask)[0]
        comp_pts = P[comp_idx]
        comp_vc = vc[comp_idx]

        is_clump = len(comp_idx) < clump_abs or len(comp_idx) < clump_frac * N
        if is_clump:
            raw_regions.append((comp_idx, "clump", {}))
            continue

        # step 2: peel planar patches
        patches = _grow_plane_patches(comp_pts, comp_vc, plane_tol, min_area, ransac_iters, rng)

        used = np.zeros(len(comp_pts), bool)
        for patch_idx, c2, n2, rms in patches:
            # patch_idx are indices into comp_pts (local)
            raw_regions.append((comp_idx[patch_idx], "plane",
                                {"plane_point": c2, "plane_normal": n2, "plane_rms": rms}))
            used[patch_idx] = True

        # step 3: remaining = surface
        surface_local = ~used
        if surface_local.any():
            raw_regions.append((comp_idx[surface_local], "surface", {}))

    # sort by size descending, assign labels 1..
    raw_regions.sort(key=lambda r: -len(r[0]))

    regions = []
    for new_label, (idx, kind, extra) in enumerate(raw_regions, start=1):
        labels[idx] = new_label
        pts = P[idx]
        centroid = pts.mean(0)
        bbox_size = pts.max(0) - pts.min(0)
        rec = {
            "label": new_label,
            "kind": kind,
            "point_count": len(idx),
            "centroid": centroid.tolist(),
            "bbox_size": bbox_size.tolist(),
        }
        if kind == "plane":
            rec["plane_point"] = extra["plane_point"].tolist()
            rec["plane_normal"] = extra["plane_normal"].tolist()
            rec["plane_rms"] = extra["plane_rms"]
        regions.append(rec)

    return labels, regions


# ---- scale-relative parameter estimation --------------------------------

def _estimate_spacing(P, n_sample=500, seed=0):
    """Return (median_nn_spacing, bbox_extent) in the same units as P.

    Uses a random subsample for efficiency.
    """
    if len(P) < 2:
        return 1.0, 1.0
    extent = float(np.linalg.norm(P.max(0) - P.min(0)))
    n = min(n_sample, len(P))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(P), n, replace=False)
    sample = P[idx]
    tree = cKDTree(sample)
    # k=2: index 0 is self (dist=0), index 1 is nearest neighbor
    k = min(2, n)
    dists, _ = tree.query(sample, k=k)
    nn_dists = dists[:, -1]  # last column = nearest neighbor distance
    spacing = float(np.median(nn_dists[nn_dists > 0]))
    return spacing, extent


def _adaptive_params(P):
    """Derive segmentation thresholds from point spacing and extent.

    Thresholds scale with the scan so the algorithm works from a 3 cm part
    to a 2 m surface without manual tuning.

    Returns dict with keys: voxel, plane_tol, min_area, clump_frac,
    clump_abs, spacing, extent.
    """
    spacing, extent = _estimate_spacing(P)
    # voxel: 3x spacing so adjacent surface points connect
    voxel = max(spacing * 3.0, extent * 0.0005)
    # plane tolerance: 1x spacing
    plane_tol = max(spacing * 1.0, voxel * 0.3)
    # min plane area: (15 * spacing)^2  — 225 point-spacings of area
    min_area = max((spacing * 15.0) ** 2, voxel ** 2 * 4)
    clump_frac = 0.005
    clump_abs = max(30, int(len(P) * 0.002))
    return {
        "voxel": voxel,
        "plane_tol": plane_tol,
        "min_area": min_area,
        "clump_frac": clump_frac,
        "clump_abs": clump_abs,
        "spacing": spacing,
        "extent": extent,
    }


# ---- normal estimation --------------------------------------------------

def _estimate_normals(P, radius):
    """Estimate PCA surface normals for each point using neighbors within radius.

    Returns (N, 3) float64 array.  Normals are not consistently oriented.
    """
    N = len(P)
    normals = np.zeros((N, 3))
    if N == 0:
        return normals
    tree = cKDTree(P)
    all_nn = tree.query_ball_point(P, radius)
    for i, nn in enumerate(all_nn):
        if len(nn) < 3:
            normals[i] = [0.0, 0.0, 1.0]
            continue
        pts_nn = P[nn]
        c = pts_nn.mean(0)
        _, _, Vt = np.linalg.svd(pts_nn - c, full_matrices=False)
        normals[i] = Vt[-1]
    return normals


# ---- crease region growing ----------------------------------------------

def _crease_regions(pts, normals, search_radius, crease_angle_deg=CREASE_ANGLE_DEG):
    """Split pts into sub-regions by region growing that does not cross creases.

    Two points within `search_radius` are joined unless the angle between their normals exceeds `crease_angle_deg`. PCA
    normals may be flipped, so the angle is acos(|n_i . n_j|).
    pts, normals: (M, 3), unit normals. -> sub_labels int32 (M,), 0-based."""
    M = len(pts)
    if M == 0:
        return np.zeros(0, np.int32)

    cos_thresh = np.cos(np.radians(crease_angle_deg))
    tree = cKDTree(pts)
    pairs = tree.query_pairs(search_radius)  # set of (i, j) tuples, i < j

    # Build adjacency lists with crease edges removed
    adj = [[] for _ in range(M)]
    for i, j in pairs:
        cos_a = abs(float(np.dot(normals[i], normals[j])))
        if cos_a >= cos_thresh:  # smooth edge — keep
            adj[i].append(j)
            adj[j].append(i)
        # else: crease — omit this edge

    # BFS flood-fill
    sub_labels = -np.ones(M, np.int32)
    current_label = 0
    for start in range(M):
        if sub_labels[start] >= 0:
            continue
        stack = [start]
        sub_labels[start] = current_label
        while stack:
            curr = stack.pop()
            for nb in adj[curr]:
                if sub_labels[nb] < 0:
                    sub_labels[nb] = current_label
                    stack.append(nb)
        current_label += 1

    return sub_labels


# ---- crop helpers -------------------------------------------------------

def box_crop(P, lo, hi):
    """Boolean mask (N,) of the points of P (N, 3) inside the axis-aligned box from lo to hi, both (3,), faces
    included."""
    P = np.asarray(P, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    return np.all((P >= lo) & (P <= hi), axis=1)


def radius_crop(P, center, r):
    """Boolean mask (N,) of the points of P (N, 3) within distance r of center (3,), the boundary included."""
    P = np.asarray(P, float)
    center = np.asarray(center, float)
    return np.linalg.norm(P - center, axis=1) <= r


# ---- SegmentResult ------------------------------------------------------

class SegmentResult:
    """A segmentation with its hierarchy: piece (connected component) -> plane / surface / clump (from segment()) ->
    crease sub-region (from split()).

    labels: int32 (N,), each point's label at the finest level. regions: list of dicts, one per label, pieces included.
    split(label) splits a region at creases; merge(labels) joins labels into the first; parent(label) and
    children(label) walk the hierarchy."""

    def __init__(self, points, labels, regions, hierarchy, params):
        self._points = np.asarray(points, float)
        self.labels = labels.copy()
        self.regions = list(regions)
        # hierarchy: {label: {'parent': int|None, 'children': [int]}}
        self._hierarchy = {k: {"parent": v["parent"], "children": list(v["children"])}
                           for k, v in hierarchy.items()}
        self._params = dict(params)
        self._region_map = {r["label"]: r for r in self.regions}
        self._next_label = max((r["label"] for r in regions), default=0) + 1

    # ---- read-only hierarchy queries ------------------------------------

    def parent(self, label):
        """Return parent label, or None."""
        return self._hierarchy.get(label, {}).get("parent", None)

    def children(self, label):
        """Return list of direct child labels."""
        return list(self._hierarchy.get(label, {}).get("children", []))

    # ---- hierarchy manipulation ----------------------------------------

    def split(self, label, crease_angle_deg=CREASE_ANGLE_DEG):
        """Split a region at creases: normals are estimated per point and sub-regions grown that stop where the normal
        angle between neighbours exceeds `crease_angle_deg`. Sub-regions smaller than max(5, 1% of the region) join the
        largest.
        -> the new child labels, or [label] when no split is found. The split region stays as their parent, of kind
        'piece'. Raises KeyError for an unknown label."""
        if label not in self._region_map:
            raise KeyError(f"label {label} not found")

        mask = self.labels == label
        idx = np.where(mask)[0]
        pts = self._points[idx]

        if len(pts) < 6:
            return [label]

        spacing = self._params.get("spacing", 1.0)
        search_radius = self._params.get("voxel", spacing * 3.0) * 2.5

        normals = _estimate_normals(pts, search_radius)
        sub_lbl = _crease_regions(pts, normals, search_radius, crease_angle_deg)

        n_sub = int(sub_lbl.max()) + 1
        if n_sub <= 1:
            return [label]

        # filter tiny sub-regions
        sub_counts = np.bincount(sub_lbl, minlength=n_sub)
        min_sub_size = max(5, len(pts) // 100)
        large_subs = [s for s in range(n_sub) if sub_counts[s] >= min_sub_size]

        if len(large_subs) <= 1:
            return [label]

        old_region = self._region_map[label]
        new_labels = []
        sub_to_new = {}

        for sub in large_subs:
            new_lab = self._next_label
            self._next_label += 1
            sub_to_new[sub] = new_lab
            new_labels.append(new_lab)

        # assign new labels to points; uncovered points go to the largest sub
        largest_sub = int(np.argmax(sub_counts))
        fallback_lab = sub_to_new.get(largest_sub, new_labels[0])

        for k in range(len(idx)):
            s = int(sub_lbl[k])
            self.labels[idx[k]] = sub_to_new.get(s, fallback_lab)

        # build region records for children
        for sub, new_lab in sub_to_new.items():
            pt_idx = idx[sub_lbl == sub]
            pts_sub = self._points[pt_idx]
            rec = {
                "label": new_lab,
                "kind": old_region.get("kind", "surface"),
                "point_count": len(pt_idx),
                "centroid": pts_sub.mean(0).tolist(),
                "bbox_size": (pts_sub.max(0) - pts_sub.min(0)).tolist(),
            }
            self.regions.append(rec)
            self._region_map[new_lab] = rec
            self._hierarchy[new_lab] = {"parent": label, "children": []}
            self._hierarchy.setdefault(label, {"parent": None, "children": []})
            if new_lab not in self._hierarchy[label]["children"]:
                self._hierarchy[label]["children"].append(new_lab)

        # the original region becomes an internal node (no direct points)
        old_region["kind"] = "piece"
        old_region["point_count"] = sum(
            self._region_map[nl]["point_count"] for nl in new_labels)

        return new_labels

    def merge(self, labels):
        """Merge multiple labels into one (the first label in the list).

        Returns
        -------
        int : the surviving label.
        """
        labels = list(labels)
        if not labels:
            raise ValueError("labels must be non-empty")
        if len(labels) == 1:
            return labels[0]

        target = labels[0]
        if target not in self._region_map:
            raise KeyError(f"label {target} not found")

        for other in labels[1:]:
            if other not in self._region_map:
                raise KeyError(f"label {other} not found")
            self.labels[self.labels == other] = target
            # re-parent children of 'other' to target
            for child in self._hierarchy.get(other, {}).get("children", []):
                self._hierarchy.setdefault(child, {})["parent"] = target
                self._hierarchy.setdefault(target, {"parent": None, "children": []})
                self._hierarchy[target]["children"].append(child)
            # remove from parent's child list
            par = self._hierarchy.get(other, {}).get("parent")
            if par is not None and par in self._hierarchy:
                ch = self._hierarchy[par]["children"]
                if other in ch:
                    ch.remove(other)
                if target not in ch:
                    ch.append(target)
            # clean up
            self.regions = [r for r in self.regions if r["label"] != other]
            del self._region_map[other]
            self._hierarchy.pop(other, None)

        # update target region stats
        mask = self.labels == target
        pts_target = self._points[mask]
        rec = self._region_map[target]
        rec["point_count"] = int(mask.sum())
        if len(pts_target) > 0:
            rec["centroid"] = pts_target.mean(0).tolist()
            rec["bbox_size"] = (pts_target.max(0) - pts_target.min(0)).tolist()

        return target


# ---- scale-adaptive full segmentation -----------------------------------

def segment_full(scan, crease_angle_deg=CREASE_ANGLE_DEG, auto_scale=True,
                 split_surfaces=True, **kwargs):
    """Segment a scan with thresholds scaled to it and surfaces split at creases. -> SegmentResult (pieces ->
    planes/surfaces -> crease sub-regions).

    scan: dict with 'points' (N, 3), or the array itself. crease_angle_deg: the normal angle that makes a crease.
    auto_scale: derive every threshold from point spacing and extent; when False the fixed defaults apply and voxel,
    plane_tol, min_area, clump_frac and clump_abs may be passed as keywords. split_surfaces: split every 'surface'
    region at creases straight away."""
    if isinstance(scan, dict):
        P = np.asarray(scan["points"], float)
    else:
        P = np.asarray(scan, float)

    if len(P) == 0:
        return SegmentResult(P, np.zeros(0, np.int32), [], {}, {})

    if auto_scale:
        ap = _adaptive_params(P)
    else:
        spacing, extent = _estimate_spacing(P)
        ap = {
            "voxel": kwargs.get("voxel", VOXEL_MM),
            "plane_tol": kwargs.get("plane_tol", PLANE_TOL),
            "min_area": kwargs.get("min_area", MIN_AREA_MM2),
            "clump_frac": kwargs.get("clump_frac", CLUMP_FRAC),
            "clump_abs": kwargs.get("clump_abs", CLUMP_ABS),
            "spacing": spacing,
            "extent": extent,
        }

    labels, regions = segment(scan,
                              voxel=ap["voxel"],
                              plane_tol=ap["plane_tol"],
                              min_area=ap["min_area"],
                              clump_frac=ap["clump_frac"],
                              clump_abs=ap["clump_abs"])

    # --- build piece-level hierarchy ------------------------------------
    if len(P) > 0:
        comp_id, _, _, _, _ = _cc26(P, ap["voxel"])
    else:
        comp_id = np.zeros(0, np.int32)

    # map each leaf label to its piece (connected component)
    max_leaf = max((r["label"] for r in regions), default=0)
    piece_base = max_leaf + 1  # piece labels start here

    hierarchy = {}
    piece_records = {}  # piece_label -> region dict

    for r in regions:
        leaf_lbl = r["label"]
        pt_idx = np.where(labels == leaf_lbl)[0]
        if len(pt_idx) == 0:
            hierarchy[leaf_lbl] = {"parent": None, "children": []}
            continue
        cid = int(comp_id[pt_idx[0]])
        piece_lbl = piece_base + cid

        hierarchy[leaf_lbl] = {"parent": piece_lbl, "children": []}
        if piece_lbl not in hierarchy:
            hierarchy[piece_lbl] = {"parent": None, "children": []}
        if leaf_lbl not in hierarchy[piece_lbl]["children"]:
            hierarchy[piece_lbl]["children"].append(leaf_lbl)

        if piece_lbl not in piece_records:
            piece_pts = P[comp_id == cid]
            piece_records[piece_lbl] = {
                "label": piece_lbl,
                "kind": "piece",
                "point_count": len(piece_pts),
                "centroid": piece_pts.mean(0).tolist(),
                "bbox_size": (piece_pts.max(0) - piece_pts.min(0)).tolist(),
            }

    all_regions = list(regions) + list(piece_records.values())

    result = SegmentResult(P, labels, all_regions, hierarchy, ap)

    # --- eagerly split surface regions at creases ----------------------
    if split_surfaces:
        # collect labels before iteration (split() may add new ones)
        surface_labels = [r["label"] for r in regions if r["kind"] == "surface"]
        for lbl in surface_labels:
            # label may have been merged away already — guard
            if lbl in result._region_map:
                result.split(lbl, crease_angle_deg=crease_angle_deg)

    return result
