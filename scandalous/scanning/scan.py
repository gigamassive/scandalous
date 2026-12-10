# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Handheld scan session: marker tracking + laser points in one world frame, cleanup, meshing.

Used by the app for a live scan and for a replayed recording, so both give the same result.
"""
import numpy as np

from scandalous.scanning.frames import stereo_left_right
from scandalous.scanning.markers import triangulate
from scandalous.scanning.recon import bad_pose_frames, multi_frame_support, refine_frames, remove_outliers, surface_consensus
from scandalous.scanning.tracking import MarkerMap, board_plane

BELOW_MM = 5.0          # laser points this far below the marker board are mispairs (the object sits on the board)
# The Windows stereo calibration reads ~0.75% small. Measured on the unit's own calibration board (18.00 mm dot
# pitch, measured against a ruler): 17.865 mm over ~1,750 dot pairs at ~460 mm, LED stereo only. Applied to markers and laser points alike,
# after reconstruction, so laser-line pairing against the factory planes is unchanged.
SCALE = 18.00 / 17.865


class RangeGate:
    """Is the scanner at a usable distance? A few frames in a row must agree, and coming back needs a small margin, so
    the laser does not flicker at the edge of the range. An unknown distance (no markers in view) changes nothing."""
    NEAR, FAR = 360.0, 580.0        # mm, the app's "good" band
    MARGIN = 10.0
    HOLD = 3

    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self._next, self._count = "ok", "ok", 0

    def update(self, d):
        if d != d:
            return self.state
        m = self.MARGIN if self.state != "ok" else 0.0
        want = "too close" if d < self.NEAR + m else "too far" if d > self.FAR - m else "ok"
        self._count = self._count + 1 if want == self._next else 1
        self._next = want
        if self._count >= self.HOLD:
            self.state = want
        return self.state


BOARD_MIN_SHARE = 0.6   # board mode needs at least this share of the markers on one plane (within 2 mm)...
BOARD_MIN_MARKERS = 24  # ...or this many: at 45 cm the scanner also maps markers on things around the board (measured:
                        # 38-40 on the board, 26-60 elsewhere, so only 41-57% on the plane)


class HandheldSession:
    """board_mode=True: the object stands on a flat marker board, which is cut away and replaced by a flat floor.
    board_mode=False ("in place"): markers are stuck on the object or around it; nothing is cut and the saved mesh is an
    open surface."""

    def __init__(self, recon=None, board_mode=True):
        self.board_mode = board_mode
        self.board_note = ""
        # The reconstructor is the driver's (it knows this scanner's calibration); the session only cleans and fuses.
        # The app passes it explicitly, so the core never imports a driver package.
        self.recon = recon
        self.map = MarkerMap()
        self.gate = RangeGate()
        self.surface_offset = 0.0       # laser surface distance minus marker distance: the object stands above the board
        self.chunks, self.origins, self.frame_ids = [], [], []
        self.scanner_path = []          # scanner position of every tracked frame, laser on or off
        self.poses = {}                 # frame id -> (R, t) of every tracked frame (world = R x_left + t)
        self.color_frames = []          # (frame id, raw Bayer frame) from a color pass
        self.n_frames = self.n_tracked = 0

    MAX_COLOR_FRAMES = 300              # ~390 MB of raw frames; beyond this every other frame is dropped

    def add_color(self, bayer, frame_id):
        """Keep a color frame from a color pass; its pose comes from the tracked mono frames around it."""
        self.color_frames.append((frame_id, np.array(bayer, np.uint8, copy=True)))
        if len(self.color_frames) > self.MAX_COLOR_FRAMES:
            self.color_frames = self.color_frames[::2]

    def process(self, mono, frame_id, laser=True):
        """mono = (slot A, slot B) of a mono frame. -> (world points or empty, info dict).
        laser=False tracks the markers only (a color pass: the LEDs are on, so there are no laser lines to find)."""
        info, job = self.track(mono, frame_id, laser)
        if job is None:
            return np.zeros((0, 3), np.float32), info
        if getattr(self.recon, "takes_known_markers", False):       # also mask markers the object partly hides
            P, linfo = self.recon(mono, known=job["known"])
        else:
            P, linfo = self.recon(mono)
        return self.add(P, linfo, info, job)

    def track(self, mono, frame_id, laser=True):
        """The part of a frame that has to be done in order: find the markers and from them where the scanner is.
        -> (info, job). job is None when the frame gets no laser points (not tracked, out of range, laser=False);
        otherwise it is what the laser step needs: reconstruct the frame's lines (anywhere, `known` are the map's
        markers in the left-camera frame) and hand the points to add() with it."""
        l, r = [np.ascontiguousarray(x) for x in stereo_left_right(mono)]
        M = triangulate(self.recon.rig, l, r) * SCALE
        ok, R, t, nm, rms = self.map.update(M)
        self.n_frames += 1
        info = {"markers": len(M), "matched": nm, "tracked": bool(ok), "rms": rms, "scanner": np.array(t, float), "frame": frame_id,
                "distance": float(np.median(M[:, 2])) + self.surface_offset if len(M) else float("nan")}
        info["range"] = self.gate.update(info["distance"])   # markers still give the distance while the laser is off
        if not ok:
            return info, None
        self.n_tracked += 1
        self.scanner_path.append(info["scanner"])
        R, t = np.array(R, float), np.array(t, float)
        self.poses[frame_id] = (R, t)
        if info["range"] != "ok" or not laser:
            return info, None
        return info, {"R": R, "t": t, "frame": frame_id, "markers": float(np.median(M[:, 2])) if len(M) else None,
                      "known": (np.asarray(self.map.pts, float) - t) @ R / SCALE}

    def add(self, P, linfo, info, job):
        """Take one frame's laser points (left-camera frame, as the reconstructor returns them) into the scan.
        -> (world points or empty, info)."""
        P = np.asarray(P) * SCALE
        info.update(linfo)
        if not len(P):
            return np.zeros((0, 3), np.float32), info
        R, t = job["R"], job["t"]
        surface = float(np.median(P[:, 2]))
        if job["markers"] is not None:
            self.surface_offset += 0.2 * (surface - job["markers"] - self.surface_offset)
        info["distance"] = surface
        W = (P @ R.T + t).astype(np.float32)
        self.chunks.append(W); self.origins.append(np.asarray(t, np.float32)); self.frame_ids.append(job["frame"])
        return W, info

    @property
    def n_points(self):
        return sum(len(c) for c in self.chunks)

    def board(self):
        """(centroid, normal towards the object side) of the marker board, or None. The scanner can only see the markers
        from the object side, so its path settles the direction from the first tracked frame, before any laser points."""
        if not self.board_mode:
            return None
        pts = np.asarray(self.map.pts, float)
        pl = board_plane(pts)
        if pl is None:
            self.board_note = "no flat marker board found: saved as an in-place scan"
            return None
        c, n = pl
        on = np.abs((pts - c) @ n) < 2.0
        share = float(on.mean())
        if share < BOARD_MIN_SHARE and on.sum() < BOARD_MIN_MARKERS:
            self.board_note = (f"only {on.sum()} markers ({share:.0%}) lie on one plane, so they are not a flat board: "
                               "saved as an in-place scan")
            return None
        self.board_note = ""
        if self.scanner_path and np.median((np.asarray(self.scanner_path) - c) @ n) < 0:
            n = -n
        return c, n

    def cleaned(self, log=print):
        """-> dict(points, origins, frames, board) after mispair rejection and multi-frame support."""
        chunks, origins, fids = list(self.chunks), list(self.origins), list(self.frame_ids)
        board = self.board()
        if board is not None and chunks:
            c, n = board
            keep = [k for k, C in enumerate(chunks) if np.mean((C - c) @ n < -BELOW_MM) < 0.3]
            log(f"board plane from markers: rejected {len(chunks) - len(keep)} of {len(chunks)} laser frames as mispaired")
            chunks = [chunks[k] for k in keep]; origins = [origins[k] for k in keep]; fids = [fids[k] for k in keep]
            chunks = [C[(C - c) @ n >= -BELOW_MM] for C in chunks]
        markers = np.asarray(self.map.pts, np.float32).reshape(-1, 3)
        if not chunks:
            return {"points": np.zeros((0, 3), np.float32), "origins": np.zeros((0, 3), np.float32),
                    "frames": np.zeros(0, np.int32), "board": np.zeros(0),
                    "markers": markers,
                    "setup": np.array("board" if board is not None else "in_place")}
        P = np.vstack(chunks)
        O = np.vstack([np.repeat(o[None], len(C), 0) for o, C in zip(origins, chunks)])
        FR = np.concatenate([np.full(len(C), i) for i, C in zip(fids, chunks)])
        n_raw = len(P)
        keep = multi_frame_support(P, FR)
        log(f"multi-frame support: {keep.sum():,} of {n_raw:,} points seen by >= 3 other frames")
        P, O, FR = P[keep], O[keep], FR[keep]
        keep = remove_outliers(P, return_mask=True)
        P, O, FR = P[keep], O[keep], FR[keep]
        log(f"outlier filter: kept {len(P):,} of {n_raw:,} points")
        bad = bad_pose_frames(O, FR)
        keep = ~np.isin(FR, bad)
        P, O, FR = P[keep], O[keep], FR[keep]
        for _ in range(2):
            keep = surface_consensus(P, FR)
            P, O, FR = P[keep], O[keep], FR[keep]
        log(f"surface agreement: kept {len(P):,} points, dropped {len(bad)} frames with impossible scanner jumps")
        log("aligning frames to each other…")
        old_FR = FR
        P, FR = refine_frames(P, FR, poses=self.poses)
        if len(FR) < len(old_FR):
            O = O[np.isin(old_FR, np.unique(FR))]
            log(f"joint refinement dropped {np.unique(old_FR).size - np.unique(FR).size} frame(s) with bad poses")
        return {"points": P.astype(np.float32), "origins": O.astype(np.float32), "frames": FR.astype(np.int32),
                "board": np.r_[board[0], board[1]] if board is not None else np.zeros(0),
                "markers": markers,
                "setup": np.array("board" if board is not None else "in_place")}


def board_frame(board):
    """The marker-board plane stored as 6 values (point + normal) -> (c, n) with n a unit normal."""
    board = np.asarray(board, float)
    return board[:3], board[3:] / np.linalg.norm(board[3:])


def level_on_board(V, board):
    """World -> print orientation: the board's normal becomes +z, the longest footprint direction +x, the object is
    centred on x/y and its lowest point sits at z = 0. A pure rotation + shift, so sizes and winding are unchanged.
    Without a board plane the vertices are returned as they are."""
    board = np.asarray(board, float)
    V = np.asarray(V, float)
    if len(board) != 6 or len(V) == 0:
        return V
    c, n = board_frame(board)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    X = (V - c) @ np.stack([e1, np.cross(n, e1), n]).T
    xy = X[:, :2] - X[:, :2].mean(0)
    a = np.linalg.eigh(xy.T @ xy)[1][:, 1]                 # longest direction of the footprint
    a = a if a[np.argmax(np.abs(a))] > 0 else -a
    X[:, :2] = X[:, :2] @ np.array([[a[0], -a[1]], [a[1], a[0]]])
    X[:, :2] -= (X[:, :2].min(0) + X[:, :2].max(0)) / 2
    X[:, 2] -= X[:, 2].min()
    return X


RESOLUTIONS = {"High (0.2 mm)": (0.2, 1.0), "Medium (0.3 mm)": (0.3, 2.0), "Low (0.5 mm)": (0.5, 2.0)}   # voxel, normal radius


AUTO_HIGH, AUTO_MEDIUM = 120.0, 250.0      # mm: objects up to this size are meshed at High / Medium, larger at Low


def auto_resolution(scan):
    """(name, (voxel, normal radius)) from RESOLUTIONS for a cleaned scan, by the size of what stands above the board
    (of everything, for an in-place scan): small parts get the fine mesh they can use, large ones stay within memory."""
    P = np.asarray(scan["points"], float)
    board = np.asarray(scan.get("board", np.zeros(0)), float)
    if len(board) == 6:
        c, n = board_frame(board)
        P = P[(P - c) @ n > 1.5]
    names = list(RESOLUTIONS)
    if len(P) < 10:
        return names[-1], RESOLUTIONS[names[-1]]
    Q = P[:: max(1, len(P) // 50_000)]
    Q = (Q - Q.mean(0)) @ np.linalg.svd(np.cov(Q.T))[0]          # along the object's own axes
    size = float(np.max(np.percentile(Q, 99, axis=0) - np.percentile(Q, 1, axis=0)))
    name = names[0] if size <= AUTO_HIGH else names[1] if size <= AUTO_MEDIUM else names[2]
    return name, RESOLUTIONS[name]


def floor_points(P, board, board_cut=1.5, cell=0.5):
    """Points and normals for the face the object stood on, which a scan on the board never sees.

    The footprint is the outline of the object just above the cut, filled in; cells where the board itself was seen
    (through a hole, say) stay open. The floor lies on the board plane and faces down into it."""
    from scipy import ndimage
    c, n = board_frame(board)
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    X = (P - c) @ np.stack([e1, e2, n]).T
    low = X[(X[:, 2] > board_cut) & (X[:, 2] < board_cut + 4.0)]
    if len(low) < 50:
        return np.zeros((0, 3)), np.zeros((0, 3))
    lo = low[:, :2].min(0) - 2
    shape = tuple(np.ceil((low[:, :2].max(0) + 2 - lo) / cell).astype(int) + 1)

    def raster(Q):
        m = np.zeros(shape, bool)
        ij = np.floor((Q[:, :2] - lo) / cell).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        m[ij[ok, 0], ij[ok, 1]] = True
        return m
    wall = raster(low)
    foot = ndimage.binary_fill_holes(ndimage.binary_closing(wall, iterations=4))
    seen = raster(X[np.abs(X[:, 2]) < board_cut]) & ~ndimage.binary_dilation(wall, iterations=2)
    foot &= ~ndimage.binary_dilation(seen, iterations=1)
    ij = np.argwhere(foot)
    Y = (ij + 0.5) * cell + lo
    F = c + Y[:, :1] * e1 + Y[:, 1:] * e2
    return F, np.repeat(-n[None], len(F), 0)


def extend_walls(P, O, board, band=(1.5, 3.5), levels=np.arange(0.15, 1.6, 0.3), vertical=0.3):
    """Copies of the lowest seen wall points, straight down to the board (the scanner hardly sees the bottom ~1.5 mm of a
    wall). Without them the mesher bridges that gap with an outward-flaring lip. -> (points, origins) to add."""
    from scandalous.geometry.mesh import estimate_normals
    c, n = board_frame(board)
    h = (P - c) @ n
    sel = (h > band[0]) & (h < band[1])
    if sel.sum() < 20:
        return np.zeros((0, 3)), np.zeros((0, 3))
    N, _ = estimate_normals(P[sel], O[sel], 16, radius=1.0)
    wall = np.abs(N @ n) < vertical                     # near-vertical surface only, never a ledge or the top of a step
    W, WO, hw = P[sel][wall], O[sel][wall], h[sel][wall]
    ext = [W - (hw - z)[:, None] * n for z in levels]
    return np.vstack(ext), np.vstack([WO] * len(ext))


def mesh_scan(scan, voxel=0.5, board_cut=1.5, keep_board=False, log=print, normal_radius=2.0, mesher="fused",
              fusion_voxel=0.2):
    """scan = dict from HandheldSession.cleaned() or a loaded _scan.npz -> (V, F).

    mesher="fused" (default when the scan has frame ids): laser stripes fused into a weighted voxel field (scandalous.geometry.fusion),
    surfaces the scanner looked through carved away, then closed with Poisson for the topology while every seen vertex
    stays on the fused surface. mesher="poisson": Poisson on the points alone.
    A single scan on the board gets a flat floor where it stood; a merged series has no board and is closed from its own
    points; an in-place scan is an open surface."""
    from scandalous.geometry.merge import main_clusters
    from scandalous.geometry.mesh import POISSON_MAX_VOXELS, safe_voxel, solid_mesh
    P, O, board = np.asarray(scan["points"], float), np.asarray(scan["origins"], float), np.asarray(scan["board"])
    FR = np.asarray(scan["frames"]) if "frames" in scan else None
    fused = mesher == "fused" and FR is not None and len(FR) == len(P)
    in_place = str(scan.get("setup", "")) == "in_place"
    floor, W = None, np.zeros((0, 3))
    if len(board) == 6 and not keep_board:
        floor = floor_points(P, board, board_cut)
        c, n = board[:3], board[3:]
        keep = (P - c) @ n > board_cut
        log(f"board cut: {keep.sum():,} of {len(P):,} points above {board_cut} mm")
        P, O = P[keep], O[keep]
        FR = FR[keep] if FR is not None else None
        W, WO = extend_walls(P, O, board, band=(board_cut, board_cut + 2.0))
        if len(W):
            log(f"walls extended down to the board: {len(W):,} points added")
            if not fused:
                P, O = np.vstack([P, W]), np.vstack([O, WO])
    keep = main_clusters(P)
    if not keep.all():
        log(f"removed {(~keep).sum():,} stray points away from the object")
        P, O = P[keep], O[keep]
        if fused:
            FR = FR[keep]
    fitted = safe_voxel(P, voxel, band=6, max_voxels=POISSON_MAX_VOXELS)
    if fitted > voxel:
        log(f"scan area is too large for {voxel} mm: meshing at {fitted:.2f} mm to stay within memory")
    V = None
    if fused:
        V, F = _fused_mesh(P, O, FR, fitted, fusion_voxel, floor, W, in_place, log)
        if V is None:
            log("too few laser lines agree for the fused surface: using the point surface instead")
            fused = False
            if len(W):
                P, O = np.vstack([P, W]), np.vstack([O, WO])
    if not fused:
        V, F = solid_mesh(P, O, voxel=fitted, normal_radius=normal_radius, extra=floor)
    if floor is not None and len(floor[0]):        # the solve rounds the base about a voxel below the board: flatten it
        c, n = board_frame(board)
        h = (V - c) @ n
        V = V - np.minimum(h, 0)[:, None] * n
        V = flatten_base(V, F, c, n, reach=board_cut + 1.0)
    if in_place and not fused:   # an open surface: drop the skin the solve invents where nothing was seen
        from scandalous.geometry.mesh import drop_far
        F = drop_far(V, F, P, max_dist=3 * fitted)
        used = np.unique(F)
        remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]
        log(f"in-place scan: kept the {len(F):,} triangles near scanned points (open surface)")
    return V, F


MIN_FUSED = 500        # fused surface samples below which a scan is meshed from its points (e.g. a single frame)


def flatten_base(V, F, c, n, reach=2.5, facing=0.8):
    """Put the face the object stood on exactly on the board: vertices within `reach` mm of the board whose surface
    faces down into it. The scanner never sees that face, so the solve only guesses it, and its guess ripples."""
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    h = (V - c) @ n
    down = (h < reach) & (vn @ n < -facing)
    return V - (h * down)[:, None] * n


def _fused_mesh(P, O, FR, voxel, fusion_voxel, floor, walls, in_place, log):
    from scandalous.geometry import fusion
    from scandalous.geometry.mesh import safe_voxel
    fv = safe_voxel(P, min(fusion_voxel, voxel), band=4)
    log(f"fusing {len(P):,} laser points into a {fv:.2f} mm voxel field…")
    field = fusion.fuse(P, O, FR, voxel=fv)
    if field is None or len(fusion.fused_points(field)[0]) < MIN_FUSED:
        return None, None
    if in_place:
        V, F = fusion.field_mesh(field)
        log(f"in-place scan: {len(F):,} triangles where the laser saw the surface (open surface)")
        return V, F
    extra = floor
    if len(walls):           # the extended walls carry the side normals down to the board
        X, N = fusion.fused_points(field)
        from scipy.spatial import cKDTree
        wn = N[cKDTree(X).query(walls, workers=-1)[1]] if len(X) else np.zeros_like(walls)
        extra = (np.vstack([floor[0], walls]), np.vstack([floor[1], wn])) if floor is not None else (walls, wn)
    return fusion.close_mesh(field, extra=extra, voxel=voxel, reach=1.0)
