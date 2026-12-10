# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Point cloud -> triangle mesh, with only numpy/scipy/pyqtgraph.

mesh_points(): normals by PCA over the nearest points, oriented towards the scanner; a moving-least-squares signed
distance in a narrow band of voxels around the points; marching cubes at 0; small pieces dropped; Taubin smoothing to
take out the laser-line ripple. Voxels outside the band are unknown, so holes in the data stay open.
solid_mesh(): a closed, printable surface by Poisson reconstruction (poisson_surface). The app meshes with
scandalous.geometry.fusion and falls back to solid_mesh() for a scan that cannot be fused."""
import os

import numpy as np
from scipy.spatial import cKDTree

from scandalous import gpu


MAX_VOXELS = 200_000_000     # upper limit for the mesher's dense grid; the DJI box at 0.2 mm uses about 110 million
POISSON_MAX_VOXELS = 60_000_000   # the Poisson grid needs ~60 bytes a voxel (float32 fields + complex FFTs)


def estimate_normals(P, origins, k=16, radius=2.0):
    """Normals from neighbours within `radius` mm, so a patch spans several laser lines instead of following one line.
    Dense scans are thinned to an even grid first; points with too few neighbours fall back to their k nearest."""
    return gpu.run(_normals, P, origins, k, radius)


def _normals(xp, P, origins, k, radius):
    """estimate_normals on the GPU (xp = cupy) or the CPU (xp = numpy); the neighbour searches are the CPU's."""
    tree = cKDTree(P)
    _, idx = tree.query(P, k, workers=-1)
    Pg = xp.asarray(P)
    near_k = Pg[xp.asarray(idx)]
    Q = near_k - near_k.mean(1, keepdims=True)
    C = xp.einsum("nki,nkj->nij", Q, Q)
    del near_k, Q
    if radius:
        ref = P[np.unique(np.floor(P / (radius / 4)).astype(np.int64), axis=0, return_index=True)[1]]
        grid, refg = cKDTree(ref), xp.asarray(ref)

        def piece(a):                   # each piece writes its own rows of C
            d, near = grid.query(P[a:a + 50_000], 64, distance_upper_bound=radius, workers=1 if threads else -1)
            ok, near = xp.asarray(np.isfinite(d)), xp.asarray(near)
            count = ok.sum(1)
            use = count >= 8
            w = ok[use][..., None].astype(float)
            R = refg[xp.where(ok[use], near[use], 0)]
            A = (R - ((R * w).sum(1) / count[use][:, None])[:, None]) * w
            C[a:a + 50_000][use] = xp.einsum("nki,nkj->nij", A, A)
        starts = range(0, len(P), 50_000)
        threads = xp is np and len(starts) > 1          # on the CPU the pieces run side by side; the GPU takes them in turn
        if threads:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
                list(pool.map(piece, starts))
        else:
            for a in starts:
                piece(a)
    w, v = xp.linalg.eigh(C)
    n = v[:, :, 0]                                       # smallest eigenvalue -> normal
    flip = xp.einsum("ij,ij->i", n, xp.asarray(origins) - Pg) < 0
    n[flip] *= -1
    planarity = w[:, 0] / xp.maximum(w.sum(1), 1e-12)    # 0 = perfectly flat neighbourhood
    return gpu.cpu(n), gpu.cpu(planarity)


def signed_distance(P, N, voxel=0.5, band=3, k=8, max_dist=None):
    """-> (field (nx, ny, nz), origin (3,), voxel). Unknown voxels are +voxel*band (outside)."""
    max_dist = max_dist or 2.5 * voxel * band
    lo = P.min(0) - (band + 2) * voxel
    ijk = np.floor((P - lo) / voxel).astype(np.int64)
    shape = tuple(ijk.max(0) + band + 3)
    # narrow band: voxels within `band` of an occupied voxel
    occ = np.unique(ijk, axis=0)
    offs = np.stack(np.meshgrid(*[np.arange(-band, band + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    offs = offs[np.linalg.norm(offs, axis=1) <= band + 0.5]
    lin = np.ravel_multi_index(occ.T, shape)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    cand = np.unique((lin[:, None] + (offs @ strides)[None, :]).ravel())
    vox = np.stack(np.unravel_index(cand, shape), -1)
    centres = lo + (vox + 0.5) * voxel
    tree = cKDTree(P)
    F = np.full(shape, band * voxel, np.float32)
    known = np.zeros(shape, bool)
    chunk = 500_000
    for a in range(0, len(centres), chunk):
        c = centres[a:a + chunk]
        d, idx = tree.query(c, k, distance_upper_bound=max_dist, workers=-1)
        valid = np.isfinite(d)
        idx = np.where(valid, idx, 0)
        sd = np.einsum("nki,nki->nk", N[idx], c[:, None, :] - P[idx])
        w = np.where(valid, np.exp(-(d / (voxel * 1.5)) ** 2), 0.0)
        ws = w.sum(1)
        ok = ws > 1e-6
        val = np.full(len(c), band * voxel, np.float32)
        val[ok] = (w * sd).sum(1)[ok] / ws[ok]
        v = vox[a:a + chunk]
        F[v[:, 0], v[:, 1], v[:, 2]] = val
        known[v[ok, 0], v[ok, 1], v[ok, 2]] = True
    signed_distance.known = known          # read by mesh_points (keeps the 3-tuple API)
    return F, lo, voxel


def marching_cubes(F, lo, voxel, known=None):
    """Isosurface at 0. With `known`, triangles on an edge to an unknown voxel (the band's phantom back skin) are dropped."""
    from pyqtgraph.functions import isosurface
    verts, faces = isosurface(F, 0.0)
    verts, faces = np.asarray(verts), np.asarray(faces, np.int64)
    if known is not None:
        a = np.floor(verts).astype(np.int64); b = np.ceil(verts).astype(np.int64)
        hi = np.array(known.shape) - 1
        a = np.clip(a, 0, hi); b = np.clip(b, 0, hi)
        ok_v = known[a[:, 0], a[:, 1], a[:, 2]] & known[b[:, 0], b[:, 1], b[:, 2]]
        faces = faces[ok_v[faces].all(1)]
    # isosurface returns vertices in voxel index units (corner-based); field samples are voxel centres
    return lo + (verts + 0.5) * voxel, faces


def weld(V, Fc, tol=1e-6):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Fc = inv.ravel()[Fc]
    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])]
    return V[first], Fc


def largest_components(V, Fc, min_faces=200, min_frac=0.02):
    """Drop connected pieces smaller than max(min_faces, min_frac * largest piece)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.r_[Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    _, lab = connected_components(g, directed=False)
    fl = lab[Fc[:, 0]]
    cnt = np.bincount(fl)
    keepf = cnt[fl] >= max(min_faces, min_frac * cnt.max())
    Fc = Fc[keepf]
    used = np.unique(Fc)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[Fc]


def drop_far(V, Fc, P, max_dist):
    """Drop triangles whose centre is farther than max_dist from every point (the band's phantom back skin)."""
    d, _ = cKDTree(P).query(V[Fc].mean(1), distance_upper_bound=max_dist, workers=-1)
    return Fc[np.isfinite(d)]


def orient(V, Fc, P, N):
    """Flip triangles whose normal disagrees with the nearest point normal (outward = towards the scanner)."""
    fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    _, i = cKDTree(P).query(V[Fc].mean(1), workers=-1)
    flip = np.einsum("ij,ij->i", fn, N[i]) < 0
    if flip.mean() > 0.5:                          # marching cubes is consistent; flip all together
        Fc = Fc[:, [0, 2, 1]]
    return Fc


def fill_holes(V, Fc, max_edges=60):
    """Close boundary loops of up to max_edges edges with a fan around the loop centroid (a new vertex).
    Big openings (the unscanned bottom, real gaps) stay open."""
    e = np.r_[Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]
    key = np.minimum(e[:, 0], e[:, 1]) * len(V) + np.maximum(e[:, 0], e[:, 1])
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    b = e[cnt[inv] == 1]                         # boundary half-edges, in face winding order
    nxt = {}
    for a, c in b:
        nxt.setdefault(int(a), []).append(int(c))
    if any(len(v) > 1 for v in nxt.values()):   # pinched boundary vertices: skip those loops
        nxt = {k: v for k, v in nxt.items() if len(v) == 1}
    nxt = {k: v[0] for k, v in nxt.items()}
    seen, newV, newF = set(), [], []
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur in nxt and cur not in seen and len(loop) <= max_edges:
            seen.add(cur); loop.append(cur); cur = nxt[cur]
        if cur != start or len(loop) < 3 or len(loop) > max_edges:
            continue
        ci = len(V) + len(newV)
        newV.append(V[loop].mean(0))
        L = np.array(loop)
        newF.append(np.c_[np.roll(L, -1), L, np.full(len(L), ci)])   # reversed boundary direction = same winding
    if not newV:
        return V, Fc
    return np.vstack([V, newV]), np.vstack([Fc, *newF])


def fill_marker_holes(V, Fc, markers, radii=None, margin=0.5, max_edges=120):
    """Fill the mesh holes that retro-reflective markers leave: a hole whose boundary vertices all lie within radius +
    `margin` mm of a marker is closed with a fan to the loop's centroid.
    V, Fc: vertices (N, 3) in mm and faces (M, 3). markers: (K, 3) centres in V's frame. radii: (K,) mm per marker, None
    = 1.5 for all (3 mm markers; 3.0 suits 6 mm ones). max_edges: longer boundary loops are too large to be marker holes
    and stay open.
    -> (V, Fc) with the holes filled. Raises ValueError when radii and markers differ in length."""
    markers = np.asarray(markers, float).reshape(-1, 3)
    if len(markers) == 0 or len(Fc) == 0:
        return V, Fc

    if radii is None:
        radii = np.full(len(markers), 1.5)
    radii = np.asarray(radii, float).ravel()
    if len(radii) != len(markers):
        raise ValueError("radii must have one entry per marker")

    thresholds = radii + margin          # (K,)

    # Build boundary half-edges and collect loops (same logic as fill_holes)
    e = np.r_[Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]
    key = np.minimum(e[:, 0], e[:, 1]) * len(V) + np.maximum(e[:, 0], e[:, 1])
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    b = e[cnt[inv] == 1]
    nxt = {}
    for a, c in b:
        nxt.setdefault(int(a), []).append(int(c))
    nxt = {k: v[0] for k, v in nxt.items() if len(v) == 1}

    seen, newV, newF = set(), [], []
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur in nxt and cur not in seen and len(loop) <= max_edges:
            seen.add(cur); loop.append(cur); cur = nxt[cur]
        if cur != start or len(loop) < 3 or len(loop) > max_edges:
            continue

        # Check whether every boundary vertex is close enough to some marker
        pts = V[loop]                              # (L, 3)
        # distance from each boundary vertex to each marker
        diff = pts[:, None, :] - markers[None, :, :]   # (L, K, 3)
        dists = np.linalg.norm(diff, axis=2)            # (L, K)
        # each vertex must be within threshold of its nearest matching marker
        close = (dists <= thresholds[None, :]).any(1)  # (L,) – at least one marker close enough
        if not close.all():
            continue

        # the fan's centre is the loop's centroid
        centroid = pts.mean(0)

        ci = len(V) + len(newV)
        newV.append(centroid)
        L = np.array(loop)
        newF.append(np.c_[np.roll(L, -1), L, np.full(len(L), ci)])

    if not newV:
        return V, Fc
    return np.vstack([V, newV]), np.vstack([Fc, *newF])


def taubin(V, Fc, iters=10, lam=0.5, mu=-0.53):
    """Volume-preserving Laplacian smoothing (umbrella operator); boundary vertices stay put."""
    from scipy.sparse import coo_matrix, diags
    e = np.r_[Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    W = diags(1.0 / np.maximum(deg, 1)) @ A
    es = np.sort(e, 1); u, c = np.unique(es, axis=0, return_counts=True)
    fixed = np.zeros(len(V), bool); fixed[u[c == 1].ravel()] = True
    V = V.copy()
    for _ in range(iters):
        for f in (lam, mu):
            d = W @ V - V
            d[fixed] = 0
            V += f * d
    return V


def safe_voxel(P, voxel, band=3, max_voxels=MAX_VOXELS):
    """The finest voxel size not above `voxel` whose grid over P fits in `max_voxels`, so a large scan cannot exhaust memory."""
    size = np.ptp(P, axis=0) if len(P) else np.zeros(3)
    while np.prod(size / voxel + 2 * band + 5) > max_voxels:
        voxel *= 1.05
    return voxel


def mesh_points(P, origins, voxel=0.5, band=3, k_normals=16, min_faces=200, smooth=10, max_gap=None, fill_max=0,
                normal_radius=2.0):
    """Open mesh (V, Fc) of a point cloud; holes in the data stay open. max_gap (mm): triangles farther than this from
    every point are dropped (default band * voxel). fill_max: holes of up to this many edges are closed with a fan (0 =
    off; filling can roughen flat faces). smooth: Taubin iterations."""
    voxel = safe_voxel(P, voxel, band)
    N, _ = estimate_normals(P, origins, k_normals, radius=normal_radius)
    F, lo, voxel = signed_distance(P, N, voxel=voxel, band=band)
    V, Fc = marching_cubes(F, lo, voxel, signed_distance.known)
    V, Fc = weld(V, Fc, tol=voxel * 1e-3)
    Fc = drop_far(V, Fc, P, max_gap or band * voxel)
    V, Fc = largest_components(V, Fc, min_faces)
    Fc = orient(V, Fc, P, N)
    if fill_max:
        V, Fc = fill_holes(V, Fc, fill_max)
    if smooth:
        V = taubin(V, Fc, smooth)
    return V, Fc


def poisson_surface(P, N, voxel=0.5, pad=6):
    """Closed surface from oriented points (Kazhdan's Poisson reconstruction, solved with FFTs on a dense grid).

    The normals are splatted into a vector field (divided by the local point density, so overlapping scans do not
    count twice); the indicator function chi whose gradient best matches it solves laplace(chi) = div(field), which is
    diagonal in Fourier space. The surface is chi's level at the points (median). Noise averages out in the solve, so
    no smoothing is added.
    Returns (V, F) in mm, closed, outward-facing.
    """
    P = np.asarray(P, float); N = np.asarray(N, float)
    lo = P.min(0) - pad * voxel
    chi = gpu.run(_poisson_chi, P, N, lo, voxel, pad)
    V, Fc = marching_cubes(-chi, lo - 0.5 * voxel, voxel)      # chi is sampled at grid nodes, not voxel centres
    V, Fc = weld(V, Fc, tol=voxel * 1e-3)
    V, Fc = largest_components(V, Fc, min_faces=200, min_frac=0.1)      # small blobs from stray points
    t = V[Fc]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:     # signed volume: face outward
        Fc = Fc[:, [0, 2, 1]]
    return V, Fc


def _poisson_chi(xp, P, N, lo, voxel, pad):
    """The indicator function of poisson_surface on its grid, zero at the surface: on the GPU (xp = cupy) or the CPU."""
    import scipy.fft as sfft
    if xp is np:
        from scipy.ndimage import gaussian_filter, map_coordinates
        fftn, ifftn = (lambda a: sfft.fftn(a, workers=-1)), (lambda a: sfft.ifftn(a, workers=-1))
    else:
        from cupyx.scipy.ndimage import gaussian_filter, map_coordinates
        fftn, ifftn = xp.fft.fftn, xp.fft.ifftn
    shape = tuple(sfft.next_fast_len(int(s)) for s in np.ceil((P.max(0) + pad * voxel - lo) / voxel).astype(int) + 2)
    P, N, lo = xp.asarray(P), xp.asarray(N), xp.asarray(lo)
    g = (P - lo) / voxel
    i = xp.floor(g).astype(xp.int64)
    f = g - i
    size = int(np.prod(shape))
    W = xp.zeros(size, xp.float32)
    field = xp.zeros((3, size), xp.float32)
    for d in np.ndindex(2, 2, 2):
        w = (f[:, 0] if d[0] else 1 - f[:, 0]) * (f[:, 1] if d[1] else 1 - f[:, 1]) * (f[:, 2] if d[2] else 1 - f[:, 2])
        idx = ((i[:, 0] + d[0]) * shape[1] + (i[:, 1] + d[1])) * shape[2] + (i[:, 2] + d[2])
        W += xp.bincount(idx, w, size).astype(xp.float32)
        for k in range(3):
            field[k] += xp.bincount(idx, w * N[:, k], size).astype(xp.float32)
    density = gaussian_filter(W.reshape(shape), 1.0)
    del W
    field = field.reshape(3, *shape) / xp.maximum(density, 1e-3)[None]
    del density
    freq = [xp.asarray(2 * np.pi * sfft.fftfreq(s).astype(np.float32)) for s in shape]
    wx, wy, wz = xp.meshgrid(*freq, indexing="ij", sparse=True)
    div = xp.zeros(shape, xp.complex64)
    for k, wk in enumerate((wx, wy, wz)):
        div += 1j * xp.sin(wk) * fftn(field[k])
    del field
    lap = (2 * xp.cos(wx) - 2) + (2 * xp.cos(wy) - 2) + (2 * xp.cos(wz) - 2)
    lap[0, 0, 0] = 1
    div /= lap
    chi = ifftn(div).real * voxel
    del div
    chi -= xp.median(map_coordinates(chi, ((P - lo) / voxel).T, order=1))
    return gpu.cpu(chi)


def solid_mesh(P, origins, voxel=0.5, normal_radius=2.0, k_normals=16, extra=None):
    """Closed mesh of a scan. extra = (points, normals) added as they are, e.g. a floor where the object stood."""
    N, _ = estimate_normals(P, origins, k_normals, radius=normal_radius)
    if extra is not None and len(extra[0]):
        P, N = np.vstack([P, extra[0]]), np.vstack([N, extra[1]])
    return poisson_surface(P, N, voxel=safe_voxel(P, voxel, band=6, max_voxels=POISSON_MAX_VOXELS))


def read_ply(path):
    """A binary PLY point cloud (as the app writes it) -> (N,3) points, float."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        n = int([l for l in head.decode().split("\n") if l.startswith("element vertex")][0].split()[-1])
        return np.frombuffer(f.read(n * 12), np.float32).reshape(-1, 3).astype(float)


def read_stl(path):
    """Binary or ASCII STL -> (V, F) with shared vertices welded."""
    with open(path, "rb") as f:
        data = f.read()
    n = int(np.frombuffer(data[80:84], "<u4")[0]) if len(data) >= 84 else -1
    if n >= 0 and len(data) == 84 + 50 * n:
        rec = np.frombuffer(data[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n)
        tri = rec["v"].astype(float)
    else:
        words = data.decode("ascii", "replace").split()
        tri = np.array([[float(words[i + 1]), float(words[i + 2]), float(words[i + 3])]
                        for i, w in enumerate(words) if w == "vertex"]).reshape(-1, 3, 3)
    if len(tri) == 0:
        raise ValueError(f"{os.path.basename(path)} holds no triangles")
    V = tri.reshape(-1, 3)
    F = np.arange(len(V)).reshape(-1, 3)
    return weld(V, F, tol=1e-4)


def write_stl(path, V, Fc):
    tri = V[Fc].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(Fc), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n; rec["v"] = tri
    with open(path, "wb") as f:
        f.write(b"scandalous binary STL".ljust(80, b" "))
        f.write(np.uint32(len(Fc)).tobytes())
        f.write(rec.tobytes())


def write_ply_mesh(path, V, Fc, colors=None):
    """Binary PLY mesh; `colors` (Nx3 uint8, one per vertex) adds red/green/blue vertex properties."""
    rgb = "property uchar red\nproperty uchar green\nproperty uchar blue\n" if colors is not None else ""
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\n"
                 f"property float z\n{rgb}element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        if colors is None:
            f.write(np.asarray(V, "<f4").tobytes())
        else:
            rec = np.zeros(len(V), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
            rec["p"] = V; rec["c"] = colors
            f.write(rec.tobytes())
        rec = np.zeros(len(Fc), dtype=[("n", "u1"), ("i", "<i4", 3)]); rec["n"] = 3; rec["i"] = Fc
        f.write(rec.tobytes())
