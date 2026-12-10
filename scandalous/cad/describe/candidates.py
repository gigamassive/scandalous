# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The candidates: every region of every face that is not flat, and the pictures and readings the recogniser is shown."""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from scandalous.cad.describe.body import CELL, FACES, MIN_AREA, OPPOSITE, PROUD, DENT, STEP, _cells, _face_points

__all__ = ["Candidate", "candidates", "candidate_at", "painted_cells", "region_reading", "candidate_in",
           "note_image", "face_images", "colour_images", "projections", "picture"]


@dataclass
class Candidate:
    id: int
    face: str
    sort: str                   # "in": dent or opening; "out": island
    a: tuple                    # extent along the face's x, mm from its centre
    b: tuple
    area: float
    roundness: float            # 1 = a disc
    depth: float                # how far below (in) or above (out) the face, mm
    empty: float                # share of its cells where nothing was seen at all
    edge: bool                  # reaches the edge of the face
    through: bool = False       # the opposite face is open at the same place
    same_as: list = field(default_factory=list)     # candidates on other faces that are the same thing
    mask: np.ndarray = None
    flat_top: float = 0.0       # islands: share of it within 0.3 mm of its top (1 = a flat-topped block)
    note: int = 0               # the user's note whose painted region this is (0: found by the search)
    inside: int = 0             # the candidate it lies in (a hole in the floor of a pocket), 0 = on the face itself

    def hint(self):
        if self.note:
            where = " inside candidate %d" % self.inside if self.inside else ""
            return "painted by the user for note %d%s: %s" % (
                self.note, where, "stands above what is around it" if self.sort == "out" else
                "nothing seen there" if self.empty > 0.7 else "deeper than what is around it")
        if self.sort == "out":
            return "island"
        if self.through:
            return "opening straight through"
        if self.empty > 0.7:
            return "nothing seen (opening, or hidden from the scanner)"
        return "notch or step in from the edge" if self.edge else "dent"

    def row(self):
        return {"id": self.id, "face": self.face, "what": self.hint(), "size": [round(float(self.a[1] - self.a[0]), 1),
                round(float(self.b[1] - self.b[0]), 1)], "centre": [round(float(sum(self.a)) / 2, 1), round(float(sum(self.b)) / 2, 1)],
                "depth": round(self.depth, 2), "flat_top": round(self.flat_top, 2), "seen": round(1 - self.empty, 2), "roundness": round(self.roundness, 2), "reaches_edge": self.edge,
                "same_as": self.same_as, **({"note": self.note, "inside": self.inside} if self.note else {})}


def _split_levels(lab, n, D, min_area):
    """Islands that stand at more than one level, split where the wall between the levels is: the steps of a stair
    are one island each, and so is a post that stands against a block. A dome or a cone has no such wall all the way
    across and stays whole. -> (labels, count)."""
    h = np.where(lab > 0, -np.nan_to_num(D), np.nan)
    hi = ndimage.maximum_filter(np.where(lab > 0, h, -np.inf), 3)
    lo = ndimage.minimum_filter(np.where(lab > 0, h, np.inf), 3)
    level = (lab > 0) & (hi - lo < STEP)                    # cells away from any wall
    out, count = np.zeros_like(lab), 0
    for k in range(1, n + 1):
        r = lab == k
        sub, m = ndimage.label(r & level)
        big = [j for j in range(1, m + 1) if (sub == j).sum() * CELL * CELL >= min_area]
        tops = [float(np.median(h[sub == j])) for j in big]
        if len(big) < 2 or max(tops) - min(tops) < STEP:    # one level (or one curved thing): left as it is
            out[r] = count + 1; count += 1
            continue
        keep = np.isin(sub, big)
        near = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        grown = sub[near[0], near[1]]                       # the wall's own cells go to the level nearest them
        for j in big:
            count += 1
            out[r & (grown == j)] = count
    return out, count


def candidates(P, body, min_area=MIN_AREA):
    """Every region of every face that is not flat, largest first within a face. P is not used beyond the body's own
    points; it is in the signature so a caller can pass a different cloud later (the left-over, for a second look)."""
    out = []
    grow = np.ones((3, 3), bool)
    for f in body.faces.values():
        empty = np.isnan(f.D)
        dent = f.valid & ~empty & (np.nan_to_num(f.D) > DENT)
        dent = ndimage.binary_opening(dent, grow)                               # a lone deep cell is a gap in the sweep
        dent = ndimage.binary_fill_holes(ndimage.binary_closing(dent, grow)) & f.valid      # with the unseen floor inside it
        void = f.valid & empty & ~dent                                                      # nothing seen, and no rim around it
        void = ndimage.binary_opening(void, grow)                                           # thin gaps in the sweep are not openings
        for sort, m in (("in", dent | void), ("out", f.valid & ~empty & (np.nan_to_num(f.D) < -PROUD))):
            lab, n = ndimage.label(m if sort != "out" else ndimage.binary_opening(m, grow))   # a thread of noise joins nothing
            if sort == "out":
                lab, n = _split_levels(lab, n, f.D, min_area)
            for k in range(1, n + 1):
                r = lab == k
                area = r.sum() * CELL * CELL
                if area < min_area:
                    continue
                ib, ia = np.nonzero(r)
                a = (ia.min() * CELL - f.sa / 2, (ia.max() + 1) * CELL - f.sa / 2)
                b = (ib.min() * CELL - f.sb / 2, (ib.max() + 1) * CELL - f.sb / 2)
                seen = r & ~empty
                depth = float(np.percentile(np.abs(f.D[seen]), 90)) if seen.sum() > 3 else float("nan")
                near_edge = ndimage.binary_dilation(r, grow, iterations=2) & ~f.valid
                out.append(Candidate(0, f.name, sort, a, b, float(area),
                                     float(area / (np.pi / 4 * max(a[1] - a[0], b[1] - b[0]) ** 2)), depth,
                                     float((r & empty).sum() / r.sum()), bool(near_edge.any()), mask=r))
    for c in out:
        if c.sort == "out":
            h = -body.faces[c.face].D[c.mask]
            h = h[np.isfinite(h)]
            c.flat_top = float(np.mean(h > np.percentile(h, 97) - 0.3)) if len(h) else 0.0
    for c in out:                                                              # open on the far side too?
        opp = body.faces.get(OPPOSITE.get(c.face))
        if c.sort == "in" and opp is not None and c.empty > 0.5:
            far = np.isnan(opp.D)[:, ::-1]                                     # the opposite face's x runs the other way
            f = body.faces[c.face]
            fa, fb, dep = _face_points(body, f, c, pad=1.0)
            walls = ((dep > 0.6 * f.half) & (dep < 1.4 * f.half)).sum()         # a cut straight through has walls half-way in
            c.through = bool(far[c.mask].mean() > 0.5 and walls >= 10)
    out.sort(key=lambda c: (FACES.index(c.face), -c.area))
    for i, c in enumerate(out):
        c.id = i + 1
    boxes = [_box3(body, c) for c in out]
    for i, c in enumerate(out):
        for j, d in enumerate(out):
            if i != j and c.face != d.face and np.all(boxes[i][0] < boxes[j][1] - 0.5) and \
                    np.all(boxes[j][0] < boxes[i][1] - 0.5):
                c.same_as.append(d.id)
    return out


def candidate_at(body, cands, face, a, b, sort="in", reach=4.0, claimed=()):
    """A place the recogniser (or the user) points at where the search found nothing: too small or too faint to be a
    candidate on its own. Looks within `reach` mm of (a, b) on `face` with a lower bar, and adds what it finds to
    `cands` under a new number. A place that lies on a candidate of that sort gives that candidate, unless its number
    is in `claimed` (it is already named as something else: a countersink is not also the hole in its floor).
    -> the Candidate, or None when the face is flat and fully seen there."""
    f = body.faces.get(face)
    if f is None:
        return None
    nb, na = f.D.shape
    bb, aa = np.mgrid[:nb, :na]
    ca, cb = (aa + 0.5) * CELL - f.sa / 2, (bb + 0.5) * CELL - f.sb / 2
    dist = np.hypot(ca - a, cb - b)
    near = dist < reach
    here = [(float(dist[c.mask].min()), c) for c in cands
            if c.face == face and c.sort == sort and c.mask is not None and c.id not in claimed]
    here = [x for x in here if x[0] < 1.5]
    if here:                                                                    # the place is on a candidate already:
        return min(here, key=lambda x: x[0])[1]                                 # that is the thing meant
    d = np.nan_to_num(f.D)
    m = near & ((np.isnan(f.D) | (d > DENT / 2)) if sort == "in" else (~np.isnan(f.D) & (d < -PROUD / 2)))
    for c in cands:                                                            # not what is already a candidate
        if c.face == face:
            m &= ~c.mask
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    k = min(range(1, n + 1), key=lambda i: np.hypot(ca[lab == i] - a, cb[lab == i] - b).min())
    r = lab == k
    if r.sum() * CELL * CELL < 1.0:
        return None
    ib, ia = np.nonzero(r)
    seen = r & ~np.isnan(f.D)
    ra = (ia.min() * CELL - f.sa / 2, (ia.max() + 1) * CELL - f.sa / 2)
    rb = (ib.min() * CELL - f.sb / 2, (ib.max() + 1) * CELL - f.sb / 2)
    c = Candidate(max([x.id for x in cands], default=0) + 1, face, sort, ra, rb, float(r.sum() * CELL * CELL),
                  float(r.sum() * CELL * CELL / (np.pi / 4 * max(ra[1] - ra[0], rb[1] - rb[0]) ** 2)),
                  float(np.percentile(np.abs(f.D[seen]), 90)) if seen.sum() > 3 else float("nan"),
                  float((r & np.isnan(f.D)).sum() / r.sum()), False, mask=r)
    cands.append(c)
    return c


def painted_cells(f, fa, fb, r):
    """The cells of face f within r mm of the painted points (fa, fb: their place on the face). -> bool map like f.D."""
    nb, na = f.D.shape
    ia, ib = _cells(f, np.asarray(fa, float), np.asarray(fb, float))
    ok = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
    m = np.zeros((nb, na), bool)
    m[ib[ok], ia[ok]] = True
    if not m.any():
        return m
    return ndimage.distance_transform_edt(~m) * CELL <= max(r, CELL)


def region_reading(body, cands, face, mask):
    """What the scan shows in a painted region of a face. -> dict: a, b (extent, mm from the face's centre), depth
    (lowest and highest level below the face, None when nothing was seen), unseen (share of cells), ground (the level
    just around it) and on: [(candidate id, share of the region inside it)]."""
    f = body.faces[face]
    ib, ia = np.nonzero(mask)
    d = f.D[mask]
    seen = np.isfinite(d)
    ring = ndimage.binary_dilation(mask, iterations=int(3 / CELL)) & ~ndimage.binary_dilation(mask, iterations=2)
    g = f.D[ring & np.isfinite(f.D)]
    on = [(c.id, float((mask & c.mask).sum() / mask.sum())) for c in cands if c.face == face and c.mask is not None]
    return {"a": (ia.min() * CELL - f.sa / 2, (ia.max() + 1) * CELL - f.sa / 2),
            "b": (ib.min() * CELL - f.sb / 2, (ib.max() + 1) * CELL - f.sb / 2),
            "depth": (float(np.percentile(d[seen], 5)), float(np.percentile(d[seen], 95))) if seen.sum() > 3 else None,
            "unseen": float(1 - seen.mean()), "ground": float(np.median(g)) if len(g) >= 10 else 0.0,
            "on": sorted([o for o in on if o[1] > 0.2], key=lambda o: -o[1])}


def candidate_in(body, cands, face, mask, note):
    """A region the user painted on `face` for note `note` becomes a candidate when the scan there is not level with
    what is around it: deeper or unseen (a hole in the floor of a pocket, which the search takes as part of the
    pocket), or standing out. It is added to `cands` under a new number. -> the Candidate, or None when the region is
    level with its surroundings (the note is then about whatever it was painted on)."""
    f = body.faces.get(face)
    if f is None or mask is None or not mask.any():
        return None
    for c in cands:                                                            # this note's region is already there
        if c.note == note and c.face == face:
            return c
    g = region_reading(body, cands, face, mask)["ground"]
    d = np.nan_to_num(f.D)
    deep = mask & f.valid & (np.isnan(f.D) | (d > g + DENT / 2))              # a face's rounded edge is not a feature
    high = mask & f.valid & ~np.isnan(f.D) & (d < g - PROUD)
    sort, m = ("in", deep) if deep.sum() >= high.sum() else ("out", high)
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    r = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    if r.sum() * CELL * CELL < 1.0 or r.sum() < 0.3 * mask.sum():
        return None
    ib, ia = np.nonzero(r)
    seen = r & ~np.isnan(f.D)
    ra = (ia.min() * CELL - f.sa / 2, (ia.max() + 1) * CELL - f.sa / 2)
    rb = (ib.min() * CELL - f.sb / 2, (ib.max() + 1) * CELL - f.sb / 2)
    parent = max((c for c in cands if c.face == face and c.sort == sort and c.mask is not None and not c.note),
                 key=lambda c: (r & c.mask).sum(), default=None)
    inside = parent.id if parent is not None and (r & parent.mask).sum() > 0.5 * r.sum() else 0
    c = Candidate(max([x.id for x in cands], default=0) + 1, face, sort, ra, rb, float(r.sum() * CELL * CELL),
                  float(r.sum() * CELL * CELL / (np.pi / 4 * max(ra[1] - ra[0], rb[1] - rb[0]) ** 2)),
                  float(np.percentile(np.abs(f.D[seen]), 90)) if seen.sum() > 3 else float("nan"),
                  float((r & np.isnan(f.D)).sum() / r.sum()), False, mask=r, note=note, inside=inside)
    cands.append(c)
    return c


def note_image(body, cands, face, mask, title, pad=10.0, px=760):
    """A close look at the scan where the user painted: the face's depth map around the region, coloured by depth on
    the region's own scale (yellow = highest, through green, to dark purple = deepest; black = nothing seen), with the
    painted region outlined in magenta and the candidates there numbered. -> (BGR image, lowest, highest level in mm
    below the face)."""
    f = body.faces[face]
    nb, na = f.D.shape
    ib, ia = np.nonzero(mask)
    k = int(pad / CELL)
    b0, b1, a0, a1 = max(ib.min() - k, 0), min(ib.max() + k + 1, nb), max(ia.min() - k, 0), min(ia.max() + k + 1, na)
    D = f.D[b0:b1, a0:a1]
    lo, hi = (float(np.nanmin(D)), float(np.nanmax(D))) if np.isfinite(D).any() else (0.0, 1.0)
    t = np.clip((hi - np.nan_to_num(D, nan=hi)) / max(hi - lo, 0.2), 0, 1)
    img = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    img[np.isnan(D)] = (0, 0, 0)
    z = max(px // max(D.shape), 2)
    img = cv2.resize(img[::-1], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    edge = cv2.resize(mask[b0:b1, a0:a1][::-1].astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    cv2.drawContours(img, cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 0, 255), 2)
    for c in cands:
        ca, cb = (sum(c.a) / 2 + f.sa / 2) / CELL, (sum(c.b) / 2 + f.sb / 2) / CELL
        if c.face == face and a0 <= ca < a1 and b0 <= cb < b1:
            at = (int((ca - a0) * z) - 10, int((b1 - cb) * z) + (30 if c.note else 8))    # clear of the one it is in
            cv2.putText(img, str(c.id), at, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, str(c.id), at, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    img = cv2.copyMakeBorder(img, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img, lo, hi


def _box3(body, c):
    """The candidate's bounding box in body coordinates."""
    f = body.faces[c.face]
    d0, d1 = (-c.depth, 0.0) if c.sort == "out" else (0.0, 2 * f.half if c.through else (c.depth if c.depth == c.depth else 2.0))
    pts = np.array([f.a * a + f.b * b + f.n * (f.half - d) for a in c.a for b in c.b for d in (d0, d1)])
    return pts.min(0), pts.max(0)


def face_images(body, cands, max_px=1400):
    """One picture per face: its depth map with every candidate numbered. -> [(face name, BGR image)].
    Grey: flat face. Dark grey band: the face's edges (not searched). Black: nothing was seen there.
    Blue: below the face (darker = deeper than 2 mm). Orange to yellow: standing out of the face, brighter = higher."""
    out = []
    for f in body.faces.values():
        D = f.D
        k = int(np.clip(max_px // max(D.shape), 3, 12))
        img = np.full(D.shape + (3,), 150, np.uint8)
        img[np.isnan(D)] = (25, 25, 25)
        d = np.nan_to_num(D)
        img[d > DENT] = (190, 110, 50)
        img[d > 2.0] = (140, 60, 20)
        up = (d < -PROUD) & ~np.isnan(D)
        if up.any():                                                           # the higher, the brighter
            t = np.clip(-d[up] / max(float(-d[up].min()), 1e-6), 0, 1)[:, None]
            img[up] = ((1 - t) * np.array([30, 80, 150]) + t * np.array([120, 235, 255])).astype(np.uint8)
        img[~f.valid & ~np.isnan(D)] = (95, 95, 95)
        img = cv2.resize(img[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        for c in cands:
            if c.face == f.name and c.note:                                    # what the user painted, outlined
                edge = cv2.resize(c.mask[::-1].astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
                cv2.drawContours(img, cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 0, 255), 2)
        for c in cands:
            if c.face == f.name:
                x = int((sum(c.a) / 2 + f.sa / 2) / CELL * k) - 10
                y = int((f.sb / 2 - sum(c.b) / 2) / CELL * k) + 8
                cv2.putText(img, str(c.id), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(img, str(c.id), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 255, 90), 2)
        img = cv2.copyMakeBorder(img, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(img, "face %s  %.1f x %.1f mm" % (f.name, f.sa, f.sb), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)
        out.append((f.name, img))
    return out


def colour_images(body, P, rgb, seen, max_px=1400):
    """The part's own colours, one picture per face, laid out like the faces' depth maps (same axes and size, so a
    place in one is the same place in the other). P: the scan's points in the board frame, rgb: their colours (RGB,
    0..255), seen: which of them a colour frame saw. Each cell is the mean colour of the outermost points there; dark
    grey where no colour was seen. -> [(face name, BGR image)]; [] when the scan has no colour."""
    seen = np.asarray(seen, bool)
    if not seen.any():
        return []
    Q, C = body.local(np.asarray(P, float)[seen]), np.asarray(rgb, float)[seen][:, ::-1]
    out = []
    for f in body.faces.values():
        nb, na = f.D.shape
        fa, fb, dep = Q @ f.a, Q @ f.b, f.half - Q @ f.n
        ia, ib = _cells(f, fa, fb)
        m = (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
        m[m] = np.abs(dep[m] - np.nan_to_num(f.D[ib[m], ia[m]], nan=1e9)) < 0.8      # the surface this face's map shows
        acc, n = np.zeros((nb, na, 3)), np.zeros((nb, na))
        np.add.at(acc, (ib[m], ia[m]), C[m])
        np.add.at(n, (ib[m], ia[m]), 1)
        img = np.where(n[..., None] > 0, acc / np.maximum(n, 1)[..., None], 40).astype(np.uint8)
        k = int(np.clip(max_px // max(nb, na), 3, 12))
        img = cv2.resize(img[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        img = cv2.copyMakeBorder(img, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(img, "face %s in colour  %.1f x %.1f mm" % (f.name, f.sa, f.sb), (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1)
        if n.sum() > 0.02 * n.size:                                            # a face the colour pass never saw says nothing
            out.append((f.name, img))
    return out


def projections(body, px=1000):
    """The scan seen straight through from the front, the side and above (brighter = more points along the line of
    sight), side by side: outlines and through cuts show as they would on a drawing. -> BGR image."""
    Q = body.Q
    k = (px - 40) / float(max(body.size))
    tiles = []
    for name, (i, j) in (("from the front (x across, z up)", (0, 2)), ("from the side (y across, z up)", (1, 2)),
                         ("from above (x across, y up)", (0, 1))):
        a, b = Q[:, i], Q[:, j]
        x = ((a - a.min()) * k + 20).astype(int)
        y = ((b.max() - b) * k + 40).astype(int)
        img = np.zeros((y.max() + 20, x.max() + 20), np.float32)
        np.add.at(img, (y, x), 1.0)
        img = np.clip(img / max(np.percentile(img[img > 0], 90), 1) * 200, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 255), 1)
        tiles.append(img)
    h = max(t.shape[0] for t in tiles)
    return np.hstack([cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles])


def picture(body, cands, path):
    """The faces' depth maps side by side with every candidate numbered, written to `path`."""
    tiles = [img for _, img in face_images(body, cands)]
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)) for t in tiles]
    cv2.imwrite(path, np.hstack(tiles))
