"""Step 7: vector map features from PDF drawing objects (no rasterisation).

Handles the ways CAD/GIS/print drivers write geometry:
  * plain strokes (solid or with a PDF dash pattern)            -> line work
  * "wide polylines" written as filled triangle strips (AutoCAD)  -> centre-lines
  * dashes exploded into separate small fills/strokes             -> re-joined lines
  * fills (with holes), outline-only closed paths                 -> polygons
  * areas tessellated into thousands of triangles (Ghostscript)   -> dissolved polygons
  * point symbols = small multi-part groups (block inserts)       -> symbol instances
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import linemerge

from .common import (Item, LogFn, Rect, color_sim, is_near_white, noop_log, path_length, rect_center, rect_hit,
                     rect_size, rect_union, ring_area)


# =============================================================================================
# data
# =============================================================================================
@dataclass
class Piece:
    seq: int
    coords: np.ndarray            # N x 2 page coords
    width: float
    gid: int
    src: str = "stroke"           # stroke | fill (centre-line of a thin fill)


@dataclass
class StyleGroup:
    gid: int
    key: tuple
    layer: str
    fill: Optional[str]
    stroke: Optional[str]
    width: float
    dashes: Optional[tuple]
    fill_op: float
    stroke_op: float
    items: List[Item] = field(default_factory=list)
    areas: List[Tuple[Polygon, bool, List[Item]]] = field(default_factory=list)   # (poly, thin, items)
    pieces: List[Piece] = field(default_factory=list)
    mesh: bool = False
    strip_width: float = 0.0          # median width of strip/stroke line work
    lines: List[LineString] = field(default_factory=list)
    gap_tol: float = 0.0
    dashed_pieces: bool = False       # dashes exploded into separate pieces
    dash_pattern: Tuple[float, float] = (0.0, 0.0)

    @property
    def color(self) -> Optional[str]:
        if self.fill and not is_near_white(self.fill):
            return self.fill
        return self.stroke or self.fill

    @property
    def line_color(self) -> Optional[str]:
        return self.stroke if (self.stroke and not self.fill) else (self.fill or self.stroke)

    @property
    def line_width(self) -> float:
        if self.strip_width > 0:
            return self.strip_width
        return self.width

    @property
    def is_dashed(self) -> bool:
        return bool(self.dashes) or self.dashed_pieces

    def desc(self) -> str:
        parts = []
        if self.fill:
            parts.append(f"fill {self.fill}")
        if self.stroke:
            parts.append(f"line {self.stroke} {self.width:.2f}pt")
        if self.is_dashed:
            parts.append("dashed")
        if self.layer:
            parts.append(f"CAD layer '{self.layer}'")
        return ", ".join(parts)


@dataclass
class SymbolCand:
    items: List[Item]
    rect: Rect
    layer: str
    center: Tuple[float, float] = (0.0, 0.0)
    desc: object = None
    entry: int = 0                    # matched legend entry idx (0 = none)
    score: float = 0.0
    second: Tuple[int, float] = (0, 0.0)
    shape_s: float = 0.0
    color_s: float = 0.0
    variant: int = -1
    cluster: int = -1                 # repetition cluster (unknown symbols)
    qc: List[str] = field(default_factory=list)
    attrs: Dict[str, object] = field(default_factory=dict)

    @property
    def size(self) -> float:
        return rect_size(self.rect)


@dataclass
class VectorResult:
    groups: List[StyleGroup]
    symbols: List[SymbolCand]
    marker_size: float
    stats: Dict[str, object] = field(default_factory=dict)


# =============================================================================================
# geometry helpers (strip centre-lines etc. - proven in v1.6)
# =============================================================================================
def _key(p, nd=3):
    return (round(float(p[0]), nd), round(float(p[1]), nd))


def strips_from_triangles(polys: List[np.ndarray]) -> Tuple[List[List[tuple]], List[np.ndarray]]:
    """Consecutive triangles that share an edge -> triangle strips. Returns (strips, others)."""
    tris = [p for p in polys if len(p) == 3]
    others = [p for p in polys if len(p) != 3]
    strips: List[List[tuple]] = []
    cur: Optional[List[tuple]] = None
    prev: Optional[set] = None
    for t in tris:
        tk = [_key(p) for p in t]
        if cur is not None:
            shared = set(tk) & prev
            if len(shared) == 2:
                if len(cur) == 3 and _key(cur[0]) in shared:
                    cur = [p for p in cur if _key(p) not in shared] + [p for p in cur if _key(p) in shared]
                new = [tuple(p) for p, k in zip(t, tk) if k not in shared]
                if new:
                    cur.append(new[0])
                prev = set(tk)
                continue
            strips.append(cur)
        cur = [tuple(p) for p in t]
        prev = set(tk)
    if cur:
        strips.append(cur)
    return strips, others


def strip_centerline(strip: List[tuple]) -> Tuple[List[tuple], float]:
    v = np.asarray(strip, float)
    mids = (v[:-1] + v[1:]) / 2.0
    a, b = v[0::2], v[1::2]
    n = min(len(a), len(b))
    widths = np.hypot(*(b[:n] - a[:n]).T) if n else np.array([0.0])
    return [tuple(p) for p in mids], float(np.median(widths)) if len(widths) else 0.0


def mrr_dims(g) -> Tuple[float, float]:
    """(long side, short side) of the minimum rotated rectangle."""
    try:
        c = list(g.minimum_rotated_rectangle.exterior.coords)[:4]
        a, b = math.dist(c[0], c[1]), math.dist(c[1], c[2])
        return max(a, b), min(a, b)
    except Exception:
        b = g.bounds
        return max(b[2] - b[0], b[3] - b[1]), min(b[2] - b[0], b[3] - b[1])


def is_thin(g, thin_max: float) -> bool:
    """Line-like fill: elongated strip (any width up to 8 pt) or very narrow shape."""
    if thickness(g) <= thin_max:
        return True
    L, w = mrr_dims(g)
    return w <= 8.0 and L >= 3.0 * w and g.area >= 0.6 * L * w


def poly_axis(poly: np.ndarray, min_ratio: float = 1.8) -> Optional[Tuple[List[tuple], float]]:
    """Long axis + width of an elongated polygon (dash pieces, straight strips)."""
    try:
        g = Polygon(poly)
        if g.area <= 0:
            return None
        mrr = g.minimum_rotated_rectangle
        c = list(mrr.exterior.coords)[:4]
        e = [(c[i], c[(i + 1) % 4]) for i in range(4)]
        L = [math.dist(*s) for s in e]
        if max(L) < min_ratio * max(1e-6, min(L)):
            return None
        i = int(np.argmin(L))
        a = ((e[i][0][0] + e[i][1][0]) / 2, (e[i][0][1] + e[i][1][1]) / 2)
        j = (i + 2) % 4
        b = ((e[j][0][0] + e[j][1][0]) / 2, (e[j][0][1] + e[j][1][1]) / 2)
        return [a, b], min(L)
    except Exception:
        return None


def _poly_from_rings(rings: List[np.ndarray], even_odd: bool):
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return None
    small = all(len(r) <= 5 for r in rings)
    if small and len(rings) > 1:
        # triangle strips / quads: vectorised creation + one union
        try:
            closed = [r if abs(r[0] - r[-1]).max() < 1e-9 else np.vstack([r, r[:1]]) for r in rings]
            by_len: Dict[int, List[np.ndarray]] = defaultdict(list)
            for r in closed:
                by_len[len(r)].append(r)
            geoms = []
            for n, rs in by_len.items():
                if n >= 4:
                    geoms.append(shapely.polygons(np.stack(rs)))
            if not geoms:
                return None
            arr = np.concatenate(geoms)
            arr = arr[shapely.area(arr) > 0]
            if not len(arr):
                return None
            g = shapely.union_all(arr)
            return g if not g.is_empty else None
        except Exception:
            pass
    polys = []
    for r in rings:
        try:
            p = Polygon(r)
            if not p.is_valid:
                p = p.buffer(0)
            if p.area > 0:
                polys.append(p)
        except Exception:
            continue
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    if small:
        return shapely.union_all(polys)
    polys.sort(key=lambda p: -p.area)
    g = polys[0]
    for p in polys[1:]:                             # even-odd composition (holes)
        try:
            g = g.symmetric_difference(p)
        except Exception:
            g = g.union(p)
    return g


def thickness(g) -> float:
    try:
        per = g.length
        return 2 * g.area / per if per > 0 else 0.0
    except Exception:
        return 0.0


def _len(c) -> float:
    c = np.asarray(c)
    return float(np.sum(np.hypot(*np.diff(c, axis=0).T))) if len(c) > 1 else 0.0


def chain_pieces(pieces: List[Piece], gap_tol: float) -> List[List[tuple]]:
    """Join pieces in drawing order (CAD writes a polyline and its dashes consecutively)."""
    chains: List[List[tuple]] = []
    cur: Optional[List[tuple]] = None
    for pc in pieces:
        c = [tuple(p) for p in pc.coords]
        if cur is None:
            cur = c
            continue
        e = cur[-1]
        d_fwd, d_rev = math.dist(e, c[0]), math.dist(e, c[-1])
        d_hf, d_hr = math.dist(cur[0], c[-1]), math.dist(cur[0], c[0])
        best = min(d_fwd, d_rev, d_hf, d_hr)
        if best <= gap_tol:
            if best == d_fwd:
                cur.extend(c if d_fwd > 1e-6 else c[1:])
            elif best == d_rev:
                rc = c[::-1]
                cur.extend(rc if d_rev > 1e-6 else rc[1:])
            elif best == d_hf:
                cur = c + cur
            else:
                cur = c[::-1] + cur
        else:
            chains.append(cur)
            cur = c
    if cur:
        chains.append(cur)
    return chains


def snap_and_merge(chains: List[List[tuple]], tol: float) -> List[LineString]:
    """Snap chain end points closer than tol and merge at degree-2 nodes."""
    if not chains:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ends = np.array([c[0] for c in chains] + [c[-1] for c in chains], float)
    n = len(chains)
    tree = shapely.STRtree(shapely.points(ends))
    a, b = tree.query(shapely.points(ends), predicate="dwithin", distance=tol)
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(2 * n, 2 * n))
    _, lab = connected_components(g, directed=False)
    cent = np.zeros((lab.max() + 1, 2))
    cnt = np.zeros(lab.max() + 1)
    np.add.at(cent, lab, ends)
    np.add.at(cnt, lab, 1)
    cent /= cnt[:, None]
    lines = []
    for i, c in enumerate(chains):
        c = list(c)
        c[0] = tuple(cent[lab[i]])
        c[-1] = tuple(cent[lab[n + i]])
        if len(c) >= 2 and _len(c) > 0:
            lines.append(LineString(c))
    if not lines:
        return []
    merged = linemerge(lines)
    if merged.geom_type == "LineString":
        return [merged]
    return [g for g in getattr(merged, "geoms", []) if g.length > 0]


def iter_polygons(g):
    if g is None or g.is_empty:
        return
    if g.geom_type == "Polygon":
        yield g
    elif hasattr(g, "geoms"):
        for s in g.geoms:
            yield from iter_polygons(s)


def polygonize_network(lines: List[LineString], tol: float) -> Tuple[List[Polygon], List[LineString], float]:
    """Faces enclosed by a line network (zones sharing edges). Returns (faces, leftover lines, ratio of
    line length that bounds a face)."""
    from shapely import polygonize, unary_union
    from shapely.ops import nearest_points
    if not lines:
        return [], [], 0.0
    geoms = list(lines)
    links = []
    tree = shapely.STRtree(geoms)
    for i, g in enumerate(geoms):
        if g.is_closed:
            continue
        for end in (Point(g.coords[0]), Point(g.coords[-1])):
            best, bd = None, 2.5 * tol
            for j in tree.query(end, predicate="dwithin", distance=2.5 * tol):
                if j == i:
                    continue
                d = geoms[j].distance(end)
                if 1e-6 < d <= bd:
                    best, bd = geoms[j], d
            if best is not None:
                links.append(LineString([end, nearest_points(end, best)[1]]))
    noded = unary_union(geoms + links)
    faces = [p for p in iter_polygons(polygonize(list(getattr(noded, "geoms", [noded]))))
             if p.area > (tol ** 2) * 6]
    total = sum(g.length for g in geoms)
    if not faces:
        return [], lines, 0.0
    bound = unary_union([p.boundary for p in faces])
    used = bound.buffer(max(tol * 0.1, 0.05))
    covered = sum(g.intersection(used).length for g in geoms)
    rest = noded.difference(used)
    rest_lines = [g for g in getattr(rest, "geoms", [rest]) if g.geom_type == "LineString" and g.length > 2 * tol]
    if rest_lines:
        m = linemerge(rest_lines)
        rest_lines = [g for g in getattr(m, "geoms", [m]) if g.length > 2 * tol]
    return faces, rest_lines, covered / max(total, 1e-9)


# =============================================================================================
# main extraction
# =============================================================================================
def build_groups(items: List[Item], use_layers: bool) -> List[StyleGroup]:
    by: Dict[tuple, StyleGroup] = {}
    for it in items:
        k = it.style_key(with_layer=use_layers)
        g = by.get(k)
        if g is None:
            g = StyleGroup(len(by), k, it.layer if use_layers else "", it.fill if it.has_fill else None,
                           it.stroke if it.has_stroke else None, it.width if it.has_stroke else 0.0,
                           it.dashes if it.has_stroke else None, it.fill_op, it.stroke_op)
            by[k] = g
        g.items.append(it)
        it.tag = g.gid
    return list(by.values())


def _item_geometry(g: StyleGroup, thin_max: float):
    """Fill items -> areas (+ thin flag), stroke items -> pieces."""
    single_small = sum(1 for it in g.items if it.has_fill and len(it.paths) == 1 and len(it.paths[0]) <= 5)
    g.mesh = g.fill is not None and len(g.items) >= 20 and single_small >= 0.6 * len(g.items)
    if g.mesh:
        polys = []
        for it in g.items:
            for p in it.paths:
                if len(p) >= 3:
                    try:
                        q = Polygon(p)
                        if q.area > 0:
                            polys.append(q.buffer(0.03, join_style=2))
                    except Exception:
                        pass
        if polys:
            u = shapely.union_all(polys)
            comps = list(iter_polygons(u))
            # assign items to components
            tree = shapely.STRtree(comps)
            members: Dict[int, List[Item]] = defaultdict(list)
            for it in g.items:
                c = Point(rect_center(it.rect))
                hit = tree.query(c, predicate="intersects")
                if len(hit):
                    members[int(hit[0])].append(it)
            for ci, comp in enumerate(comps):
                comp = comp.buffer(-0.03, join_style=2)
                if comp.is_empty:
                    continue
                t = thickness(comp)
                g.areas.append((comp if comp.geom_type == "Polygon" else max(iter_polygons(comp), key=lambda p: p.area),
                                is_thin(comp, thin_max), members.get(ci, [])))
        return
    for it in g.items:
        if it.has_fill and it.fill_op > 0.02:
            rings = [p for p in it.paths if len(p) >= 3]
            poly = _poly_from_rings(rings, it.even_odd)
            if poly is not None and not poly.is_empty:
                for p in iter_polygons(poly):
                    g.areas.append((p, is_thin(p, thin_max), [it]))
        if it.has_stroke and not it.has_fill:
            for p in it.paths:
                if len(p) >= 2 and path_length(p) > 0:
                    g.pieces.append(Piece(it.seq, p, it.width, g.gid))


def _thin_area_pieces(g: StyleGroup):
    """Centre-lines for thin fills (wide polylines, exploded dashes)."""
    for poly, thin, its in g.areas:
        if not thin:
            continue
        done = False
        if len(its) == 1 and len(its[0].paths) > 1:
            it = its[0]
            tris = [p[:-1] if abs(p[0] - p[-1]).max() < 1e-6 else p for p in it.paths if len(p) >= 3]
            strips, others = strips_from_triangles(tris)
            for s in strips:
                if len(s) >= 3:
                    cl, w = strip_centerline(s)
                    if len(cl) >= 2:
                        g.pieces.append(Piece(it.seq, np.asarray(cl), w, g.gid, 'fill'))
                        done = True
            for p in others:
                ax = poly_axis(p)
                if ax:
                    g.pieces.append(Piece(it.seq, np.asarray(ax[0]), ax[1], g.gid, 'fill'))
                    done = True
        elif len(its) > 1:      # mesh component: triangles across items in drawing order
            tris = []
            for it in sorted(its, key=lambda i: i.seq):
                for p in it.paths:
                    q = p[:-1] if len(p) >= 4 and abs(p[0] - p[-1]).max() < 1e-6 else p
                    if len(q) == 3:
                        tris.append(q)
            strips, _ = strips_from_triangles(tris)
            good = [s for s in strips if len(s) >= 4]
            if good and sum(len(s) - 2 for s in good) >= 0.5 * len(tris):
                for s in good:
                    cl, w = strip_centerline(s)
                    g.pieces.append(Piece(its[0].seq, np.asarray(cl), w, g.gid, 'fill'))
                done = True
        if not done:
            ax = poly_axis(np.asarray(poly.exterior.coords))
            if ax is None and mrr_dims(poly)[0] <= 12:          # dot of a dash-dot line
                ax = poly_axis(np.asarray(poly.exterior.coords), min_ratio=1.0)
            if ax:
                g.pieces.append(Piece(min(i.seq for i in its) if its else 0, np.asarray(ax[0]), ax[1], g.gid, 'fill'))
            else:
                cl = _skeleton_line(poly)
                if cl is not None:
                    g.pieces.append(Piece(min(i.seq for i in its) if its else 0, cl, thickness(poly), g.gid, 'fill'))


def _thin(img: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """Zhang-Suen thinning (pure numpy)."""
    im = np.pad(img.astype(np.uint8), 1)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P2 = im[:-2, 1:-1]; P3 = im[:-2, 2:]; P4 = im[1:-1, 2:]; P5 = im[2:, 2:]
            P6 = im[2:, 1:-1]; P7 = im[2:, :-2]; P8 = im[1:-1, :-2]; P9 = im[:-2, :-2]
            C = im[1:-1, 1:-1]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(n.astype(np.int16) for n in nb)
            seq = nb + [P2]
            A = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.int16) for k in range(8))
            if step == 0:
                m = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                m = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            if m.any():
                C[m] = 0
                changed = True
        if not changed:
            break
    return im[1:-1, 1:-1].astype(bool)


def _skeleton_line(poly: Polygon) -> Optional[np.ndarray]:
    """Approximate centre-line of a thin curved polygon (raster thinning, greedy walk)."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = poly.bounds
    t = max(thickness(poly), 0.2)
    res = 4.0 / t                                  # ~4 px across the line
    W, H = int((x1 - x0) * res) + 6, int((y1 - y0) * res) + 6
    if W * H > 4e6 or W < 3 or H < 3:
        return None
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([((x - x0) * res + 3, (y - y0) * res + 3) for x, y in poly.exterior.coords], fill=1)
    sk = _thin(np.array(im, dtype=np.uint8) > 0)
    ys, xs = np.nonzero(sk)
    if len(xs) < 2:
        return None
    pts = np.column_stack([xs, ys])
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    order = [start]
    left = np.ones(len(pts), bool)
    left[start] = False
    cur = start
    while left.any():
        idx = np.nonzero(left)[0]
        d = np.abs(pts[idx] - pts[cur]).max(axis=1)
        k = int(np.argmin(d))
        if d[k] > 2:
            break
        cur = int(idx[k])
        order.append(cur)
        left[cur] = False
    p = pts[order].astype(float)
    p = np.column_stack([(p[:, 0] - 3) / res + x0, (p[:, 1] - 3) / res + y0])
    return p[:: max(1, len(p) // 200)] if len(p) > 2 else None


def _chain_group(g: StyleGroup, pieces: List[Piece]):
    """Pieces -> merged line strings with an adaptive dash-gap tolerance."""
    if not pieces:
        g.lines = []
        return
    widths = [p.width for p in pieces if p.width > 0]
    w = float(np.median(widths)) if widths else max(g.width, 0.5)
    g.strip_width = float(np.median([p.width for p in pieces if p.width > 0])) if widths else 0.0
    pieces = sorted(pieces, key=lambda p: p.seq)
    lens = np.array([_len(p.coords) for p in pieces])
    # exploded dashes: many short pieces separated by small regular gaps
    gaps = []
    for a, b in zip(pieces, pieces[1:]):
        d = min(math.dist(a.coords[-1], b.coords[0]), math.dist(a.coords[-1], b.coords[-1]),
                math.dist(a.coords[0], b.coords[0]), math.dist(a.coords[0], b.coords[-1]))
        if d < 25 * max(w, 0.5):
            gaps.append(d)
    gaps = np.array(gaps)
    real_gaps = gaps[gaps > max(0.25 * w, 0.15)] if len(gaps) else gaps
    dashed = (len(pieces) >= 6 and len(real_gaps) >= 0.4 * len(pieces) and np.median(lens) < 40 * max(w, 0.5)) \
        or bool(g.dashes)
    if dashed and len(real_gaps):
        gp = float(np.percentile(real_gaps, 90))
        gap_tol = min(max(1.6 * gp, 2.5 * w, 1.5), 16.0)
        g.dashed_pieces = len(real_gaps) >= 0.4 * len(pieces)
        g.dash_pattern = (float(np.median(lens)), float(np.median(real_gaps)))
    elif g.dashes:
        d = g.dashes
        gap_tol = max(1.5 * max(d), 2.5 * w, 1.5)
    else:
        gap_tol = max(2.5 * w, 1.0)
    g.gap_tol = gap_tol
    chains = chain_pieces(pieces, gap_tol)
    g.lines = snap_and_merge(chains, gap_tol if dashed else max(1.5 * w, 0.8))


# ---------------------------------------------------------------------------------------------
# symbol instances
# ---------------------------------------------------------------------------------------------
def _ovl(a: Rect, b: Rect) -> float:
    """Overlap area / area of the smaller rectangle (0 when they only touch)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    sa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    sb = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return ix * iy / min(sa, sb)


def _joinable(a: Rect, b: Rect, tol: float, cap: Optional[float], cap_touch: Optional[float]) -> bool:
    if not rect_hit(a, b, tol):
        return False
    nb = rect_union(a, b)
    if cap is None:
        return True
    ov = _ovl(a, b)
    if ov >= 0.6:                               # one part lies inside the other (fill + outline)
        return rect_size(nb) <= 2.0 * cap
    if ov >= 0.2:                               # parts of one symbol overlap
        return rect_size(nb) <= cap
    return rect_size(nb) <= (cap_touch or cap)  # neighbours that merely touch: stay symbol-sized


def _group_sequential(items: List[Item], tol: float, cap: Optional[float],
                      cap_touch: Optional[float] = None) -> List[SymbolCand]:
    """CAD block inserts are written consecutively -> grow a group while items join it."""
    out: List[SymbolCand] = []
    cur: Optional[SymbolCand] = None
    for it in sorted(items, key=lambda d: d.seq):
        if cur is not None and _joinable(cur.rect, it.rect, tol, cap, cap_touch):
            cur.items.append(it)
            cur.rect = rect_union(cur.rect, it.rect)
            continue
        cur = SymbolCand([it], it.rect, it.layer)
        out.append(cur)
    return out


def assemble_symbols(cands: List[Item], marker_hint: float, use_layers: bool, log: LogFn) -> Tuple[List[SymbolCand], float]:
    if not cands:
        return [], marker_hint
    tol = 0.35
    by_layer: Dict[str, List[Item]] = defaultdict(list)
    for it in cands:
        by_layer[it.layer if use_layers else ""].append(it)
    out: List[SymbolCand] = []
    sizes_all = []
    for lay, its in by_layer.items():
        first = _group_sequential(its, tol, None)
        sizes = np.array([s.size for s in first])
        sizes_sym = sizes[sizes >= 1.5] if (sizes >= 1.5).sum() >= 5 else sizes   # ignore specks
        med = float(np.median(sizes_sym)) if len(sizes_sym) else marker_hint
        big = sizes[sizes >= 0.6 * med]
        big_ref = float(np.percentile(big, 90)) if len(big) else med
        ref = max(med, min(big_ref, 1.8 * med))
        cap = 1.35 * ref
        cap_touch = 1.12 * max(med, min(big_ref, 1.5 * med))
        syms = _group_sequential(its, tol, cap, cap_touch)
        # pieces of one symbol drawn in separate runs
        for _ in range(2):
            merged: List[SymbolCand] = []
            for s in syms:
                for prev in reversed(merged[-6:]):
                    if _joinable(prev.rect, s.rect, tol, cap, cap_touch):
                        prev.items.extend(s.items)
                        prev.rect = rect_union(prev.rect, s.rect)
                        break
                else:
                    merged.append(s)
            syms = merged
        # fragments -> nearest symbol
        bigs = [s for s in syms if s.size >= 0.4 * med]
        smalls = [s for s in syms if s.size < 0.4 * med]
        if bigs and smalls:
            tree = shapely.STRtree([shapely.box(*s.rect) for s in bigs])
            for s in smalls:
                c = shapely.box(*s.rect).buffer(3 * tol + 0.5)
                hit = tree.query(c, predicate="intersects")
                if len(hit):
                    sc = rect_center(s.rect)
                    b = min((bigs[int(h)] for h in hit), key=lambda b: math.dist(sc, rect_center(b.rect)))
                    if rect_size(rect_union(b.rect, s.rect)) <= cap:
                        b.items.extend(s.items)
                        b.rect = rect_union(b.rect, s.rect)
                        continue
                bigs.append(s)
        else:
            bigs = syms
        for s in bigs:
            s.layer = lay or s.items[0].layer
            s.center = rect_center(s.rect)
            if s.size > 1.25 * ref:
                s.qc.append("symbol larger than usual - may be 2 overlapping symbols")
        out += bigs
        sizes_all += [s.size for s in bigs if s.size >= 0.4 * med]
    msize = float(np.median(sizes_all)) if sizes_all else marker_hint
    return out, msize


def extract(items: List[Item], marker_hint: float, line_width_hint: float, use_layers: bool,
            log: LogFn = noop_log) -> Tuple[List[StyleGroup], List[SymbolCand], float, Dict[int, str]]:
    """Returns (style groups with areas/pieces, symbol candidates, typical symbol size, item fate)."""
    groups = build_groups(items, use_layers)
    thin_max = max(2.6, 2.2 * line_width_hint)
    s_big = max(3.0 * marker_hint, 12.0) if marker_hint > 0 else 14.0
    s_big = min(s_big, 45.0)
    for g in groups:
        _item_geometry(g, thin_max)
        _thin_area_pieces(g)
    # ---- which items could belong to a point symbol? ------------------------------------------
    long_items = set()
    for g in groups:
        if not g.pieces:
            continue
        pcs = sorted(g.pieces, key=lambda p: p.seq)
        _chain_group(g, pcs)
        if g.lines:
            thin_ids = {it.idx for _, thin, its in g.areas if thin for it in its}
            big_lines = [ln for ln in g.lines if max(ln.bounds[2] - ln.bounds[0], ln.bounds[3] - ln.bounds[1]) > s_big]
            if big_lines:
                tree = shapely.STRtree(big_lines)
                buf = max(g.gap_tol, 0.6)
                for it in g.items:
                    if it.size > s_big:
                        long_items.add(it.idx)
                        continue
                    c = shapely.box(*it.rect)
                    if len(tree.query(c, predicate="dwithin", distance=buf)):
                        # part of a long line if the item itself is line-like, or a dot/dash of it
                        if it.has_stroke and not it.has_fill:
                            long_items.add(it.idx)
                        elif it.size <= max(4.0 * max(g.line_width, 0.3), 2.5):
                            long_items.add(it.idx)
                        elif it.has_fill and it.idx in thin_ids:
                            long_items.add(it.idx)
    for g in groups:
        for poly, thin, its in g.areas:
            b = poly.bounds
            if max(b[2] - b[0], b[3] - b[1]) > s_big:
                for it in its:
                    long_items.add(it.idx)
    # style groups that are essentially line work (most items belong to long lines)
    line_dom = set()
    for g in groups:
        n_long = sum(1 for it in g.items if it.idx in long_items)
        if g.lines and n_long >= 0.6 * len(g.items):
            line_dom.add(g.gid)
    cands = [it for it in items if it.idx not in long_items and it.size <= s_big]
    syms, msize = assemble_symbols(cands, marker_hint, use_layers, log)
    # point symbols are compact: drop elongated groups (dashes, strip pieces, short line work)
    def _compact(s):
        w, h = s.rect[2] - s.rect[0], s.rect[3] - s.rect[1]
        return max(w, h) <= 3.5 * max(min(w, h), 0.3)
    syms = [s for s in syms if _compact(s) and s.size >= max(1.0, 0.3 * msize)]
    for s in syms:
        gids = {it.tag for it in s.items}
        s.attrs["line_frag"] = gids <= line_dom
        s.attrs["n_styles"] = len(gids)
    log(f"  vector: {len(items):,} map objects -> {len(groups)} style groups, "
        f"{sum(len(g.lines) for g in groups):,} line chains, {sum(len(g.areas) for g in groups):,} fills, "
        f"{len(syms):,} symbol candidates (typical size {msize:.1f} pt)")
    return groups, syms, msize, {}


def stroke_lines(g: StyleGroup, used_items: set) -> List[LineString]:
    """Line work of a group made from real strokes only (fills represented as polygons)."""
    keep_seq = {it.seq for it in g.items if it.idx not in used_items}
    pcs = [p for p in g.pieces if p.src == "stroke" and p.seq in keep_seq]
    if not pcs:
        return []
    tmp = StyleGroup(g.gid, g.key, g.layer, g.fill, g.stroke, g.width, g.dashes, g.fill_op, g.stroke_op)
    _chain_group(tmp, pcs)
    return tmp.lines


def rebuild_lines(groups: List[StyleGroup], used_items: set):
    """Re-chain line work after symbol instances consumed some items."""
    for g in groups:
        if not g.pieces:
            continue
        keep_seq = {it.seq for it in g.items if it.idx not in used_items}
        pcs = [p for p in g.pieces if p.seq in keep_seq]
        if len(pcs) != len(g.pieces):
            _chain_group(g, pcs)
