"""GIS topology: clean the extracted features so they follow the usual topology rules, then check them.

Rules enforced (polygons that form the *area coverage* = every filled area on the map):
  * valid geometry (no self-intersections, valid holes, no zero-area parts)
  * must not overlap   - inside a layer AND between layers
  * must not have gaps - slivers between neighbouring areas are closed; larger empty areas that are
                         completely enclosed by mapped areas become Unknown_Polygon features (category 'Topology gap fill')
                         (or stay holes, see TopoOptions.gaps)
  * no sliver fragments - remnants of a lower area peeking out from under an upper one are merged
                         into the neighbour that shares the longest edge
  * neighbours share identical vertices along common edges (built from one planar overlay)

Rules for lines (per layer, plus connections between layers):
  * valid / simple (self-crossing lines are split at the crossing)
  * no duplicate or overlapping line work
  * proper intersections: lines of a layer are noded where they cross or touch (shared vertex)
  * undershoots: line ends that stop just short of another line are snapped onto it
  * overshoots: line ends that run just past another line are trimmed back to it
  * a line ending on another layer's line gets a shared vertex there (network connectivity)

Points: duplicates in the same layer are removed.

How overlaps are resolved: PDF maps are painted in order - an area painted later covers the ones
under it (CourseVision: rough, then fairway, then green, then bunker...). The visible map is what the
client expects, so the overlay gives every piece of ground to the top-most area painted there.

Containers - outline-only areas that enclose most of the other areas (property / site boundary) or
layers named by the user - are not cut by the coverage; they are cleaned inside their own layer
(no self-overlap) and reported as container layers.

All tolerances are in PDF points (1 pt = 1/72 inch on the sheet) and are applied before the
coordinate transform; the transform is affine, so shared vertices stay shared in the output.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon

from .common import LINE, POINT, POLYGON, LogFn, noop_log

GRID = 1e-3                 # pt - precision grid of the planar overlay (0.35 micrometre on paper)
AREA_EPS = 1e-6             # pt^2
LEN_EPS = 1e-3              # pt

CONTAINER_WORDS = re.compile(r"\b(property|boundary|boundaries|site|parcel|limits?|extents?|lease|"
                             r"project area|work area|survey area|course boundary|lot line)\b", re.I)


# =============================================================================================
# options / report
# =============================================================================================
@dataclass
class TopoOptions:
    enabled: bool = True
    gap_width: float = 2.0          # pt: gaps / slivers narrower than this are closed (~0.7 mm on paper)
    min_area: float = 1.0           # pt^2: polygon fragments smaller than this are merged into a neighbour
    gaps: str = "fill"              # fill | slivers | off - larger empty areas enclosed by mapped areas
    line_snap: float = 1.0          # pt: under/overshoot tolerance for line ends
    container_layers: List[str] = field(default_factory=list)
    smooth: float = 0.6             # pt: smoothing tolerance (0 = off); max. shift of an edge ~ this / 2
    smooth_lines: bool = False      # also smooth vector lines (raster-traced lines are always smoothed)
    corner_deg: float = 60.0        # sharper turns between two long straight edges stay corners


@dataclass
class TopoReport:
    enabled: bool = True
    options: Dict[str, object] = field(default_factory=dict)
    poly_in: int = 0
    poly_out: int = 0
    poly_repaired: int = 0
    poly_dropped_invalid: int = 0
    overlap_area_removed: float = 0.0       # pt^2 (sum over features of area given to upper areas)
    features_hidden: int = 0                # completely covered by areas painted on top
    parts_split: int = 0                    # extra features created when an area was cut in pieces
    slivers_filled: int = 0
    sliver_area: float = 0.0
    fragments_merged: int = 0
    gap_areas: int = 0                      # enclosed gaps written to Unknown_Polygon
    holes_kept: int = 0
    container_layers: List[str] = field(default_factory=list)
    line_in: int = 0
    line_out: int = 0
    line_repaired: int = 0
    undershoots_snapped: int = 0
    overshoots_trimmed: int = 0
    ends_joined: int = 0
    lines_noded: int = 0                    # extra vertices created at intersections
    overlaps_removed: int = 0               # duplicate / overlapping line pieces removed
    self_crossings_split: int = 0
    stubs_removed: int = 0
    touch_vertices: int = 0
    points_dup: int = 0
    arcs_smoothed: int = 0
    lines_smoothed: int = 0
    smooth_max_shift: float = 0.0           # pt
    smooth_skipped: str = ""
    grid_used: float = 0.0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["overlap_area_removed"] = round(self.overlap_area_removed, 2)
        d["sliver_area"] = round(self.sliver_area, 2)
        d["smooth_max_shift"] = round(self.smooth_max_shift, 3)
        d["seconds"] = round(self.seconds, 1)
        return d


# =============================================================================================
# small helpers
# =============================================================================================
def poly_parts(g) -> List[Polygon]:
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t == "Polygon":
        return [g] if g.area > AREA_EPS else []
    if hasattr(g, "geoms"):
        out: List[Polygon] = []
        for s in g.geoms:
            out += poly_parts(s)
        return out
    return []


def line_parts(g) -> List[LineString]:
    if g is None or g.is_empty:
        return []
    t = g.geom_type
    if t == "LineString":
        return [g] if g.length > LEN_EPS else []
    if t == "LinearRing":
        return [LineString(g.coords)]
    if hasattr(g, "geoms"):
        out: List[LineString] = []
        for s in g.geoms:
            out += line_parts(s)
        return out
    return []


def valid_polys(g) -> List[Polygon]:
    if g is None or g.is_empty:
        return []
    if not g.is_valid:
        g = shapely.make_valid(g)
    return poly_parts(g)


def thickness(g) -> float:
    per = g.length
    return 2.0 * g.area / per if per > 0 else 0.0


def _union(geoms, grid: Optional[float] = -1.0):
    if grid is not None and grid < 0:
        grid = GRID                                   # current precision grid (changes on retries)
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return shapely.GeometryCollection()
    try:
        return shapely.union_all(np.array(geoms, dtype=object), grid_size=grid)
    except Exception:
        return shapely.union_all(np.array(geoms, dtype=object))


def _coverage_union(faces):
    """Union of faces from one planar overlay (exact shared edges -> keep every vertex)."""
    faces = [f for f in faces if f is not None and not f.is_empty]
    if not faces:
        return shapely.GeometryCollection()
    if len(faces) == 1:
        return faces[0]
    fn = getattr(shapely, "coverage_union_all", None)
    if fn is not None:
        try:
            g = fn(np.array(faces, dtype=object))
            if g is not None and not g.is_empty and g.is_valid:
                return g
        except Exception:
            pass
    return _union(faces)


def _copy_feature(f, geom):
    return replace(f, geom=geom, review_why=list(f.review_why))


def _shared_length(a, b) -> float:
    try:
        return float(shapely.intersection(a.boundary, b.boundary, grid_size=GRID).length)
    except Exception:
        try:
            return float(a.boundary.intersection(b.boundary).length)
        except Exception:
            return 0.0


# =============================================================================================
# entry point
# =============================================================================================
def clean_features(feats: Sequence, opts: TopoOptions, log: LogFn = noop_log) -> Tuple[List, TopoReport]:
    import time
    rep = TopoReport(enabled=opts.enabled, options=dict(gap_width_pt=opts.gap_width, min_area_pt2=opts.min_area,
                                                        gaps=opts.gaps, line_snap_pt=opts.line_snap,
                                                        container_layers=list(opts.container_layers),
                                                        smooth_pt=opts.smooth, smooth_lines=opts.smooth_lines))
    if not opts.enabled:
        return list(feats), rep
    t0 = time.time()
    pts = [f for f in feats if f.gtype == POINT]
    lines = [f for f in feats if f.gtype == LINE]
    polys = [f for f in feats if f.gtype == POLYGON]
    rep.poly_in, rep.line_in = len(polys), len(lines)
    global GRID
    polys_in = polys
    for g in (1e-3, 1e-2, 5e-2):                    # robustness: retry on a coarser precision grid
        GRID = g
        try:
            sub = TopoReport()
            polys = _clean_polygons(polys_in, opts, sub, log)
            for k in ("poly_repaired", "poly_dropped_invalid", "overlap_area_removed", "features_hidden",
                      "parts_split", "slivers_filled", "sliver_area", "fragments_merged", "gap_areas",
                      "holes_kept", "container_layers", "arcs_smoothed", "smooth_max_shift", "smooth_skipped"):
                setattr(rep, k, getattr(sub, k))
            rep.notes += sub.notes
            rep.grid_used = g
            break
        except Exception as exc:
            rep.notes.append(f"polygon topology on grid {g} pt failed ({type(exc).__name__}: {exc})")
            log("  ! " + rep.notes[-1])
            polys = polys_in
    else:
        rep.notes.append("polygon topology could not be built - polygons kept as extracted (see topology check)")
    GRID = 1e-3
    try:
        lines = _clean_lines(lines, opts, rep)
    except Exception as exc:
        rep.notes.append(f"line topology step failed ({type(exc).__name__}: {exc}) - lines kept as extracted")
        log("  ! " + rep.notes[-1])
    pts = _clean_points(pts, rep)
    rep.poly_out, rep.line_out = len(polys), len(lines)
    rep.seconds = time.time() - t0
    log(f"  topology: polygons {rep.poly_in} -> {rep.poly_out} (overlaps removed, {rep.features_hidden} fully "
        f"covered, {rep.slivers_filled} slivers/gaps closed, {rep.fragments_merged} fragments merged, "
        f"{rep.gap_areas} enclosed gaps -> Unknown_Polygon); lines {rep.line_in} -> {rep.line_out} "
        f"({rep.undershoots_snapped} undershoots, {rep.overshoots_trimmed} overshoots, {rep.lines_noded} "
        f"intersection nodes, {rep.overlaps_removed} overlaps) in {rep.seconds:.1f} s")
    return pts + lines + polys, rep


# =============================================================================================
# polygons
# =============================================================================================
def _clean_polygons(feats, o: TopoOptions, rep: TopoReport, log: LogFn) -> List:
    items = []
    for f in feats:
        ps = valid_polys(f.geom)
        if not ps:
            rep.poly_dropped_invalid += 1
            continue
        if not f.geom.is_valid or len(ps) > 1:
            rep.poly_repaired += 1
        items.append((f, ps[0] if len(ps) == 1 else _union(ps)))
    if not items:
        return []
    cont = _containers(items, o)
    coverage = [it for i, it in enumerate(items) if i not in cont]
    out: List = []
    if coverage:
        out += _build_coverage(coverage, o, rep, allow_gap_features=(o.gaps == "fill"))
    by_layer: Dict[str, list] = defaultdict(list)
    for i in sorted(cont):
        by_layer[items[i][0].layer].append(items[i])
    for lay, its in by_layer.items():
        sub = replace(o, gaps="off")
        out += _build_coverage(its, sub, rep, allow_gap_features=False, container=True)
    rep.container_layers = sorted(by_layer)
    if by_layer:
        rep.notes.append("container layers (enclose other areas; checked for overlaps within the layer only): "
                         + ", ".join(sorted(by_layer)))
    return out


def _containers(items, o: TopoOptions) -> set:
    names = {n.strip().lower() for n in o.container_layers if n.strip()}
    geoms = [g for _, g in items]
    n = len(items)
    res = set()
    tree = shapely.STRtree(np.array(geoms, dtype=object)) if n > 1 else None
    for i, (f, g) in enumerate(items):
        if f.layer.lower() in names or f.name.lower() in names:
            res.add(i)
            continue
        if tree is None:
            continue
        kw = bool(CONTAINER_WORDS.search(f.layer.replace("_", " ")) or CONTAINER_WORDS.search(f.name or ""))
        filled = bool(f.fill)
        if filled and not kw:
            continue                                     # filled areas always belong to the area coverage
        inside = [j for j in tree.query(g, predicate="contains") if j != i]
        most = len(inside) >= 5 and len(inside) >= 0.5 * (n - 1)
        if most or (kw and not filled and len(inside) >= 2):
            res.add(i)
    return res


def _build_coverage(items, o: TopoOptions, rep: TopoReport, allow_gap_features: bool,
                    container: bool = False) -> List:
    """Planar overlay of the items -> non-overlapping, gap-free polygons (one or more per feature)."""
    feats = [f for f, _ in items]
    geoms = [g for _, g in items]
    n = len(items)
    order = sorted(range(n), key=lambda i: (float(getattr(feats[i], "z", -1.0)), -geoms[i].area, i))
    rank = np.empty(n, np.int64)
    rank[np.array(order)] = np.arange(n)
    # ---- narrow gaps: closing of the union (buffer out / in) minus the union ---------------------
    fillers: List[Polygon] = []
    if o.gap_width > 0 and o.gaps != "off":
        U = _union(geoms)
        r = o.gap_width / 2.0
        try:
            closed = shapely.buffer(shapely.buffer(U, r, join_style="mitre", mitre_limit=2.0), -r,
                                    join_style="mitre", mitre_limit=2.0)
            narrow = shapely.difference(closed, U, grid_size=GRID)
            fillers = [p for p in poly_parts(narrow) if p.area > AREA_EPS]
        except Exception as exc:
            rep.notes.append(f"gap closing skipped: {exc}")
    allg = np.array(geoms + fillers, dtype=object)
    # ---- planar overlay ----------------------------------------------------------------------------
    noded = _union(list(shapely.boundary(allg)))
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    if len(faces):
        faces = faces[shapely.area(faces) > 0.0]      # keep even microscopic faces: no pin-holes
    if not len(faces):
        return [_copy_feature(f, g) for f, g in items]
    rp = shapely.point_on_surface(faces)
    tree = shapely.STRtree(allg)
    qi, ti = tree.query(rp, predicate="within")
    NONE = -(10 ** 9)
    full_rank = np.concatenate([rank, -1 - np.arange(len(fillers), dtype=np.int64)])
    best = np.full(len(faces), NONE, np.int64)
    if len(qi):
        np.maximum.at(best, qi, full_rank[ti])
    order_arr = np.array(order, np.int64)
    VOID, FILL = -1, -2
    owner = np.full(len(faces), VOID, np.int64)
    owner[best >= 0] = order_arr[best[best >= 0]]
    owner[(best < 0) & (best > NONE)] = FILL
    owner_faces: Dict[int, List[int]] = defaultdict(list)
    for k, ow in enumerate(owner):
        if ow >= 0:
            owner_faces[int(ow)].append(k)
    # ---- slivers / enclosed gaps -------------------------------------------------------------------
    open_idx = np.nonzero(owner < 0)[0]
    gap_polys: List[Polygon] = []
    if len(open_idx):
        regions = poly_parts(_union(list(faces[open_idx])))
        reg_tree = shapely.STRtree(np.array(regions, dtype=object)) if regions else None
        reg_of: Dict[int, List[int]] = defaultdict(list)
        if reg_tree is not None:
            a, b = reg_tree.query(rp[open_idx], predicate="within")
            for x, y in zip(a, b):
                reg_of[int(y)].append(int(open_idx[x]))
        own_geom = {i: _coverage_union(faces[np.asarray(fl, dtype=np.int64)]) for i, fl in owner_faces.items()}
        own_ids = list(own_geom)
        own_tree = shapely.STRtree(np.array([own_geom[i] for i in own_ids], dtype=object)) if own_ids else None
        for ri, R in enumerate(regions):
            fl = reg_of.get(ri, [])
            if not fl:
                continue
            only_fill = all(owner[k] == FILL for k in fl)
            sliver = only_fill or thickness(R) <= o.gap_width or R.area <= o.min_area
            if sliver and o.gaps != "off" and own_tree is not None:
                tgt = _best_neighbour(R, own_tree, own_ids, own_geom, exclude=None)
                if tgt is not None:
                    owner_faces[tgt] += fl
                    rep.slivers_filled += 1
                    rep.sliver_area += R.area
                    continue
            if only_fill:
                continue                               # closing artefact touching nothing: not a gap
            if allow_gap_features:
                gap_polys.append(R)
            elif not container:
                rep.holes_kept += 1
    # ---- fragments of cut areas --------------------------------------------------------------------
    own_geom = {i: _coverage_union(faces[np.asarray(fl, dtype=np.int64)]) for i, fl in owner_faces.items() if fl}
    own_ids = list(own_geom)
    if own_ids:
        own_tree = shapely.STRtree(np.array([own_geom[i] for i in own_ids], dtype=object))
        moved = False
        for i in own_ids:
            parts = poly_parts(own_geom[i])
            if not parts:
                continue
            a0 = geoms[i].area
            for p in parts:
                if len(parts) == 1 and p.area >= 0.5 * a0:
                    continue                              # main body of an area (also genuinely tiny areas)
                frag = p.area < o.min_area or (thickness(p) < 0.25 * o.gap_width and p.area < 0.5 * a0)
                if not frag:
                    continue
                tgt = _best_neighbour(p, own_tree, own_ids, own_geom, exclude=i)
                if tgt is None:
                    continue
                fl = owner_faces[i]
                if not fl:
                    break
                inside = shapely.within(rp[np.asarray(fl, dtype=np.int64)], p)
                mv = [k for k, m in zip(fl, inside) if m]
                if not mv:
                    continue
                owner_faces[i] = [k for k, m in zip(fl, inside) if not m]
                owner_faces[tgt] += mv
                rep.fragments_merged += 1
                moved = True
        if moved:
            own_geom = {i: _coverage_union(faces[np.asarray(fl, dtype=np.int64)])
                        for i, fl in owner_faces.items() if fl}
    # ---- smoothing (each shared edge once -> neighbours stay identical) -------------------------------
    if o.smooth > 0 and own_geom:
        regions = dict(own_geom)
        for k, R in enumerate(gap_polys):
            regions[n + k] = R
        regions = smooth_coverage(regions, o, rep)
        own_geom = {i: g for i, g in regions.items() if i < n}
        gap_polys = [regions[n + k] for k in range(len(gap_polys)) if (n + k) in regions]
    # ---- rebuild features ---------------------------------------------------------------------------
    out = []
    for i in range(n):
        f = feats[i]
        g = own_geom.get(i)
        parts = poly_parts(g) if g is not None else []
        if parts and not all(p.is_valid for p in parts):
            parts = [q for p in parts for q in valid_polys(p)]
        if not parts:
            rep.features_hidden += 1
            continue
        new_area = sum(p.area for p in parts)
        if new_area < geoms[i].area:
            rep.overlap_area_removed += geoms[i].area - new_area
        if len(parts) > 1:
            rep.parts_split += len(parts) - 1
        for k, p in enumerate(parts):
            nf = _copy_feature(f, p)
            if len(parts) > 1:
                nf.review_why.append(f"area split into {len(parts)} parts by areas drawn on top")
            out.append(nf)
    for R in gap_polys:
        out.append(_gap_feature(R, feats))
        rep.gap_areas += 1
    return out


def _best_neighbour(R, tree, ids, geoms_by_id, exclude) -> Optional[int]:
    cand = tree.query(R, predicate="intersects")
    best, bl = None, 0.0
    for c in cand:
        i = ids[int(c)]
        if i == exclude:
            continue
        L = _shared_length(R, geoms_by_id[i])
        if L > bl:
            best, bl = i, L
    if best is None and len(cand):                   # touches only at points: nearest one
        others = [ids[int(c)] for c in cand if ids[int(c)] != exclude]
        if others:
            best = min(others, key=lambda i: geoms_by_id[i].distance(R.representative_point()))
    return best


def _gap_feature(R, feats):
    from .common import UNKNOWN_NAME
    from .matching import Feature, style_id
    meth = feats[0].method if feats else "vector"
    f = Feature(R, POLYGON, "Unknown_Polygon", "Unclassified area", "", "Topology gap fill", 0, UNKNOWN_NAME,
                0.0, 0.5, method=meth, fill="#e0e0e0", style_id=style_id("GAP"))
    f.z = -2.0
    f.review = True
    f.review_why = ["empty area enclosed by mapped areas (gap closed by topology cleaning) - "
                    "check whether it is a real feature"]
    return f


# =============================================================================================
# smoothing (PAEK / Chaikin style, topology preserving)
# =============================================================================================
def _dp(c: np.ndarray, eps: float) -> np.ndarray:
    """Douglas-Peucker on a coordinate array (end points kept)."""
    if eps <= 0 or len(c) < 3:
        return c
    keep = np.zeros(len(c), bool)
    keep[0] = keep[-1] = True
    st = [(0, len(c) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1:
            continue
        p, q = c[a], c[b]
        seg = q - p
        L = math.hypot(seg[0], seg[1])
        w = c[a + 1:b] - p
        d = np.abs(seg[0] * w[:, 1] - seg[1] * w[:, 0]) / L if L > 0 else np.hypot(w[:, 0], w[:, 1])
        i = int(np.argmax(d))
        if d[i] > eps:
            keep[a + 1 + i] = True
            st += [(a, a + 1 + i), (a + 1 + i, b)]
    return c[keep]


def _chaikin(c: np.ndarray, fixed: np.ndarray, iters: int, maxcut: float) -> np.ndarray:
    """Corner cutting with fixed vertices; each cut is at most 1/4 of the segment and <= maxcut."""
    for _ in range(iters):
        if len(c) < 3:
            break
        out = [c[0]]
        fo = [True]
        for i in range(1, len(c) - 1):
            P = c[i]
            if fixed[i]:
                out.append(P)
                fo.append(True)
                continue
            A, B = c[i - 1], c[i + 1]
            la, lb = math.hypot(*(A - P)), math.hypot(*(B - P))
            ra = min(0.25, maxcut / la) if la > 0 else 0.0
            rb = min(0.25, maxcut / lb) if lb > 0 else 0.0
            out += [P + (A - P) * ra, P + (B - P) * rb]
            fo += [False, False]
        out.append(c[-1])
        fo.append(True)
        c, fixed = np.asarray(out), np.asarray(fo)
    return c


def _chaikin_ring(core: np.ndarray, iters: int, maxcut: float) -> np.ndarray:
    c = np.asarray(core, float)
    for _ in range(iters):
        A = np.roll(c, 1, axis=0)
        B = np.roll(c, -1, axis=0)
        la = np.hypot(*(A - c).T)
        lb = np.hypot(*(B - c).T)
        ra = np.minimum(0.25, maxcut / np.maximum(la, 1e-12))[:, None]
        rb = np.minimum(0.25, maxcut / np.maximum(lb, 1e-12))[:, None]
        Q = c + (A - c) * ra
        R = c + (B - c) * rb
        c = np.empty((2 * len(Q), 2))
        c[0::2] = Q
        c[1::2] = R
    return np.vstack([c, c[:1]])


def _corners(c: np.ndarray, closed: bool, corner_deg: float, tol: float) -> np.ndarray:
    """Real corners = a sharp turn between two LONG straight edges (buildings, square path ends).
    Sharp turns between short segments are digitising noise and get smoothed."""
    n = len(c)
    seg = np.hypot(*np.diff(c, axis=0).T)
    fx = np.zeros(n, bool)
    if not len(seg):
        return fx
    # a 'long straight edge' is long compared with the typical segment OR a big share of the outline
    need = min(max(3.0 * float(np.median(seg)), tol), max(0.1 * float(seg.sum()), tol), 4.0 * tol)
    for i in range(n):
        if closed:
            if i == n - 1:
                fx[i] = fx[0]
                continue
            ia, ib = (i - 1) % (n - 1), i
        else:
            if i == 0 or i == n - 1:
                continue
            ia, ib = i - 1, i
        la, lb = seg[ia], seg[ib]
        if min(la, lb) < need:
            continue
        v1, v2 = c[i] - c[ia], c[ib + 1] - c[i]
        cosv = float(v1 @ v2) / max(la * lb, 1e-18)
        fx[i] = math.degrees(math.acos(max(-1.0, min(1.0, cosv)))) > corner_deg
    return fx


def _densify(c: np.ndarray, h: float) -> np.ndarray:
    out = [c[:1]]
    for a, b in zip(c[:-1], c[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / h)))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def _taubin(p: np.ndarray, n_iter: int, closed: bool, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin lambda|mu low-pass filter: smooths like a Gaussian but does not shrink the shape.
    Open runs keep both end points."""
    p = p.copy()
    for _ in range(n_iter):
        for f in (lam, mu):
            if closed:
                L = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) - p
            else:
                L = np.zeros_like(p)
                L[1:-1] = 0.5 * (p[:-2] + p[2:]) - p[1:-1]
            p = p + f * L
    return p


# smoothing length = SMOOTH_STEP x digitising step, kept between SMOOTH_MIN x tol and SMOOTH_MAX x tol
# and at most SMOOTH_PERIM x the length of the run (tuned on CourseVision s_5: max shift ~0.15 pt)
SMOOTH_STEP, SMOOTH_MIN, SMOOTH_MAX, SMOOTH_PERIM = 4.0, 1.5, 6.0, 0.12


def _smooth_run(c: np.ndarray, tol: float, closed: bool, step: float) -> np.ndarray:
    L = float(np.hypot(*np.diff(c, axis=0).T).sum())
    if L <= 0:
        return c
    # small closed rings (islands, tiny bunkers) may use a larger share of their outline
    perim = SMOOTH_PERIM if not closed or L > 40 * tol else max(SMOOTH_PERIM, 0.2)
    s = min(max(SMOOTH_STEP * step, SMOOTH_MIN * tol), SMOOTH_MAX * tol, perim * L)
    h = max(s / 6.0, L / 4000.0)
    n_iter = int(min(400, (s / h) ** 2))
    if n_iter < 1:
        return c
    if closed:
        d = _densify(c, h)[:-1]
        if len(d) < 4:
            return c
        out = _taubin(d, n_iter, True)
        return np.vstack([out, out[:1]])
    d = _densify(c, h)
    if len(d) < 3:
        return c
    out = _taubin(d, n_iter, False)
    out[0], out[-1] = c[0], c[-1]
    return out


def smooth_coords(c: np.ndarray, tol: float, corner_deg: float = 60.0, fixed_extra: Optional[np.ndarray] = None,
                  iters: int = 0) -> np.ndarray:
    """Smooth one line / ring into a curve. End points of open lines, real corners (sharp turn between
    long straight edges) and `fixed_extra` vertices (network nodes) do not move. The smoothing length
    adapts to how coarsely the line was digitised (Taubin filter - no shrinking)."""
    c = np.asarray(c, float)
    if tol <= 0 or len(c) < 3:
        return c
    closed = len(c) >= 4 and math.dist(c[0], c[-1]) <= GRID
    seg = np.hypot(*np.diff(c, axis=0).T)
    if float(seg.sum()) < 2 * tol and not closed:
        return c
    step = float(np.median(seg[seg > 0])) if (seg > 0).any() else 0.0
    fx = _corners(c, closed, corner_deg, tol)
    if fixed_extra is not None:
        fx |= fixed_extra
    simp = min(0.003, tol / 200.0)
    if closed:
        fx[-1] = fx[0]
        if not fx[:-1].any():
            out = _smooth_run(c, tol, True, step)
            out = _dp(out, simp)
            out[-1] = out[0]
            return out
        i0 = int(np.nonzero(fx[:-1])[0][0])                 # start the ring at a fixed vertex
        core, fc = c[:-1], fx[:-1]
        c = np.vstack([core[i0:], core[:i0], core[i0:i0 + 1]])
        fx = np.concatenate([fc[i0:], fc[:i0], [True]])
    fx[0] = fx[-1] = True
    idx = list(np.nonzero(fx)[0])
    parts = [c[:1]]
    for a, b in zip(idx[:-1], idx[1:]):
        run = c[a:b + 1]
        sm = _smooth_run(run, tol, False, step) if len(run) >= 3 else run
        parts.append(sm[1:])
    out = np.vstack(parts)
    out = _dp(out, simp)
    if closed:
        out[-1] = out[0]
    return out


def smooth_coverage(regions: Dict[int, object], o: TopoOptions, rep: TopoReport) -> Dict[int, object]:
    """Smooth a polygon coverage without breaking it: the boundary network is cut into arcs between
    junction nodes, every arc is smoothed ONCE (both neighbours get the same edge), faces are rebuilt
    from the smoothed arcs and given back to their areas. Small / thin areas keep their edges."""
    tol = o.smooth
    ids = list(regions)
    geoms = [regions[i] for i in ids]
    try:
        bnd = _union(list(shapely.boundary(np.array(geoms, dtype=object))))
        arcs = line_parts(shapely.line_merge(bnd))
        protect = [g for g in geoms if g.area < 0.5 * tol * tol or thickness(g) < 0.3 * tol]
        ptree = shapely.STRtree(np.array([g.boundary for g in protect], dtype=object)) if protect else None
        new_arcs, n_s, shift = [], 0, 0.0
        for a in arcs:
            c = np.asarray(a.coords, float)
            if ptree is not None:
                mid = a.interpolate(0.5, normalized=True)
                if len(ptree.query(mid, predicate="dwithin", distance=4 * GRID)):
                    new_arcs.append(a)
                    continue
            sc = smooth_coords(c, tol, o.corner_deg)
            if len(sc) >= 2 and sc is not c:
                g = LineString(sc)
                if g.is_valid and g.length > LEN_EPS:
                    try:
                        shift = max(shift, float(shapely.hausdorff_distance(g, a)))
                    except Exception:
                        pass
                    new_arcs.append(g)
                    n_s += 1
                    continue
            new_arcs.append(a)
        noded = _union(new_arcs)
        faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
        faces = faces[shapely.area(faces) > 0.0] if len(faces) else faces
        if not len(faces):
            raise ValueError("no faces after smoothing")
        rp = shapely.point_on_surface(faces)
        tree = shapely.STRtree(np.array(geoms, dtype=object))
        qi, ti = tree.query(rp, predicate="within")
        own = np.full(len(faces), -1, np.int64)
        own[qi] = ti
        for k in np.nonzero(own < 0)[0]:                    # face moved off its area: largest overlap
            cand = tree.query(faces[k], predicate="intersects")
            if len(cand):
                ar = shapely.area(shapely.intersection(faces[k], np.array([geoms[int(c)] for c in cand], dtype=object)))
                if ar.max() > 0:
                    own[k] = int(cand[int(np.argmax(ar))])
        by: Dict[int, List[int]] = defaultdict(list)
        for k, t in enumerate(own):
            if t >= 0:
                by[int(t)].append(k)
        new = {ids[t]: _coverage_union(faces[np.asarray(fl, dtype=np.int64)]) for t, fl in by.items()}
        # voids created by smoothing (only where an edge moved across another) -> longest shared edge
        void = np.nonzero(own < 0)[0]
        if len(void) and new:
            nid = list(new)
            ntree = shapely.STRtree(np.array([new[i] for i in nid], dtype=object))
            for k in void:
                t = _best_neighbour(faces[k], ntree, nid, new, exclude=None)
                if t is not None:
                    new[t] = _coverage_union([new[t], faces[k]])
        # safety: every area must survive with a similar size and be valid, otherwise keep the original
        for i, g in zip(ids, geoms):
            ng = new.get(i)
            if ng is None or ng.is_empty or not ng.is_valid or abs(ng.area - g.area) > 0.1 * g.area + 4 * tol * tol:
                raise ValueError(f"area {i} changed too much")
        rep.arcs_smoothed += n_s
        rep.smooth_max_shift = max(rep.smooth_max_shift, shift)
        return new
    except Exception as exc:
        rep.smooth_skipped = f"smoothing skipped for this coverage ({type(exc).__name__}: {exc}) - edges kept as extracted"
        rep.notes.append(rep.smooth_skipped)
        return regions


# =============================================================================================
# lines
# =============================================================================================
def _clean_lines(feats, o: TopoOptions, rep: TopoReport) -> List:
    items: List[list] = []
    for f in feats:
        g = f.geom
        if not g.is_valid:
            g = shapely.make_valid(g)
            rep.line_repaired += 1
        parts = line_parts(g)
        parts = [LineString(_dedup(np.asarray(p.coords))) for p in parts if len(_dedup(np.asarray(p.coords))) >= 2]
        parts = [p for p in parts if p.length > LEN_EPS]
        if len(parts) > 1:
            rep.line_repaired += 1
        for k, p in enumerate(parts):
            items.append([f if k == 0 else _copy_feature(f, p), np.asarray(p.coords, float)])
    if not items:
        return []
    tol = max(o.line_snap, 0.0)
    if tol > 0 and len(items) > 1:
        _trim_overshoots(items, tol, rep)
        _join_ends(items, tol, rep)
        _snap_undershoots(items, tol, rep)
    # ---- node every layer ------------------------------------------------------------------------------
    by_layer: Dict[str, List[list]] = defaultdict(list)
    for it in items:
        by_layer[it[0].layer].append(it)
    all_lines = [LineString(c) for _, c in items]
    all_lays = [f.layer for f, _ in items]
    all_tree = shapely.STRtree(np.array(all_lines, dtype=object))

    def on_other_layer(pt, lay) -> bool:
        P = Point(pt)
        return any(all_lays[int(j)] != lay for j in all_tree.query(P, predicate="dwithin", distance=2 * GRID))
    out_items: List[list] = []
    for lay, its in by_layer.items():
        out_items += _node_layer(its, tol, rep, lambda pt, _l=lay: on_other_layer(pt, _l))
    # ---- shared vertices where a line ends on another layer's line ------------------------------------
    if len(by_layer) > 1:
        _touch_vertices(out_items, rep)
    if o.smooth > 0:
        _smooth_lines(out_items, o, rep)
    out = []
    for f, c in out_items:
        if len(c) >= 2:
            g = LineString(c)
            if g.length > LEN_EPS:
                f.geom = g
                out.append(f)
    return out


def _smooth_lines(items, o: TopoOptions, rep: TopoReport):
    """Smooth line work; nodes (vertices shared with other lines, end points) never move, so the
    network stays connected and noded."""
    cnt: Dict[tuple, int] = defaultdict(int)
    key = lambda p: (round(p[0] / GRID), round(p[1] / GRID))
    for _, c in items:
        for p in {key(q) for q in c}:
            cnt[p] += 1
    for it in items:
        f, c = it
        if not (o.smooth_lines or getattr(f, "method", "") == "raster"):
            continue
        fixed = np.array([cnt[key(q)] > 1 for q in c], bool)
        sc = smooth_coords(c, o.smooth, o.corner_deg, fixed_extra=fixed)
        if sc is not c and len(sc) >= 2 and LineString(sc).is_simple:
            it[1] = sc
            rep.lines_smoothed += 1


def _dedup(c: np.ndarray) -> np.ndarray:
    if len(c) < 2:
        return c
    keep = np.ones(len(c), bool)
    keep[1:] = np.hypot(*np.diff(c, axis=0).T) > GRID / 2
    return c[keep]


def _is_closed(c) -> bool:
    return len(c) >= 4 and math.dist(c[0], c[-1]) <= GRID


def _trim_overshoots(items, tol: float, rep: TopoReport):
    """A line end that runs < tol past another line is cut back to the crossing."""
    from shapely.ops import substring
    lines = [LineString(c) for _, c in items]
    tree = shapely.STRtree(np.array(lines, dtype=object))
    for i, (f, c) in enumerate(items):
        if _is_closed(c):
            continue
        ln = LineString(c)
        L = ln.length
        if L <= 3 * tol:
            continue
        for end in (0, 1):
            ln = LineString(items[i][1])
            L = ln.length
            E = Point(ln.coords[-1] if end else ln.coords[0])
            cand = [int(j) for j in tree.query(E, predicate="dwithin", distance=tol) if int(j) != i]
            if not cand or any(lines[j].distance(E) <= GRID for j in cand):
                continue                                  # end already sits on another line
            tail = substring(ln, L - tol, L) if end else substring(ln, 0, tol)
            best = None
            for j in cand:
                x = tail.intersection(lines[j])
                for p in (x.geoms if hasattr(x, "geoms") else [x]):
                    if p.is_empty or p.geom_type != "Point":
                        continue
                    d = ln.project(p)
                    if (end and d < L - GRID) or (not end and d > GRID):
                        # cut at the crossing closest to the free end (shortest overshoot)
                        if best is None or (end and d > best[0]) or (not end and d < best[0]):
                            best = (d, p)
            if best is None:
                continue
            d, p = best
            new = substring(ln, 0, d) if end else substring(ln, d, L)
            nc = np.asarray(new.coords, float)
            if len(nc) >= 2 and new.length > LEN_EPS:
                if end:
                    nc[-1] = (p.x, p.y)
                else:
                    nc[0] = (p.x, p.y)
                items[i][1] = nc
                rep.overshoots_trimmed += 1


def _join_ends(items, tol: float, rep: TopoReport):
    """End points of different lines closer than tol -> one common point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ends, P = [], []
    for i, (_, c) in enumerate(items):
        if _is_closed(c):
            continue
        ends += [(i, 0), (i, -1)]
        P += [c[0], c[-1]]
    if len(P) < 2:
        return
    P = np.asarray(P, float)
    pts = shapely.points(P)
    a, b = shapely.STRtree(pts).query(pts, predicate="dwithin", distance=tol)
    m = len(P)
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(m, m))
    ncomp, lab = connected_components(g, directed=False)
    groups: Dict[int, List[int]] = defaultdict(list)
    for k, l in enumerate(lab):
        groups[int(l)].append(k)
    for ks in groups.values():
        if len(ks) < 2:
            continue
        sub = P[ks]
        if np.ptp(sub[:, 0]) <= GRID and np.ptp(sub[:, 1]) <= GRID:
            continue                                        # already one point
        if max(np.ptp(sub[:, 0]), np.ptp(sub[:, 1])) > 3 * tol:
            continue                                        # chained cluster - too spread to be one node
        lines_in = [ends[k][0] for k in ks]
        if len(set(lines_in)) < len(lines_in):              # both ends of one line: only close long lines
            short = [i for i in set(lines_in) if lines_in.count(i) > 1 and LineString(items[i][1]).length <= 4 * tol]
            if short:
                continue
        cx, cy = sub.mean(axis=0)
        for k in ks:
            i, w = ends[k]
            items[i][1][w] = (cx, cy)
        rep.ends_joined += 1


def _snap_undershoots(items, tol: float, rep: TopoReport):
    """A free line end < tol from another line is moved onto that line."""
    lines = [LineString(c) for _, c in items]
    tree = shapely.STRtree(np.array(lines, dtype=object))
    for i, (_, c) in enumerate(items):
        if _is_closed(c):
            continue
        for w in (0, -1):
            E = Point(items[i][1][w])
            cand = [int(j) for j in tree.query(E, predicate="dwithin", distance=tol) if int(j) != i]
            if not cand:
                continue
            ds = [lines[j].distance(E) for j in cand]
            if min(ds) <= GRID:
                continue                                     # already connected
            j = cand[int(np.argmin(ds))]
            q = lines[j].interpolate(lines[j].project(E))
            other = items[i][1][-1 if w == 0 else 0]
            if math.dist((q.x, q.y), tuple(other)) <= GRID:
                continue
            items[i][1][w] = (q.x, q.y)
            rep.undershoots_snapped += 1


def _node_layer(its, tol: float, rep: TopoReport, connected_elsewhere=lambda pt: False) -> List[list]:
    feats = [f for f, _ in its]
    geoms = [LineString(c) for _, c in its]
    noded = _union(geoms)
    pieces = [p for p in line_parts(noded)]
    if not pieces:
        return []
    arr = np.array(pieces, dtype=object)
    mids = shapely.line_interpolate_point(arr, 0.5, normalized=True)
    gtree = shapely.STRtree(np.array(geoms, dtype=object))
    owner_of: Dict[int, int] = {}
    multi: Dict[int, int] = defaultdict(int)
    near = gtree.query(mids, predicate="dwithin", distance=4 * GRID)
    for a, b in zip(near[0], near[1]):
        a, b = int(a), int(b)
        multi[a] += 1
        if a not in owner_of or b < owner_of[a]:
            owner_of[a] = b
    lost = [k for k in range(len(pieces)) if k not in owner_of]
    if lost:                                             # precision fallback: nearest original line
        nn = gtree.query_nearest(mids[np.array(lost)], all_matches=False, return_distance=False)
        for a, b in zip(nn[0], nn[1]):
            owner_of[lost[int(a)]] = int(b)
    rep.overlaps_removed += sum(1 for v in multi.values() if v > 1)
    # node degree in this layer (to find short dangling stubs past a junction)
    deg: Dict[tuple, int] = defaultdict(int)
    key = lambda p: (round(p[0] / GRID), round(p[1] / GRID))
    for p in pieces:
        cs = p.coords
        deg[key(cs[0])] += 1
        deg[key(cs[-1])] += 1
    by_feat: Dict[int, List[LineString]] = defaultdict(list)
    for k, p in enumerate(pieces):
        if k not in owner_of:
            continue
        cs = p.coords
        d0, d1 = deg[key(cs[0])], deg[key(cs[-1])]
        if tol > 0 and p.length < tol and ((d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)):
            free = cs[0] if d0 == 1 else cs[-1]
            if not connected_elsewhere(free):
                rep.stubs_removed += 1               # overshoot stub past a junction
                continue
        by_feat[owner_of[k]].append(p)
    out = []
    for i, f in enumerate(feats):
        ps = by_feat.get(i, [])
        if not ps:
            continue
        orig_n = len(its[i][1])
        merged = shapely.line_merge(MultiLineString(ps)) if len(ps) > 1 else ps[0]
        parts = line_parts(merged)
        if len(parts) > 1:
            rep.self_crossings_split += len(parts) - 1
        n_new = sum(len(p.coords) for p in parts)
        if n_new > orig_n:
            rep.lines_noded += n_new - orig_n
        for k, p in enumerate(parts):
            nf = f if k == 0 else _copy_feature(f, p)
            if len(parts) > 1 and k == 0:
                nf.review_why = list(nf.review_why) + ["line split at a crossing / overlap during topology cleaning"]
            elif len(parts) > 1:
                nf.review_why.append("line split at a crossing / overlap during topology cleaning")
            out.append([nf, np.asarray(p.coords, float)])
    return out


def _touch_vertices(items, rep: TopoReport):
    """Line ends lying on the interior of a line of another layer -> vertex inserted in that line."""
    lines = [LineString(c) for _, c in items]
    tree = shapely.STRtree(np.array(lines, dtype=object))
    inserts: Dict[int, List[tuple]] = defaultdict(list)
    for i, (f, c) in enumerate(items):
        if _is_closed(c):
            continue
        for w in (0, -1):
            E = Point(c[w])
            for j in tree.query(E, predicate="dwithin", distance=2 * GRID):
                j = int(j)
                if j == i or items[j][0].layer == f.layer:
                    continue
                cj = items[j][1]
                if np.min(np.hypot(cj[:, 0] - E.x, cj[:, 1] - E.y)) <= GRID:
                    continue                                # vertex already there
                inserts[j].append((E.x, E.y))
    for j, ps in inserts.items():
        items[j][1] = _insert_vertices(items[j][1], ps)
        rep.touch_vertices += len(ps)


def _insert_vertices(c: np.ndarray, pts: List[tuple]) -> np.ndarray:
    ln = LineString(c)
    seg = np.hypot(*np.diff(c, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    adds = sorted((ln.project(Point(p)), p) for p in pts)
    out = [tuple(c[0])]
    k = 0
    for s in range(len(c) - 1):
        while k < len(adds) and adds[k][0] <= cum[s + 1]:
            d, p = adds[k]
            if cum[s] < d < cum[s + 1]:
                out.append(tuple(p))
            k += 1
        out.append(tuple(c[s + 1]))
    return np.asarray(out, float)


# =============================================================================================
# points
# =============================================================================================
def _clean_points(feats, rep: TopoReport) -> List:
    seen = set()
    out = []
    for f in feats:
        k = (f.layer, round(f.geom.x / GRID), round(f.geom.y / GRID))
        if k in seen:
            rep.points_dup += 1
            continue
        seen.add(k)
        out.append(f)
    return out


# =============================================================================================
# checker (runs on the OUTPUT layers, in output coordinates)
# =============================================================================================
@dataclass
class TopoCheck:
    rules: List[dict] = field(default_factory=list)        # rule, scope, checked, errors
    errors: List[dict] = field(default_factory=list)       # x, y, rule, layer, other, detail
    total_errors: int = 0
    tolerance: float = 0.0

    def to_dict(self) -> dict:
        return dict(rules=self.rules, total_errors=self.total_errors, tolerance=self.tolerance,
                    errors=self.errors[:2000])


def check_layers(layers, snap_out: float = 0.0, container_layers: Sequence[str] = ()) -> TopoCheck:
    """Re-check the written geometry against the topology rules. `layers` = export.OutLayer list."""
    chk = TopoCheck()
    allg = [g for l in layers for g in l.gdf.geometry if g is not None and not g.is_empty]
    if not allg:
        return chk
    b = shapely.total_bounds(np.array(allg, dtype=object))
    diag = math.hypot(b[2] - b[0], b[3] - b[1]) or 1.0
    lin_tol = diag * 1e-7
    area_tol = (diag * 1e-6) ** 2
    chk.tolerance = lin_tol
    cont = set(container_layers)

    def err(rule, layer, g, other="", detail=""):
        try:
            p = g if g.geom_type == "Point" else g.representative_point()
            x, y = p.x, p.y
        except Exception:
            x, y = float("nan"), float("nan")
        chk.errors.append(dict(x=x, y=y, rule=rule, layer=layer, other=other, detail=detail))

    def rule(name, scope, checked, n):
        chk.rules.append(dict(rule=name, scope=scope, checked=int(checked), errors=int(n)))
        chk.total_errors += int(n)

    # ---------------- polygons ------------------------------------------------------------------
    P, PL = [], []
    for l in layers:
        if l.gtype != POLYGON:
            continue
        for g in l.gdf.geometry:
            if g is not None and not g.is_empty:
                P.append(g)
                PL.append(l.name)
    if P:
        arr = np.array(P, dtype=object)
        bad = ~shapely.is_valid(arr)
        for k in np.nonzero(bad)[0]:
            err("Polygon must be valid", PL[k], arr[k], detail=shapely.is_valid_reason(arr[k]))
        rule("Polygon must be valid (no self-intersection, valid holes)", "all polygon layers", len(arr), bad.sum())
        tiny = shapely.area(arr) <= area_tol
        for k in np.nonzero(tiny)[0]:
            err("Polygon must not be degenerate", PL[k], arr[k])
        rule("Polygon must not be degenerate (zero area)", "all polygon layers", len(arr), tiny.sum())
        # overlaps: coverage layers among each other, containers inside their own layer
        tree = shapely.STRtree(arr)
        a, bb = tree.query(arr, predicate="intersects")
        m = a < bb
        a, bb = a[m], bb[m]
        same_or_cov = np.array([(PL[i] == PL[j]) or (PL[i] not in cont and PL[j] not in cont)
                                for i, j in zip(a, bb)], bool) if len(a) else np.zeros(0, bool)
        a, bb = a[same_or_cov], bb[same_or_cov]
        n_ov = 0
        if len(a):
            touch = shapely.touches(arr[a], arr[bb])
            a2, b2 = a[~touch], bb[~touch]
            if len(a2):
                inter = shapely.intersection(arr[a2], arr[b2])
                ar = shapely.area(inter)
                for k in np.nonzero(ar > area_tol)[0]:
                    n_ov += 1
                    err("Polygons must not overlap", PL[a2[k]], inter[k], other=PL[b2[k]],
                        detail=f"overlap area {ar[k]:.6g}")
        rule("Polygons must not overlap (within and between layers)", "area coverage", len(arr), n_ov)
        cov = [g for g, n in zip(P, PL) if n not in cont]
        n_gap = 0
        if cov:
            U = shapely.union_all(np.array(cov, dtype=object))
            for poly in poly_parts(U):
                for ring in poly.interiors:
                    h = Polygon(ring)
                    if h.area > area_tol:
                        n_gap += 1
                        err("Polygons must not have gaps", "", h, detail=f"gap area {h.area:.6g}")
        rule("Polygons must not have gaps (holes inside the area coverage)", "area coverage", len(cov), n_gap)
    # ---------------- lines -------------------------------------------------------------------------
    by_layer: Dict[str, List] = defaultdict(list)
    all_lines, all_ll = [], []
    for l in layers:
        if l.gtype != LINE:
            continue
        for g in l.gdf.geometry:
            if g is not None and not g.is_empty:
                by_layer[l.name].append(g)
                all_lines.append(g)
                all_ll.append(l.name)
    n_lines = len(all_lines)
    if n_lines:
        arr = np.array(all_lines, dtype=object)
        bad = ~(shapely.is_valid(arr) & shapely.is_simple(arr))
        for k in np.nonzero(bad)[0]:
            err("Line must be simple (no self-intersection)", all_ll[k], arr[k])
        rule("Line must be valid and must not self-intersect", "all line layers", n_lines, bad.sum())
        n_dup = n_node = 0
        for lay, gs in by_layer.items():
            if len(gs) < 2:
                continue
            la = np.array(gs, dtype=object)
            t = shapely.STRtree(la)
            a, bb = t.query(la, predicate="intersects")
            m = a < bb
            a, bb = a[m], bb[m]
            if not len(a):
                continue
            inter = shapely.intersection(la[a], la[bb])
            for k, x in enumerate(inter):
                for p in (x.geoms if hasattr(x, "geoms") else [x]):
                    if p.is_empty:
                        continue
                    if p.geom_type in ("LineString", "MultiLineString") and p.length > lin_tol:
                        n_dup += 1
                        err("Lines must not overlap", lay, p, detail=f"overlap length {p.length:.6g}")
                    elif p.geom_type == "Point":
                        ok = True
                        for g in (la[a[k]], la[bb[k]]):
                            c = np.asarray(g.coords)
                            if np.min(np.hypot(c[:, 0] - p.x, c[:, 1] - p.y)) > max(lin_tol, 1e-9) * 10:
                                ok = False
                        if not ok:
                            n_node += 1
                            err("Lines must intersect at a shared vertex", lay, p)
        rule("Lines must not overlap / duplicate (within a layer)", "each line layer", n_lines, n_dup)
        rule("Lines must intersect at shared vertices (noded network)", "each line layer", n_lines, n_node)
        n_us = 0
        if snap_out > 0 and n_lines > 1:
            t = shapely.STRtree(arr)
            for i, g in enumerate(arr):
                if g.is_closed:
                    continue
                for E in (Point(g.coords[0]), Point(g.coords[-1])):
                    cand = [int(j) for j in t.query(E, predicate="dwithin", distance=snap_out) if int(j) != i]
                    if not cand:
                        continue
                    d = min(arr[j].distance(E) for j in cand)
                    if d > max(lin_tol * 10, 1e-9):
                        n_us += 1
                        err("Line ends must not undershoot", all_ll[i], E, detail=f"gap {d:.6g}")
        rule("Line ends must not stop just short of another line (undershoot)", "all line layers", n_lines, n_us)
    # ---------------- points -------------------------------------------------------------------------
    n_pd = n_pts = 0
    for l in layers:
        if l.gtype != POINT or not len(l.gdf):
            continue
        g = np.array(list(l.gdf.geometry), dtype=object)
        n_pts += len(g)
        t = shapely.STRtree(g)
        a, bb = t.query(g, predicate="dwithin", distance=lin_tol)
        m = a < bb
        for k in np.nonzero(m)[0]:
            n_pd += 1
            err("Points must not be duplicated", l.name, g[a[k]])
    if n_pts:
        rule("Points must not be duplicated (within a layer)", "each point layer", n_pts, n_pd)
    return chk


@dataclass
class _Row:
    """A written polygon (output layer row) wrapped so the coverage builder can work on it."""
    geom: object
    layer: str
    li: int
    ri: int
    name: str = ""
    fill: str = ""
    z: float = -1.0
    method: str = "vector"
    gtype: str = POLYGON
    review_why: List[str] = field(default_factory=list)


def repair_output_layers(layers, scale: float, opts: TopoOptions, container_names: Sequence[str] = (),
                         log: LogFn = noop_log) -> int:
    """Safety net in OUTPUT coordinates: rebuild the polygon coverage of the written layers (after the
    coordinate transform / reprojection) when the final check still finds overlaps, gaps or invalid
    polygons. Coordinates are normalised to PDF-point size so the same tolerances apply."""
    import geopandas as gpd
    rows: List[_Row] = []
    for li, l in enumerate(layers):
        if l.gtype != POLYGON or l.name.startswith("Topology_Errors"):
            continue
        for ri, g in enumerate(l.gdf.geometry):
            if g is not None and not g.is_empty:
                rows.append(_Row(g, l.name, li, ri, fill=str(l.gdf.iloc[ri].get("fill", "") or "")))
    if not rows:
        return 0
    b = shapely.total_bounds(np.array([r.geom for r in rows], dtype=object))
    ox, oy, s = float(b[0]), float(b[1]), (scale if scale > 0 else 1.0)
    fwd = lambda g: shapely.transform(g, lambda a: (a - [ox, oy]) / s)
    back = lambda g: shapely.transform(g, lambda a: a * s + [ox, oy])
    items = [(r, fwd(r.geom)) for r in rows]
    o2 = replace(opts, gaps="slivers", smooth=0.0)
    rep = TopoReport()
    cont = set(container_names)
    out = []
    cov = [(r, g) for r, g in items if r.layer not in cont]
    if cov:
        out += _build_coverage(cov, o2, rep, allow_gap_features=False)
    by: Dict[str, list] = defaultdict(list)
    for r, g in items:
        if r.layer in cont:
            by[r.layer].append((r, g))
    for its in by.values():
        out += _build_coverage(its, replace(o2, gaps="off"), rep, allow_gap_features=False, container=True)
    new_rows: Dict[int, List[Tuple[int, object]]] = defaultdict(list)
    for r in out:
        new_rows[r.li].append((r.ri, back(r.geom)))
    changed = 0
    for li, l in enumerate(layers):
        if l.gtype != POLYGON or l.name.startswith("Topology_Errors"):
            continue
        lst = sorted(new_rows.get(li, []), key=lambda t: t[0])
        recs = [l.gdf.iloc[ri].drop(labels="geometry").to_dict() for ri, _ in lst]
        geoms = [g for _, g in lst]
        changed += abs(len(lst) - len(l.gdf))
        l.gdf = gpd.GeoDataFrame(recs, geometry=geoms, crs=l.gdf.crs) if recs else l.gdf.iloc[0:0]
    log(f"  topology repair in output coordinates: {rep.slivers_filled} slivers closed, "
        f"{rep.features_hidden} duplicates/covered removed, {rep.parts_split} parts split")
    return changed + rep.slivers_filled + rep.features_hidden + rep.parts_split + rep.fragments_merged


def errors_layer(chk: TopoCheck, crs):
    """GeoDataFrame of error locations (only written when there are errors)."""
    import geopandas as gpd
    rows = [e for e in chk.errors if not (math.isnan(e["x"]) or math.isnan(e["y"]))]
    if not rows:
        return None
    geoms = [Point(e["x"], e["y"]) for e in rows]
    data = [dict(rule=e["rule"][:80], layer=e["layer"][:60], other=e["other"][:60], detail=str(e["detail"])[:120],
                 review=1, conf=0.0) for e in rows]
    return gpd.GeoDataFrame(data, geometry=geoms, crs=crs)


def scale_pt_to_output(T) -> float:
    """Output units per PDF point (the coordinate transform is affine)."""
    try:
        x, y = T(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        ax, ay = x[1] - x[0], y[1] - y[0]
        bx, by = x[2] - x[0], y[2] - y[0]
        return math.sqrt(abs(ax * by - ay * bx)) or 1.0
    except Exception:
        return 1.0
