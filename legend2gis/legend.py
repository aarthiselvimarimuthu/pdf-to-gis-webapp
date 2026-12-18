"""Steps 4-6: legend entries -> symbology signature -> geometry type (with confidence)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import symbols as sym
from .common import (LINE, POINT, POLYGON, Item, LogFn, Rect, clean_layer_name, color_sim, delta_e, is_near_white,
                     noop_log, path_length, rect_h, rect_size, rect_union, rect_w, ring_area)
from .layout import Layout, LegendRow


@dataclass
class LegendEntry:
    idx: int
    label: str
    layer: str                         # clean GIS layer name
    category: str = ""
    label_conf: float = 1.0
    geom: str = ""                     # Point | Line | Polygon | "" (unknown)
    geom_conf: float = 0.0
    geom_reason: str = ""
    kind: str = ""                     # marker | solid line | dashed line | filled area | outline area | hatched area
    fill: Optional[str] = None
    stroke: Optional[str] = None
    line_color: Optional[str] = None
    line_width: float = 0.0
    dashed: bool = False
    dash: Tuple[float, float] = (0.0, 0.0)
    opacity: float = 1.0
    hatch: bool = False
    hatch_color: Optional[str] = None
    variants: List[sym.SymbolDesc] = field(default_factory=list)
    color_variable: bool = False
    size: float = 0.0
    sample_rect: Optional[Rect] = None
    n_items: int = 0
    shape: str = ""
    display_color: str = "#808080"
    skip: bool = False                 # user override: do not extract
    ambiguous_with: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    source: str = "vector"             # vector | raster
    patch_fill: Optional[str] = None   # sample is one solid rectangular patch of this colour
    patch_wh: Optional[Tuple[float, float]] = None

    def to_dict(self) -> dict:
        return dict(idx=self.idx, label=self.label, layer=self.layer, category=self.category,
                    label_conf=round(self.label_conf, 2), geom=self.geom, geom_conf=round(self.geom_conf, 2),
                    geom_reason=self.geom_reason, kind=self.kind, fill=self.fill, stroke=self.stroke,
                    line_color=self.line_color, line_width=round(self.line_width, 2), dashed=self.dashed,
                    opacity=round(self.opacity, 2), hatch=self.hatch, color_variable=self.color_variable,
                    variants=len(self.variants), shape=self.shape, size=round(self.size, 2),
                    display_color=self.display_color, skip=self.skip, notes="; ".join(self.notes),
                    ambiguous_with=self.ambiguous_with)


# ---------------------------------------------------------------------------------------------
def _thickness(p: np.ndarray) -> float:
    a = ring_area(p)
    per = path_length(p)
    return 2 * a / per if per > 0 else 0.0


def _weighted_colors(items: Sequence[Item]) -> Counter:
    w = Counter()
    for it in items:
        if it.has_fill and not is_near_white(it.fill):
            w[it.fill] += sum(ring_area(p) for p in it.paths) + 1e-3
        if it.has_stroke and not is_near_white(it.stroke) and it.stroke != (it.fill if it.has_fill else None):
            w[it.stroke] += sum(path_length(p) for p in it.paths) * max(it.width, 0.3)
    return w


def _intervals(items: Sequence[Item], axis: int = 0) -> List[Tuple[float, float]]:
    iv = sorted((it.rect[axis], it.rect[axis + 2]) for it in items)
    out: List[List[float]] = []
    for a, b in iv:
        if out and a <= out[-1][1] + 0.25:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _groups(items: Sequence[Item], tol: float = 0.3) -> List[List[Item]]:
    """Spatially connected groups of items (union-find on touching boxes)."""
    n = len(items)
    parent = list(range(n))

    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        a = items[i].rect
        for j in range(i + 1, n):
            b = items[j].rect
            if not (b[0] > a[2] + tol or b[2] < a[0] - tol or b[1] > a[3] + tol or b[3] < a[1] - tol):
                ri, rj = f(i), f(j)
                if ri != rj:
                    parent[ri] = rj
    g: Dict[int, List[Item]] = {}
    for i in range(n):
        g.setdefault(f(i), []).append(items[i])
    return list(g.values())


def _bbox(items: Sequence[Item]) -> Rect:
    r = None
    for it in items:
        r = rect_union(r, it.rect)
    return r


def analyse_row(row: LegendRow, idx: int, text_h: float) -> LegendEntry:
    e = LegendEntry(idx, row.label, clean_layer_name(row.label), row.heading, row.conf)
    items = [it for it in row.samples if it.has_fill or it.has_stroke]
    e.n_items = len(items)
    if not items:
        e.geom, e.geom_conf, e.geom_reason = "", 0.0, "no symbol drawn next to the label"
        return e
    bb = _bbox(items)
    e.sample_rect = bb
    w, h = rect_w(bb), rect_h(bb)
    th = max(text_h, 2.0)
    wc = _weighted_colors(items)
    main = wc.most_common(1)[0][0] if wc else (items[0].visible_color or "#000000")
    e.display_color = main
    rp = _rect_patch(items, bb)
    if rp is not None:
        e.patch_fill, e.patch_wh = rp

    # ---- line sample: long and thin -------------------------------------------------------------
    thin_ink = all(rect_h(it.rect) <= max(3.0, 0.6 * th) or rect_w(it.rect) >= 3 * rect_h(it.rect) for it in items)
    if w >= max(0.9 * th, 6.0) and h <= max(0.6 * th, 3.0) and w / max(h, 1e-3) >= 4 and thin_ink:
        e.geom, e.kind = LINE, "solid line"
        e.line_color = main
        strokes = [it for it in items if it.has_stroke and not it.has_fill]
        fills = [it for it in items if it.has_fill]
        widths = [it.width for it in strokes if it.width > 0]
        thick = [_thickness(p) for it in fills for p in it.paths if len(p) >= 3]
        thick = [t for t in thick if t > 0]
        e.line_width = float(np.median(thick + widths)) if (thick or widths) else max(h, 0.3)
        segs = _intervals(items, 0)
        dashed_attr = any(it.dashes for it in strokes)
        if dashed_attr or len(segs) >= 3:
            e.dashed = True
            e.kind = "dashed line"
            if len(segs) >= 2:
                lens = [b - a for a, b in segs]
                gaps = [segs[k + 1][0] - segs[k][1] for k in range(len(segs) - 1)]
                e.dash = (float(np.median(lens)), float(np.median(gaps)))
                if len(lens) >= 4 and max(lens) > 2.5 * min(lens):
                    e.kind = "dash-dot line"
            elif dashed_attr:
                d = next(it.dashes for it in strokes if it.dashes)
                e.dash = (float(d[0]), float(d[1] if len(d) > 1 else d[0]))
        e.geom_conf = 0.9
        e.geom_reason = f"legend sample is a {e.kind} ({w:.0f} x {h:.1f} pt)"
        e.size = w
        return e

    # ---- area swatch: a filled (or outlined) patch ------------------------------------------------
    fills = [it for it in items if it.has_fill]
    big_fill = None
    if fills:
        big_fill = max(fills, key=lambda it: sum(ring_area(p) for p in it.paths))
    bbox_area = max(w * h, 1e-6)
    fill_area = sum(ring_area(p) for p in big_fill.paths) if big_fill is not None else 0.0
    outline_rects = [it for it in items if it.has_stroke and any(c and len(p) in (5, 6) for p, c in zip(it.paths, it.closed))
                     and rect_w(it.rect) >= 0.8 * w and rect_h(it.rect) >= 0.8 * h]
    inner_lines = [it for it in items if it.has_stroke and not it.has_fill and it not in outline_rects]
    swatch_like = w >= 1.15 * th and h >= 0.45 * th and 0.6 <= w / max(h, 1e-6) <= 6
    if big_fill is not None and swatch_like and fill_area >= 0.6 * bbox_area:
        e.geom, e.kind = POLYGON, "filled area"
        e.fill = big_fill.fill
        e.opacity = big_fill.fill_op
        e.stroke = (big_fill.stroke if big_fill.has_stroke else None) or next(
            (it.stroke for it in items if it.has_stroke and it is not big_fill), None)
        e.display_color = e.fill
        if len(inner_lines) >= 3:
            e.hatch, e.kind = True, "hatched area"
            e.hatch_color = Counter(it.stroke for it in inner_lines).most_common(1)[0][0]
        e.geom_conf = 0.85
        e.geom_reason = f"legend sample is a {e.kind} patch ({w:.0f} x {h:.0f} pt)"
        e.size = max(w, h)
        return e
    if outline_rects and swatch_like and not fills:
        e.geom = POLYGON
        e.stroke = outline_rects[0].stroke
        e.display_color = e.stroke
        if len(inner_lines) >= 3:
            e.hatch, e.kind = True, "hatched area"
            e.hatch_color = Counter(it.stroke for it in inner_lines).most_common(1)[0][0]
            e.geom_conf = 0.85
        else:
            e.kind = "outline area"
            e.geom_conf = 0.6
            e.notes.append("outline-only patch: polygon assumed (could also be a square point symbol)")
        e.geom_reason = f"legend sample is an {e.kind} ({w:.0f} x {h:.0f} pt)"
        e.size = max(w, h)
        return e

    # ---- point marker(s) ------------------------------------------------------------------------
    e.geom, e.kind = POINT, "marker"
    groups = _groups(items, 0.3)
    sizes = [rect_size(_bbox(g)) for g in groups]
    big = max(sizes)
    var_groups = [g for g, s in zip(groups, sizes) if s >= 0.55 * big]
    small = [g for g, s in zip(groups, sizes) if s < 0.55 * big]
    for g in small:                         # attach fragments to the nearest variant
        c = _bbox(g)
        best = min(var_groups, key=lambda v: _rect_dist(_bbox(v), c))
        best.extend(g)
    var_groups.sort(key=lambda g: _bbox(g)[0])
    e.variants = [sym.describe(g) for g in var_groups]
    e.size = float(np.median([d.size for d in e.variants]))
    e.shape = e.variants[0].shape
    if len(e.variants) >= 2:
        sh = [float((2 * (a.mask * b.mask).sum()) / max((a.mask ** 2).sum() + (b.mask ** 2).sum(), 1e-6))
              for i, a in enumerate(e.variants) for b in e.variants[i + 1:]]
        cs = [sym.colors_similarity(a.colors, b.colors) for i, a in enumerate(e.variants) for b in e.variants[i + 1:]]
        if np.mean(sh) >= 0.6 and np.mean(cs) < 0.75:
            e.color_variable = True
            e.notes.append(f"{len(e.variants)} colour variants of one symbol -> colour is an attribute, "
                           f"shape identifies the feature")
    e.geom_conf = 0.85 if max(w, h) <= 3.5 * th else 0.65
    e.geom_reason = f"legend sample is a compact {e.shape or 'marker'} symbol ({w:.0f} x {h:.0f} pt)"
    return e


def _rect_patch(items: Sequence[Item], bb: Rect) -> Optional[Tuple[str, Tuple[float, float]]]:
    """(fill colour, (w, h)) when the legend sample is one solid rectangular colour patch - the
    classic area swatch - independent of the label text height."""
    fills = [it for it in items if it.has_fill and it.fill_op > 0.02]
    if not fills:
        return None
    big = max(fills, key=lambda it: sum(ring_area(p) for p in it.paths))
    rw, rh = rect_w(big.rect), rect_h(big.rect)
    if min(rw, rh) < 2.5 or not (0.4 <= rw / max(rh, 1e-6) <= 6.0):
        return None
    area = sum(ring_area(p) for p in big.paths)
    if area < 0.85 * rw * rh:                          # not a (rounded) rectangle
        return None
    if rw * rh < 0.7 * max(rect_w(bb) * rect_h(bb), 1e-6):
        return None                                    # the patch is only a part of a bigger symbol
    return big.fill, (rw, rh)


def _rect_dist(a: Rect, b: Rect) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def build_entries(lay: Layout, log: LogFn = noop_log) -> List[LegendEntry]:
    rows = lay.legend_rows
    if not rows:
        return []
    th = float(np.median([r.label_rect[3] - r.label_rect[1] for r in rows]))
    entries = [analyse_row(r, i + 1, th) for i, r in enumerate(rows)]
    _consensus(entries)
    _unique_layer_names(entries)
    _find_identical(entries)
    for e in entries:
        log(f"    {e.idx:02d} {e.label[:48]:48s} -> {e.geom or '?':7s} ({e.kind}, conf {e.geom_conf:.2f})")
    return entries


def _consensus(entries: List[LegendEntry]):
    """Legends usually draw all area swatches with one patch size: use that to settle
    'small square marker vs. area swatch' cases."""
    # uniform solid rectangular swatches (CourseVision / GIS print legends) are areas, whatever the
    # label text height says
    pats = [e for e in entries if e.patch_wh]
    with_sample = [e for e in entries if e.sample_rect]
    if len(pats) >= 3:
        W = float(np.median([e.patch_wh[0] for e in pats]))
        H = float(np.median([e.patch_wh[1] for e in pats]))
        same = [e for e in pats if abs(e.patch_wh[0] - W) <= 0.2 * W and abs(e.patch_wh[1] - H) <= 0.25 * H]
        if len(same) >= 3 and len(same) >= 0.5 * len(with_sample):
            for e in same:
                if e.geom == POLYGON:
                    e.geom_conf = max(e.geom_conf, 0.85)
                    continue
                was = e.geom or "?"
                e.geom, e.kind, e.geom_conf = POLYGON, "filled area", 0.85
                e.fill = e.patch_fill
                e.display_color = e.patch_fill or e.display_color
                e.variants, e.shape, e.color_variable = [], "", False
                e.line_color, e.line_width, e.dashed = None, 0.0, False
                e.size = max(e.patch_wh)
                e.geom_reason = (f"uniform solid legend swatch ({e.patch_wh[0]:.0f} x {e.patch_wh[1]:.0f} pt, "
                                 f"same as {len(same)} other entries) -> area")
                e.notes.append(f"geometry {was} -> Polygon: the legend draws it like the other area swatches")
    patches = [e for e in entries if e.geom == POLYGON and e.sample_rect]
    if len(patches) >= 3:
        ws = np.median([rect_w(e.sample_rect) for e in patches])
        hs = np.median([rect_h(e.sample_rect) for e in patches])
        for e in entries:
            if e.geom == POINT and e.sample_rect and abs(rect_w(e.sample_rect) - ws) < 0.12 * ws \
                    and abs(rect_h(e.sample_rect) - hs) < 0.2 * hs and len(e.variants) == 1 \
                    and e.variants[0].shape in ("square", "polygon"):
                e.geom, e.kind, e.geom_conf = POLYGON, "filled area", 0.7
                e.fill = e.variants[0].colors[0][0] if e.variants[0].colors else e.display_color
                e.geom_reason += "; same size as the legend's area swatches -> area"
                e.variants = []
        for e in patches:
            if e.kind == "outline area" and abs(rect_w(e.sample_rect) - ws) < 0.12 * ws:
                e.geom_conf = max(e.geom_conf, 0.75)


def _unique_layer_names(entries: List[LegendEntry]):
    seen: Dict[str, int] = {}
    for e in entries:
        base = e.layer or f"Legend_Item_{e.idx:02d}"
        if not e.label.strip():
            base = f"Legend_Item_{e.idx:02d}"
        name = base
        k = 2
        while name.lower() in seen:
            name = f"{base}_{k}"
            k += 1
        seen[name.lower()] = e.idx
        e.layer = name


def symbology_similarity(a: LegendEntry, b: LegendEntry) -> float:
    if a.geom != b.geom or not a.geom:
        return 0.0
    if a.geom == LINE:
        return color_sim(a.line_color, b.line_color) * (1.0 if a.dashed == b.dashed else 0.3) * \
            (min(a.line_width, b.line_width) / max(a.line_width, b.line_width, 1e-6)) ** 0.5
    if a.geom == POLYGON:
        s = color_sim(a.fill, b.fill) if (a.fill or b.fill) else 1.0
        if a.stroke or b.stroke:
            s *= 0.5 + 0.5 * color_sim(a.stroke, b.stroke)
        return s * (1.0 if a.hatch == b.hatch else 0.5)
    if a.variants and b.variants:
        best = 0.0
        for va in a.variants:
            for vb in b.variants:
                d = float((2 * (va.mask * vb.mask).sum()) / max((va.mask ** 2).sum() + (vb.mask ** 2).sum(), 1e-6))
                best = max(best, d * sym.colors_similarity(va.colors, vb.colors))
        return best
    return 0.0


def _find_identical(entries: List[LegendEntry]):
    for i, a in enumerate(entries):
        for b in entries[i + 1:]:
            if symbology_similarity(a, b) >= 0.97:
                a.ambiguous_with.append(b.idx)
                b.ambiguous_with.append(a.idx)
    for e in entries:
        if e.ambiguous_with:
            others = ", ".join(str(i) for i in e.ambiguous_with)
            e.notes.append(f"identical symbol to legend item(s) {others}: map features cannot be told apart "
                           f"by symbology")
