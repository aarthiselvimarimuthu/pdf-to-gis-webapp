"""Step 3: page layout - legend block, map region, layout elements (frame, title block, north
arrow, scale bar, logos, callout boxes, leader lines, vector-outlined text)."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import (Item, LogFn, Rect, TextLine, is_near_white, noop_log, rect_area, rect_center, rect_contains_pt, rect_h,
                     rect_hit, rect_inflate, rect_overlap_frac, rect_size, rect_union, rect_w)
from .document import PageData

LEGEND_TITLE_RE = re.compile(
    r"^\s*(map\s+|drawing\s+|symbol\s+)?(legend|key|symbology|symbols|legend\s+of\s+symbols|leyenda|"
    r"l[ée]gende|legende|legenda|explanation|abbreviations?\s+and\s+symbols)\s*:?\s*$", re.I)
NORTH_RE = re.compile(r"^\s*(n|north|true\s+north|grid\s+north|magnetic\s+north)\s*$", re.I)
SCALE_RE = re.compile(r"(scale|1\s*:\s*[\d,. ]{2,}|\d+\s*(\"|''|in(ch)?)\s*=\s*\d)", re.I)


@dataclass
class LegendRow:
    label: str
    label_rect: Rect
    label_lines: List[TextLine]
    samples: List[Item]
    band: Rect
    heading: str = ""                 # legend section heading above this row (category)
    conf: float = 1.0                 # text confidence (OCR)
    column: int = 0


@dataclass
class Layout:
    legend_found: bool = False
    legend_conf: float = 0.0
    legend_title: Optional[TextLine] = None
    legend_box: Optional[Rect] = None
    legend_rows: List[LegendRow] = field(default_factory=list)
    legend_method: str = ""
    map_region: Optional[Rect] = None
    map_method: str = ""
    annotation_boxes: List[Rect] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
def _median_text_h(text: List[TextLine]) -> float:
    hs = [t.h for t in text if t.h > 0]
    return float(np.median(hs)) if hs else 6.0


def _candidate_lines(text: List[TextLine]) -> List[TextLine]:
    out = []
    for t in text:
        s = t.text.strip()
        if not s or t.source == "garbled":
            continue
        if len(s) > 90:
            continue
        out.append(t)
    return out


def _samples_left_of(t: TextLine, items: List[Item], tree, item_boxes, max_w: float,
                     prev_col_x1: float = -1e9) -> List[Item]:
    """Graphics drawn immediately left of a text line, within its row band."""
    from shapely import box as sbox
    h = max(t.h, 2.0)
    band = (max(prev_col_x1, t.rect[0] - max_w), t.rect[1] - 0.45 * h, t.rect[0] + 0.3 * h, t.rect[3] + 0.45 * h)
    idx = tree.query(sbox(*band), predicate="intersects")
    out = []
    for i in idx:
        it = items[int(i)]
        r = it.rect
        cy = (r[1] + r[3]) / 2
        if not (band[1] <= cy <= band[3]):
            continue
        if r[2] > t.rect[0] + 0.6 * h or r[0] < band[0] - 0.5:
            continue
        if rect_h(r) > 4.0 * h or rect_w(r) > max_w + 1:
            continue
        out.append(it)
    if not out:
        return []
    # the symbol must sit close to the label (not a random graphic far to the left)
    nearest = max(it.rect[2] for it in out)
    if nearest < t.rect[0] - 4.5 * h:
        return []
    # keep only the cluster attached to the label (drop items separated by a big horizontal gap)
    out.sort(key=lambda it: -it.rect[2])
    keep = [out[0]]
    x_left = out[0].rect[0]
    for it in out[1:]:
        if it.rect[2] >= x_left - 2.5 * h:
            keep.append(it)
            x_left = min(x_left, it.rect[0])
    return keep


def _cluster_x(rows: List[Tuple[TextLine, List[Item]]], tol: float) -> List[List[Tuple[TextLine, List[Item]]]]:
    rows = sorted(rows, key=lambda r: r[0].rect[0])
    cols: List[List] = []
    for r in rows:
        if cols and abs(r[0].rect[0] - np.median([c[0].rect[0] for c in cols[-1]])) <= tol:
            cols[-1].append(r)
        else:
            cols.append([r])
    return cols


def _split_vertical(col: List, h: float) -> List[List]:
    col = sorted(col, key=lambda r: r[0].rect[1])
    if len(col) < 3:
        return [col]
    ys = [r[0].cy for r in col]
    steps = np.diff(ys)
    med = float(np.median(steps)) if len(steps) else h
    parts, cur = [], [col[0]]
    for k, st in enumerate(steps):
        if st > max(3.2 * med, 6 * h):
            parts.append(cur)
            cur = []
        cur.append(col[k + 1])
    parts.append(cur)
    return parts


def detect_legend(pd: PageData, log: LogFn = noop_log) -> Layout:
    from shapely import STRtree, box as sbox
    lay = Layout()
    items = [it for it in pd.items if it.role not in ("text",)]
    if not items and pd.kind != "raster":
        return lay
    lines = _candidate_lines(pd.text)
    hmed = _median_text_h(lines)
    boxes = [sbox(*it.rect) if rect_area(it.rect) > 0 else sbox(*rect_inflate(it.rect, 0.01)) for it in items]
    tree = STRtree(boxes) if boxes else None

    titles = [t for t in lines if LEGEND_TITLE_RE.match(t.text)]
    # rows = text lines that have a symbol drawn just left of them
    rows_all: List[Tuple[TextLine, List[Item]]] = []
    if tree is not None:
        for t in lines:
            if LEGEND_TITLE_RE.match(t.text):
                continue
            if len(t.text.strip()) < 2:
                continue
            smp = _samples_left_of(t, items, tree, boxes, max_w=max(16 * max(t.h, 2), 40.0))
            if smp:
                rows_all.append((t, smp))

    best = None
    best_score = 0.0
    for col in _cluster_x(rows_all, 1.6 * hmed):
        for part in _split_vertical(col, hmed):
            if len(part) < 2:
                continue
            score, title = _score_column(part, titles, hmed)
            if score > best_score:
                best, best_score = (part, title), score
    if best is None or best_score < 3.0:
        if titles:
            lay.notes.append(f"legend title '{titles[0].text}' found but no symbol/label rows next to it")
            lay.legend_title = titles[0]
        log("  Legend: not detected" + (f" (title '{titles[0].text}' without rows)" if titles else ""))
        return lay
    part, title = best
    columns = [part]
    # multi-column legends: other columns of the same kind starting at the same height
    top = min(r[0].rect[1] for r in part)
    bot = max(r[0].rect[3] for r in part)
    h_main = float(np.median([r[0].h for r in part]))
    pitch_main = float(np.median(np.diff(sorted(r[0].cy for r in part)))) if len(part) > 2 else 2 * h_main
    col_x0 = min(min(s.rect[0] for s in r[1]) for r in part)
    col_x1 = max(r[0].rect[2] for r in part)
    col_w = col_x1 - col_x0
    for col in _cluster_x(rows_all, 1.6 * hmed):
        for p2 in _split_vertical(col, hmed):
            if p2 is part or len(p2) < 2 or any(r in part for r in p2):
                continue
            t2 = min(r[0].rect[1] for r in p2)
            h2 = float(np.median([r[0].h for r in p2]))
            p2_x0 = min(min(s.rect[0] for s in r[1]) for r in p2)
            p2_x1 = max(r[0].rect[2] for r in p2)
            pitch2 = float(np.median(np.diff(sorted(r[0].cy for r in p2)))) if len(p2) > 2 else pitch_main
            same_top = abs(t2 - top) < 2.5 * h_main or (title is not None and 0 <= t2 - title.rect[3] < 4 * h_main)
            same_font = abs(h2 - h_main) < 0.3 * h_main
            same_pitch = abs(pitch2 - pitch_main) < 0.35 * pitch_main
            gap = max(p2_x0 - col_x1, col_x0 - p2_x1)
            near = -0.5 * h_main < gap < max(1.2 * col_w, 20 * h_main)
            long_labels = np.mean([len(r[0].text.strip()) for r in p2]) >= 3
            if same_top and same_font and same_pitch and near and long_labels and t2 < bot:
                columns.append(p2)
    columns.sort(key=lambda c: c[0][0].rect[0])
    lay.legend_found = True
    lay.legend_title = title
    lay.legend_method = "title + symbol rows" if title else "symbol rows (no title)"
    # sample-area limits so a column does not steal labels of the column to its left
    prev_x1 = -1e9
    rows: List[LegendRow] = []
    for ci, col in enumerate(columns):
        rows += _build_rows(col, pd.text, items, tree, boxes, hmed, prev_x1, ci)
        prev_x1 = max(r[0].rect[2] for r in col)
    lay.legend_rows = rows
    lb = title.rect if title else None
    for r in rows:
        lb = rect_union(lb, r.label_rect)
        for s in r.samples:
            lb = rect_union(lb, s.rect)
    lb = rect_inflate(lb, 0.6 * hmed)
    # a frame drawn around the legend belongs to it
    for it, bx in zip(items, boxes):
        if it.size > 2 * rect_size(lb) or rect_area(it.rect) < rect_area(lb):
            continue
        if rect_overlap_frac(lb, it.rect) > 0.97 and rect_area(it.rect) < 1.8 * rect_area(lb):
            lb = rect_union(lb, it.rect)
    lay.legend_box = lb
    n_ok = sum(1 for r in rows if r.samples)
    tconf = float(np.mean([r.conf for r in rows])) if rows else 0.0
    lay.legend_conf = round(min(1.0, (0.55 + (0.3 if title else 0.0) + min(0.15, 0.02 * n_ok)) * (0.7 + 0.3 * tconf)), 2)
    log(f"  Legend: {len(rows)} entries in {len(columns)} column(s) "
        f"({lay.legend_method}, confidence {lay.legend_conf:.2f})")
    return lay


def _score_column(part, titles: List[TextLine], h: float) -> Tuple[float, Optional[TextLine]]:
    n = len(part)
    ys = sorted(r[0].cy for r in part)
    steps = np.diff(ys)
    reg = 1.0
    if len(steps) >= 2:
        cv = float(np.std(steps) / max(np.mean(steps), 1e-6))
        reg = max(0.3, 1.0 - cv)
    # symbols in a legend share a left edge / size range
    x0s = [min(s.rect[0] for s in r[1]) for r in part]
    sym_align = 1.0 if np.std(x0s) < 2.5 * h else 0.7
    score = n * reg * sym_align
    # legend labels are words, and a legend shows different symbols - a column of IDs next to
    # identical symbols (e.g. sprinkler numbers on the map) is not a legend
    alpha = np.mean([sum(ch.isalpha() for ch in r[0].text) >= 3 for r in part])
    sigs = set()
    for r in part:
        cols = sorted({(it.fill or "") + (it.stroke or "") for it in r[1]})
        sz = round(max(max(s.rect[2] for s in r[1]) - min(s.rect[0] for s in r[1]),
                       max(s.rect[3] for s in r[1]) - min(s.rect[1] for s in r[1])))
        sigs.add((tuple(cols), sz))
    distinct = len(sigs) / max(len(part), 1)
    if alpha < 0.5:
        score *= 0.25
    if distinct < 0.35 and len(part) >= 4:
        score *= 0.3
    best_t = None
    for t in titles:
        top = min(r[0].rect[1] for r in part)
        dx = min(abs(t.rect[0] - min(r[0].rect[0] for r in part)), abs(t.rect[0] - min(x0s)))
        if -1.5 * h <= top - t.rect[3] <= 8 * max(h, t.h) and dx < 30 * h:
            if best_t is None or abs(top - t.rect[3]) < abs(top - best_t.rect[3]):
                best_t = t
    if best_t is not None:
        score += 4 + 0.5 * n
    elif n < 4:
        score *= 0.5
    return score, best_t


def _build_rows(col, text: List[TextLine], items, tree, boxes, hmed: float, prev_x1: float,
                ci: int) -> List[LegendRow]:
    col = sorted(col, key=lambda r: r[0].rect[1])
    x0 = float(np.median([r[0].rect[0] for r in col]))
    y_top = col[0][0].rect[1] - 2 * hmed
    y_bot = col[-1][0].rect[3] + 2.5 * hmed
    row_lines = {id(r[0]) for r in col}
    # all text lines left-aligned with the column (labels, wrapped lines, headings)
    col_lines = [t for t in text if abs(t.rect[0] - x0) <= 1.6 * hmed and y_top <= t.cy <= y_bot
                 and t.source != "garbled"]
    col_lines.sort(key=lambda t: t.rect[1])
    sample_of = {id(r[0]): r[1] for r in col}
    rows: List[LegendRow] = []
    heading = ""
    for t in col_lines:
        if LEGEND_TITLE_RE.match(t.text):
            continue
        if id(t) in row_lines:
            rows.append(LegendRow(t.text.strip(), t.rect, [t], list(sample_of[id(t)]), t.rect, heading,
                                  t.conf if t.source == "ocr" else 1.0, ci))
            continue
        # no symbol: continuation of the previous label or a section heading
        if rows and t.rect[1] - rows[-1].label_rect[3] < 0.7 * max(t.h, hmed) \
                and t.rect[1] > rows[-1].label_rect[1]:
            r = rows[-1]
            r.label = (r.label + " " + t.text.strip()).strip()
            r.label_rect = rect_union(r.label_rect, t.rect)
            r.label_lines.append(t)
            continue
        heading = t.text.strip().rstrip(":")
    # row bands + complete sample sets (all graphics between neighbouring labels)
    sym_x0 = min((min(s.rect[0] for s in r.samples) for r in rows if r.samples), default=x0 - 10 * hmed)
    left = max(prev_x1 + 0.5, sym_x0 - 1.0)
    from shapely import box as sbox
    for k, r in enumerate(rows):
        yc = (r.label_rect[1] + r.label_rect[3]) / 2
        prev = rows[k - 1].label_rect if k else None
        nxt = rows[k + 1].label_rect if k + 1 < len(rows) else None
        hh = r.label_rect[3] - r.label_rect[1]
        ylo = (prev[3] + r.label_rect[1]) / 2 if prev else r.label_rect[1] - 0.9 * hh
        yhi = (r.label_rect[3] + nxt[1]) / 2 if nxt else r.label_rect[3] + 0.9 * hh
        ylo = min(ylo, yc - 0.6 * hh)
        yhi = max(yhi, yc + 0.6 * hh)
        band = (left, ylo, r.label_rect[0] - 0.2, yhi)
        r.band = band
        found = []
        for i in tree.query(sbox(*band), predicate="intersects"):
            it = items[int(i)]
            c = rect_center(it.rect)
            if band[0] - 0.5 <= it.rect[0] and it.rect[2] <= band[2] + 0.6 * hmed and ylo <= c[1] <= yhi \
                    and rect_h(it.rect) < 3.5 * max(hh, hmed):
                found.append(it)
        if found:
            r.samples = sorted({id(s): s for s in found + r.samples}.values(), key=lambda s: s.seq)
    _one_symbol_per_row(rows)
    return rows


def _symbol_clusters(samples: List[Item]) -> List[List[Item]]:
    """Sample graphics -> separate symbols stacked in the column (items whose vertical extents
    overlap belong to one symbol; side-by-side colour variants stay together)."""
    its = sorted(samples, key=lambda it: it.rect[1])
    out: List[List[Item]] = []
    y1 = -1e18
    for it in its:
        if out and it.rect[1] < y1 - 0.3:            # real vertical overlap (touching = separate)
            out[-1].append(it)
            y1 = max(y1, it.rect[3])
        else:
            out.append([it])
            y1 = it.rect[3]
    return out


def _one_symbol_per_row(rows: List[LegendRow]):
    """Every legend row gets the ONE symbol drawn beside its own label. Row bands can reach the
    swatches of the rows above / below (tall text boxes, tight line spacing); those are removed, and a
    symbol is never shared by two rows - otherwise neighbouring items look 'identical'."""
    if not rows:
        return
    cy = [(r.label_rect[1] + r.label_rect[3]) / 2 for r in rows]
    first_line_cy = [(r.label_lines[0].rect[1] + r.label_lines[0].rect[3]) / 2 if r.label_lines else c
                     for r, c in zip(rows, cy)]
    # 1) a symbol (cluster) belongs to the row whose label is vertically closest to it
    owner: Dict[int, Tuple[float, int]] = {}
    for k, r in enumerate(rows):
        for cl in _symbol_clusters(r.samples):
            c = (min(it.rect[1] for it in cl) + max(it.rect[3] for it in cl)) / 2
            d = min(abs(c - cy[k]), abs(c - first_line_cy[k]))
            for it in cl:
                if id(it) not in owner or d < owner[id(it)][0]:
                    owner[id(it)] = (d, k)
    for k, r in enumerate(rows):
        mine = [it for it in r.samples if owner.get(id(it), (0.0, -1))[1] == k]
        # 2) still several stacked symbols -> keep the one closest to the label
        cls = _symbol_clusters(mine)
        if len(cls) > 1:
            def dist(cl):
                c = (min(it.rect[1] for it in cl) + max(it.rect[3] for it in cl)) / 2
                return min(abs(c - cy[k]), abs(c - first_line_cy[k]))
            mine = min(cls, key=dist)
        r.samples = sorted(mine, key=lambda s: s.seq)


# ---------------------------------------------------------------------------------------------
def detect_layout(pd: PageData, lay: Layout, viewport_rect: Optional[Rect], log: LogFn = noop_log) -> Layout:
    """Assign item roles (legend/annotation/layout/frame/map) and find the map region."""
    from shapely import STRtree, box as sbox
    W, H = pd.width, pd.height
    text = [t for t in pd.text if t.text or t.source == "glyph"]
    hmed = _median_text_h(text)
    counts = Counter()
    # --- legend ----------------------------------------------------------------------------
    if lay.legend_box is not None:
        for it in pd.items:
            if it.role:
                continue
            if rect_overlap_frac(it.rect, lay.legend_box) > 0.6:
                it.role = "legend"
    # --- page frame / sheet border ------------------------------------------------------------
    for it in pd.items:
        if it.role:
            continue
        w, h = rect_w(it.rect), rect_h(it.rect)
        if (w > 0.85 * W and h > 0.85 * H) or ((w > 0.8 * W or h > 0.8 * H) and min(w, h) < 3
                                               and _near_border(it.rect, W, H)):
            it.role = "frame"
    # --- images (logos, photos) --------------------------------------------------------------
    img_rects = [r for r in pd.images if rect_area(r) < 0.3 * W * H]
    # --- text-related layout boxes (callouts, title boxes) -------------------------------------
    trects = [t.rect for t in text]
    ttree = STRtree([sbox(*r) for r in trects]) if trects else None
    ann_boxes: List[Rect] = []
    for it in pd.items:
        if it.role or ttree is None:
            continue
        if it.size > 0.4 * max(W, H) or rect_area(it.rect) <= 0:
            continue
        hits = [trects[int(i)] for i in ttree.query(sbox(*it.rect), predicate="intersects")]
        if not hits:
            continue
        from shapely.geometry import Polygon as SPoly, Point as SPt
        from .common import path_length
        best = None
        for p, c in zip(it.paths, it.closed):
            if c and len(p) >= 4:
                try:
                    q = SPoly(p).buffer(0)
                except Exception:
                    continue
                if best is None or q.area > best.area:
                    best = q
        if best is None and it.has_stroke:
            # box drawn as separate / unclosed segments: use its bounding box if the strokes go around it
            per = 2 * (rect_w(it.rect) + rect_h(it.rect))
            if sum(path_length(p) for p in it.paths) >= 0.85 * per and min(rect_w(it.rect), rect_h(it.rect)) > 2:
                best = sbox(*it.rect)
        if best is None or best.area <= 0:
            continue
        inside = [t for t in hits if best.contains(SPt(rect_center(t))) and rect_overlap_frac(t, it.rect) > 0.5]
        inside_txt = [x for x in text if x.rect in inside and len(x.text.strip()) >= 2]
        if not inside_txt:
            continue
        # a label box is a light/empty background with the text spanning most of its width;
        # a coloured symbol with a letter inside (e.g. a sprinkler head) is not
        if it.has_fill and not (is_near_white(it.fill, 40)):
            continue
        if max(rect_w(t.rect) for t in inside_txt) < 0.45 * rect_w(it.rect) and \
                max(t.h for t in inside_txt) <= 2.2 * hmed:
            continue
        inside = [t.rect for t in inside_txt]
        tarea = sum(rect_area(t) for t in inside)
        big_text = max(rect_h(t) for t in inside) > 2.2 * hmed
        if tarea > 0.18 * best.area or (big_text and tarea > 0.06 * best.area):
            it.role = "annotation"
            ann_boxes.append(it.rect)
    # title boxes drawn as four separate lines around large text
    big = [t for t in text if t.h > 2.2 * hmed and t.text]
    if big:
        blocks: List[List[float]] = []
        for t in sorted(big, key=lambda t: (t.rect[1], t.rect[0])):
            g = list(rect_inflate(t.rect, 1.2 * t.h))
            for b in blocks:
                if rect_hit(tuple(b), tuple(g)):
                    b[0] = min(b[0], g[0]); b[1] = min(b[1], g[1]); b[2] = max(b[2], g[2]); b[3] = max(b[3], g[3])
                    break
            else:
                blocks.append(g)
        segs = [it for it in pd.items if not it.role and it.has_stroke and not it.has_fill and len(it.paths) == 1
                and len(it.paths[0]) == 2 and (rect_w(it.rect) < 1.0 or rect_h(it.rect) < 1.0)]
        for b in blocks:
            bh = (b[3] - b[1])
            near = [s for s in segs if rect_hit(s.rect, tuple(rect_inflate(tuple(b), 0.8 * bh)))]
            hs = [s for s in near if rect_h(s.rect) < 1.0 and rect_w(s.rect) > 0.6 * (b[2] - b[0])]
            vs = [s for s in near if rect_w(s.rect) < 1.0 and rect_h(s.rect) > 0.6 * (b[3] - b[1])]
            top = [s for s in hs if s.rect[1] <= b[1] + 0.3 * bh]
            bot = [s for s in hs if s.rect[3] >= b[3] - 0.3 * bh]
            if top and bot:
                y0 = max(s.rect[1] for s in top); y1 = min(s.rect[3] for s in bot)
                x0 = min(min(s.rect[0] for s in top), min(s.rect[0] for s in bot))
                x1 = max(max(s.rect[2] for s in top), max(s.rect[2] for s in bot))
                box = (x0, y0, x1, y1)
                for s in top + bot + vs:
                    s.role = "annotation"
                ann_boxes.append(rect_inflate(box, 0.5))
    # everything drawn inside a title/label box belongs to it (outlined lettering, logos)
    big_boxes = [b for b in ann_boxes if rect_area(b) > 0]
    if big_boxes:
        btree = STRtree([sbox(*b) for b in big_boxes])
        for it in pd.items:
            if it.role:
                continue
            hit = btree.query(sbox(*it.rect), predicate="within")
            if len(hit):
                it.role = "annotation"
    # leader lines touching callout boxes (+ the dots/arrow heads at their far end)
    leader_ends: List = []
    if ann_boxes:
        atree = STRtree([sbox(*rect_inflate(b, 1.5)) for b in ann_boxes])
        for it in pd.items:
            if it.role or not it.has_stroke or it.has_fill:
                continue
            if it.size > 0.25 * max(W, H) or len(it.paths) > 3:
                continue
            ends = [p[0] for p in it.paths] + [p[-1] for p in it.paths]
            from shapely import points as spoints
            hit = False
            for e in ends:
                if len(atree.query(spoints(e[0], e[1]), predicate="intersects")):
                    hit = True
                    break
            if hit and all(not c for c in it.closed):
                it.role = "annotation"
                leader_ends.extend(ends)
    if leader_ends:
        from shapely import points as spoints
        etree = STRtree(spoints(np.asarray(leader_ends)))
        for it in pd.items:
            if it.role or it.size > max(4.0, 1.2 * hmed):
                continue
            if len(etree.query(sbox(*rect_inflate(it.rect, 0.8)), predicate="intersects")):
                it.role = "annotation"
    # boxes that frame a logo image
    for it in pd.items:
        if it.role:
            continue
        for ir in img_rects:
            if rect_overlap_frac(ir, it.rect) > 0.9 and rect_area(it.rect) < 2.5 * rect_area(ir):
                it.role = "layout"
                break
            if rect_overlap_frac(it.rect, ir) > 0.95:
                it.role = "layout"
                break
    # north arrow / scale bar graphics next to their captions
    for t in text:
        s = t.text.strip()
        if not (NORTH_RE.match(s) or SCALE_RE.search(s)):
            continue
        hh = max(t.h, hmed)
        zone = (t.rect[0] - 4 * hh, t.rect[1] - 7 * hh, t.rect[2] + 4 * hh, t.rect[3] + 3 * hh)
        for it in pd.items:
            if it.role or it.size > 8 * hh:
                continue
            if rect_overlap_frac(it.rect, zone) > 0.95:
                it.role = "layout"
    # --- map region -------------------------------------------------------------------------
    region, method = None, ""
    if viewport_rect is not None:
        region, method = viewport_rect, "PDF viewport (/VP)"
    else:
        region, method = _density_region(pd, W, H)
    lay.map_region = region
    lay.map_method = method
    if region is not None:
        rw, rh = rect_w(region), rect_h(region)
        for it in pd.items:
            if it.role:
                continue
            if rect_overlap_frac(it.rect, region) < 0.5:
                it.role = "layout"
            elif rect_w(it.rect) >= 0.93 * rw and rect_h(it.rect) >= 0.93 * rh:
                it.role = "frame"                     # neat line / viewport border around the map
    for it in pd.items:
        if not it.role:
            it.role = "map"
        counts[it.role] += 1
    lay.annotation_boxes = ann_boxes
    lay.counts = dict(counts)
    log(f"  Map region: {', '.join(f'{v:.0f}' for v in region) if region else 'n/a'} ({method}); "
        f"objects: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())))
    return lay


def _near_border(r: Rect, W: float, H: float, tol: float = 0.12) -> bool:
    return (r[0] < tol * W or r[2] > (1 - tol) * W) or (r[1] < tol * H or r[3] > (1 - tol) * H)


def _rect_subpaths(it: Item) -> List[Rect]:
    out = []
    for p, c in zip(it.paths, it.closed):
        if not c or len(p) not in (4, 5, 6):
            continue
        q = p[:-1] if np.allclose(p[0], p[-1]) else p
        if len(q) != 4:
            continue
        xs, ys = q[:, 0], q[:, 1]
        # axis aligned: every vertex shares x with one neighbour and y with the other
        ux = np.unique(np.round(xs, 1))
        uy = np.unique(np.round(ys, 1))
        if len(ux) == 2 and len(uy) == 2:
            out.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
    return out


def _density_region(pd: PageData, W: float, H: float) -> Tuple[Optional[Rect], str]:
    """Largest dense cluster of drawing objects = map body."""
    from scipy import ndimage
    pts = [rect_center(it.rect) for it in pd.items if not it.role]
    if len(pts) < 10:
        return (0.0, 0.0, W, H), "whole page"
    n = int(np.clip(np.sqrt(len(pts)) * 2.5, 10, 120))      # coarser grid for sparse drawings
    gx, gy = W / n, H / n
    grid = np.zeros((n + 1, n + 1), np.int32)
    for x, y in pts:
        i, j = int(min(n, max(0, y / gy))), int(min(n, max(0, x / gx)))
        grid[i, j] += 1
    occ = grid > 0
    occ = ndimage.binary_dilation(occ, iterations=2)
    lab, k = ndimage.label(occ)
    if k == 0:
        return (0.0, 0.0, W, H), "whole page"
    weights = ndimage.sum(grid, lab, index=range(1, k + 1))
    best = int(np.argmax(weights)) + 1
    total = float(grid.sum())
    # also keep any other component with >= 15 % of the objects (map split by a river etc.)
    keep = [best] + [i + 1 for i, w in enumerate(weights) if i + 1 != best and w >= 0.15 * total]
    mask = np.isin(lab, keep)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r = (max(0.0, cols[0] * gx - gx), max(0.0, rows[0] * gy - gy), min(W, (cols[-1] + 2) * gx),
         min(H, (rows[-1] + 2) * gy))
    share = float(sum(weights[i - 1] for i in keep)) / max(1.0, total)
    if share < 0.5:          # no dominant cluster: use everything that is not legend / layout
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        rr = [it.rect for it in pd.items if not it.role]
        r = (min(q[0] for q in rr), min(q[1] for q in rr), max(q[2] for q in rr), max(q[3] for q in rr))
        return r, "extent of all drawing objects (no dominant cluster)"
    return r, f"densest drawing cluster ({share:.0%} of objects)"
