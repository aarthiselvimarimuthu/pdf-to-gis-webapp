"""Step 7 for scanned / image-only maps: computer-vision extraction.

  legend swatches (vector legend if present, otherwise colour patches next to OCR labels)
  -> per-pixel colour classification in CIE Lab (tolerant matching)
  -> polygons: cleaned colour masks -> contours (with holes)
  -> lines:    thin colour masks -> skeleton -> traced centre-lines
  -> points:   template matching of the legend symbol (multi-scale) + non-maximum suppression
  -> leftover colours: clustered and written to Unknown_* layers.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from .common import (LINE, POINT, POLYGON, UNKNOWN_NAME, LogFn, TextLine, clean_layer_name, hex_lab, noop_log,
                     rect_overlap_frac, rgb_hex)
from .layout import LEGEND_TITLE_RE, Layout
from .legend import LegendEntry
from .matching import Feature, MatchResult, style_id

MAX_PIX = 24e6


def _lab_img(rgb: np.ndarray) -> np.ndarray:
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def paper_background(img: np.ndarray, lab: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    """Background (paper) mask + sheet mask for scans and phone photos.

    White paper keeps the simple rule (very light = background). Toned / photographed paper
    (beige blueprints, uneven lighting, shadows) is compared with its *local* paper colour instead:
    ink = clearly darker or clearly differently coloured than the paper around it.
    The sheet mask removes the table / wall around a photographed sheet."""
    import cv2
    H, W = img.shape[:2]
    mn = img.astype(np.int16).min(axis=2)
    f = min(1.0, 900.0 / max(H, W))
    small = cv2.resize(lab, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
    Ls = small[..., 0].astype(np.float32)
    # ---- sheet: largest bright connected region (only used when it is clearly smaller than the image)
    sheet = None
    paper_L = float(np.percentile(Ls, 75))
    bright = (Ls > 0.55 * paper_L).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        comp = (lbl == k).astype(np.uint8)
        inv = (1 - comp).astype(np.uint8)                       # fill holes = everything not reachable
        ff = inv.copy()                                          # from the image border
        m2 = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8)
        for (x, y) in ((0, 0), (ff.shape[1] - 1, 0), (0, ff.shape[0] - 1), (ff.shape[1] - 1, ff.shape[0] - 1)):
            if ff[y, x]:
                cv2.floodFill(ff, m2, (x, y), 2)
        comp = (ff != 2).astype(np.uint8)
        frac = comp.mean()
        if 0.2 <= frac <= 0.97:
            comp = cv2.erode(comp, np.ones((5, 5), np.uint8))
            sheet = cv2.resize(comp, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    inside = sheet if sheet is not None else np.ones((H, W), bool)
    light = float(np.percentile(mn[inside], 90)) if inside.any() else 255.0
    if light >= 238:
        return mn > 232, sheet, "white paper"
    # ---- toned / photographed paper: local paper colour --------------------------------------------
    ks = max(3, int(round(min(Ls.shape) / 40)) | 1)
    bgL = cv2.morphologyEx(Ls, cv2.MORPH_CLOSE, np.ones((ks, ks), np.uint8))      # remove thin dark ink
    bgL = cv2.medianBlur(bgL.astype(np.float32), 5) if ks <= 5 else cv2.blur(bgL, (ks, ks))
    bga = cv2.medianBlur(np.ascontiguousarray(small[..., 1]).astype(np.float32), 5)
    bgb = cv2.medianBlur(np.ascontiguousarray(small[..., 2]).astype(np.float32), 5)
    up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    bgL, bga, bgb = up(bgL), up(bga), up(bgb)
    dL = bgL - lab[..., 0]
    dC = np.hypot(lab[..., 1] - bga, lab[..., 2] - bgb)
    ink = (dL > 9.0) | (dC > 16.0)
    if sheet is None:
        sheet = _frame_region(ink)
    return ~ink, sheet, "toned/photographed paper (local background)"


def _frame_region(ink: np.ndarray) -> Optional[np.ndarray]:
    """Inside of the drawing's neat-line frame: the largest closed four-sided outline in the ink mask
    (keeps tape, neighbouring sheets and the table of a phone photo out of the map)."""
    import cv2
    H, W = ink.shape
    f = min(1.0, 1200.0 / max(H, W))
    sm = cv2.resize(ink.astype(np.uint8), (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA)
    sm = cv2.dilate((sm > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(sm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    A = sm.shape[0] * sm.shape[1]
    best, ba = None, 0.0
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.3 * A or a > 0.97 * A or a <= ba:
            continue
        q = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(q) == 4 and cv2.isContourConvex(q):
            best, ba = q, a
    if best is None:
        return None
    m = np.zeros(sm.shape, np.uint8)
    cv2.fillConvexPoly(m, best.reshape(-1, 2), 1)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0


def _raster_legend(pd, img: np.ndarray, zoom: float, log: LogFn) -> Tuple[List[LegendEntry], Optional[tuple]]:
    """Legend from OCR labels + colour patches to their left (image-only legends)."""
    titles = [t for t in pd.text if LEGEND_TITLE_RE.match(t.text or "")]
    if not titles:
        return [], None
    t0 = titles[0]
    cands = [t for t in pd.text if t is not t0 and t.text and t.rect[1] > t0.rect[1] and
             abs(t.rect[0] - t0.rect[0]) < 12 * max(t0.h, 6) and sum(c.isalpha() for c in t.text) >= 2]
    if not cands:
        return [], None
    # legend labels share a left edge: keep the dominant x0 column
    hh = float(np.median([t.h for t in cands]))
    col = Counter(round(t.rect[0] / max(1.5 * hh, 1)) for t in cands).most_common(1)[0][0]
    cands = [t for t in cands if abs(round(t.rect[0] / max(1.5 * hh, 1)) - col) <= 1]
    cands.sort(key=lambda t: t.rect[1])
    entries: List[LegendEntry] = []
    box = list(t0.rect)
    last_y = t0.rect[3]
    for t in cands:
        h = max(t.h, 4)
        if t.rect[1] - last_y > 4 * h:
            break
        x1 = t.rect[0] - 0.3 * h
        x0 = x1 - 6 * h
        y0, y1 = t.rect[1] - 0.2 * h, t.rect[3] + 0.2 * h
        X0, X1 = int(max(0, x0 * zoom)), int(max(0, x1 * zoom))
        Y0, Y1 = int(max(0, y0 * zoom)), int(max(0, y1 * zoom))
        patch = img[Y0:Y1, X0:X1]
        if patch.size == 0:
            continue
        ink = patch.astype(np.int16).min(axis=2) < 225
        if ink.mean() < 0.05:
            continue
        ys, xs = np.nonzero(ink)
        sub = patch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        px = sub.reshape(-1, 3).astype(np.int16)
        q = np.clip((px // 12) * 12 + 6, 0, 255)
        col = Counter(map(tuple, q[(px.min(axis=1) < 225)].tolist())).most_common(1)
        if not col:
            continue
        hexc = rgb_hex(*col[0][0])
        pw, ph = (xs.max() - xs.min() + 1) / zoom, (ys.max() - ys.min() + 1) / zoom
        fill_ratio = float(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1].mean())
        e = LegendEntry(len(entries) + 1, t.text.strip(), clean_layer_name(t.text), "", t.conf, source="raster")
        e.display_color = hexc
        e.sample_rect = (X0 / zoom + xs.min() / zoom, Y0 / zoom + ys.min() / zoom, X0 / zoom + xs.max() / zoom,
                         Y0 / zoom + ys.max() / zoom)
        if pw >= 2.2 * h * 0.5 and ph <= 0.45 * h and pw / max(ph, 0.1) >= 4:
            e.geom, e.kind, e.line_color, e.line_width, e.geom_conf = LINE, "line", hexc, ph, 0.75
        elif fill_ratio >= 0.6 and pw >= 1.1 * h * 0.8:
            e.geom, e.kind, e.fill, e.geom_conf = POLYGON, "filled area", hexc, 0.8
        else:
            e.geom, e.kind, e.geom_conf = POINT, "marker", 0.65
            e.size = max(pw, ph)
        e.geom_reason = f"raster legend patch {pw:.0f} x {ph:.0f} pt"
        entries.append(e)
        box = [min(box[0], x0), min(box[1], y0), max(box[2], t.rect[2]), max(box[3], y1)]
        last_y = t.rect[3]
    if entries:
        log(f"  Raster legend: {len(entries)} entries read from colour patches next to OCR labels")
    return entries, tuple(box) if entries else None


def _trace_skeleton(sk: np.ndarray) -> List[np.ndarray]:
    """Skeleton pixels -> poly-lines (split at junctions)."""
    H, W = sk.shape
    pts = set(zip(*np.nonzero(sk)))
    nb = lambda y, x: [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                       if (dy or dx) and (y + dy, x + dx) in pts]
    deg = {p: len(nb(*p)) for p in pts}
    visited = set()
    lines = []
    starts = [p for p, d in deg.items() if d != 2] + [p for p, d in deg.items() if d == 2]
    for s in starts:
        for n in nb(*s):
            if (s, n) in visited or (n, s) in visited:
                continue
            path = [s, n]
            visited.add((s, n))
            prev, cur = s, n
            while deg.get(cur, 0) == 2:
                nxt = [q for q in nb(*cur) if q != prev]
                if not nxt or (cur, nxt[0]) in visited:
                    break
                visited.add((cur, nxt[0]))
                prev, cur = cur, nxt[0]
                path.append(cur)
            if len(path) >= 3:
                lines.append(np.array([(x, y) for y, x in path], float))
    return lines


def extract_raster(pd, lay: Layout, entries: List[LegendEntry], opts, log: LogFn = noop_log,
                   cancel=None) -> MatchResult:
    import cv2
    from .vector import _thin
    W, H = pd.width, pd.height
    zoom = min(opts.raster_dpi / 72.0, math.sqrt(MAX_PIX / max(W * H, 1)))
    img = pd.render((0, 0, W, H), zoom)
    log(f"  raster analysis at {zoom * 72:.0f} dpi ({img.shape[1]} x {img.shape[0]} px)")
    if not entries:
        entries, lbox = _raster_legend(pd, img, zoom, log)
        from .legend import _find_identical, _unique_layer_names
        _unique_layer_names(entries)
        _find_identical(entries)
        if lbox:
            lay.legend_box = lbox
            lay.legend_found = True
            lay.legend_method = "raster legend (OCR labels + colour patches)"
            lay.legend_conf = 0.6
    lab = _lab_img(img)
    mask_valid = np.ones(img.shape[:2], bool)
    # map region = largest image unless a region was found
    if pd.images:
        big = max(pd.images, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
        reg = big
    else:
        reg = lay.map_region or (0, 0, W, H)
    m = np.zeros_like(mask_valid)
    m[int(reg[1] * zoom):int(reg[3] * zoom), int(reg[0] * zoom):int(reg[2] * zoom)] = True
    mask_valid &= m
    if lay.legend_box:
        b = lay.legend_box
        mask_valid[int(b[1] * zoom):int(b[3] * zoom) + 1, int(b[0] * zoom):int(b[2] * zoom) + 1] = False
    for t in pd.text:                                         # text is not a map feature
        r = t.rect
        mask_valid[max(0, int(r[1] * zoom) - 1):int(r[3] * zoom) + 2, max(0, int(r[0] * zoom) - 1):int(r[2] * zoom) + 2] = False
    bg, sheet, bg_how = paper_background(img, lab)
    if sheet is not None:
        mask_valid &= sheet
        log("  raster: sheet edge detected - area outside the sheet ignored")
    log(f"  raster background: {bg_how}")
    work = mask_valid & ~bg
    feats: List[Feature] = []
    px_area = (1 / zoom) ** 2
    min_area_px = max(12, int(4.0 / px_area))                 # >= 4 pt^2
    used = np.zeros_like(work)
    k = np.ones((3, 3), np.uint8)
    # --- known colours -----------------------------------------------------------------------
    for e in entries:
        if e.skip or not e.geom:
            continue
        if cancel and cancel():
            break
        col = e.fill if e.geom == POLYGON else (e.line_color if e.geom == LINE else e.display_color)
        if not col:
            continue
        L, A, B = hex_lab(col)
        d = np.sqrt((lab[..., 0] - L) ** 2 + (lab[..., 1] - A) ** 2 + (lab[..., 2] - B) ** 2)
        tol = 12.0
        cm = (d <= tol) & work & ~used
        if e.geom == POINT:
            continue                                         # handled below by template matching
        cm8 = cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_OPEN if e.geom == POLYGON else cv2.MORPH_CLOSE, k)
        if e.geom == POLYGON:
            cm8 = cv2.morphologyEx(cm8, cv2.MORPH_CLOSE, k)
            cnts, hier = cv2.findContours(cm8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is None:
                continue
            hier = hier[0]
            for i, c in enumerate(cnts):
                if hier[i][3] != -1 or cv2.contourArea(c) < min_area_px:
                    continue
                shell = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) / zoom
                holes = []
                j = hier[i][2]
                while j != -1:
                    if cv2.contourArea(cnts[j]) >= min_area_px:
                        holes.append(cv2.approxPolyDP(cnts[j], 1.0, True).reshape(-1, 2) / zoom)
                    j = hier[j][0]
                if len(shell) < 3:
                    continue
                try:
                    p = Polygon(shell, [h for h in holes if len(h) >= 3]).buffer(0)
                except Exception:
                    continue
                if p.is_empty:
                    continue
                for poly in getattr(p, "geoms", [p]):
                    mean_d = float(d[cm8 > 0].mean()) if cm8.any() else tol
                    conf = max(0.4, 1.0 - mean_d / (2 * tol)) * e.label_conf
                    f = Feature(poly, POLYGON, e.layer, e.label, e.label, e.category, e.idx, "KNOWN", conf, 0.85,
                                method="raster-cv", fill=col, style_id=style_id("R", e.idx))
                    if conf < 0.75:
                        f.review_why.append(f"raster colour match {conf:.2f}")
                    feats.append(f)
            used |= cm8 > 0
        else:
            sk = _thin(cm8 > 0)
            for ln in _trace_skeleton(sk):
                if len(ln) < 4:
                    continue
                g = LineString(ln / zoom).simplify(0.6 / zoom * 2)
                if g.length < 3:
                    continue
                feats.append(Feature(g, LINE, e.layer, e.label, e.label, e.category, e.idx, "KNOWN",
                                     0.7 * e.label_conf, 0.75, method="raster-cv", stroke=col,
                                     style_id=style_id("R", e.idx), review_why=["line traced from raster pixels"]))
            used |= cm8 > 0
    # --- point symbols: template matching -------------------------------------------------------
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    for e in entries:
        if e.skip or e.geom != POINT or not e.sample_rect:
            continue
        r = e.sample_rect
        tpl = gray[int(r[1] * zoom):int(r[3] * zoom) + 1, int(r[0] * zoom):int(r[2] * zoom) + 1]
        if tpl.size < 16 or min(tpl.shape) < 4:
            continue
        hits = []
        for s in (0.6, 0.8, 1.0, 1.25):
            t = cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if min(t.shape) < 4 or t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.nonzero(res >= 0.78)
            for y, x in zip(ys, xs):
                cx, cy = x + t.shape[1] / 2, y + t.shape[0] / 2
                if mask_valid[int(cy), int(cx)]:
                    hits.append((float(res[y, x]), cx, cy, max(t.shape)))
        hits.sort(reverse=True)
        kept = []
        for sc, cx, cy, sz in hits:
            if all(math.hypot(cx - k2[1], cy - k2[2]) > 0.6 * sz for k2 in kept):
                kept.append((sc, cx, cy, sz))
        for sc, cx, cy, sz in kept:
            feats.append(Feature(Point(cx / zoom, cy / zoom), POINT, e.layer, e.label, e.label, e.category, e.idx,
                                 "KNOWN", sc * e.label_conf, 0.85, method="raster-cv", fill=e.display_color,
                                 style_id=style_id("R", e.idx), review_why=[] if sc > 0.88 else [f"template match {sc:.2f}"]))
    # --- unknown colours ---------------------------------------------------------------------------
    rest = work & ~used
    if rest.sum() > min_area_px:
        px = lab[rest]
        q = np.round(px / np.array([8.0, 10.0, 10.0])).astype(np.int32)
        keys, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        big = np.argsort(-cnt)[:10]
        lab_map = np.full(rest.shape, -1, np.int32)
        idx = np.nonzero(rest)
        lab_map[idx] = inv.reshape(-1)
        for b in big:
            if cnt[b] < 20 * min_area_px:
                continue
            cm8 = (lab_map == b).astype(np.uint8)
            cm8 = cv2.morphologyEx(cm8, cv2.MORPH_CLOSE, k)
            Lc, Ac, Bc = keys[b] * np.array([8.0, 10.0, 10.0])
            rgb = cv2.cvtColor(np.uint8([[[Lc * 255 / 100, Ac + 128, Bc + 128]]]), cv2.COLOR_LAB2RGB)[0, 0]
            hexc = rgb_hex(*rgb)
            sid = style_id("RU", hexc)
            n, lbl, stats, _ = cv2.connectedComponentsWithStats(cm8, 8)
            for i in range(1, n):
                x, y, w, h, a = stats[i]
                if a < min_area_px:
                    continue
                comp = (lbl[y:y + h, x:x + w] == i).astype(np.uint8)
                fill_ratio = a / max(w * h, 1)
                thin = min(w, h) <= 4 or (fill_ratio < 0.25 and max(w, h) > 12)
                if max(w, h) / zoom <= 6 and fill_ratio > 0.3:
                    g = Point((x + w / 2) / zoom, (y + h / 2) / zoom)
                    gt = POINT
                elif thin:
                    sk = _thin(comp > 0)
                    lines = _trace_skeleton(sk)
                    for ln in lines:
                        if len(ln) >= 4:
                            gl = LineString((ln + [x, y]) / zoom).simplify(1.0 / zoom)
                            if gl.length > 3:
                                feats.append(Feature(gl, LINE, "Unknown_Line", "Unknown", "", "Unknown", 0, UNKNOWN_NAME,
                                                     0.0, 0.6, method="raster-cv", stroke=hexc, style_id=sid,
                                                     review_why=["colour not in the legend (raster)"]))
                    continue
                else:
                    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts:
                        continue
                    c = max(cnts, key=cv2.contourArea)
                    pts = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + [x, y]
                    if len(pts) < 3:
                        continue
                    g = Polygon(pts / zoom).buffer(0)
                    gt = POLYGON
                    if g.is_empty:
                        continue
                    if g.geom_type != "Polygon":
                        g = max(g.geoms, key=lambda p: p.area)
                feats.append(Feature(g, gt, f"Unknown_{gt}", "Unknown", "", "Unknown", 0, UNKNOWN_NAME, 0.0, 0.6,
                                     method="raster-cv", fill=hexc, style_id=sid,
                                     review_why=["colour not in the legend (raster)"]))
    from .matching import _ambiguity
    _ambiguity(feats, {e.idx: e for e in entries})
    for f in feats:
        f.review = bool(f.review_why) or f.confidence < 0.75
    st: Dict[int, dict] = {e.idx: dict(Point=0, Line=0, Polygon=0, review=0, mean_conf=0.0) for e in entries}
    for f in feats:
        if f.entry in st:
            st[f.entry][f.gtype] += 1
            st[f.entry]["review"] += int(f.review)
    log(f"  raster: {len(feats):,} features ({sum(1 for f in feats if f.entry):,} matched to the legend)")
    if entries and not lay.legend_rows:
        pd.notes.append("legend read from the raster image")
    res = MatchResult(feats, st, [], 0, ["raster map: geometry traced from pixels - positional accuracy is limited "
                                         "by the scan resolution"])
    res.knockouts = 0
    res.entries = entries
    return res
