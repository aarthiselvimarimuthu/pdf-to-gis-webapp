"""Step 1-2: open the PDF, analyse every page, load vector items, recover text (PDF text layer,
OCR for unreadable fonts, OCR / glyph detection for text drawn as vector outlines)."""
from __future__ import annotations

import os
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import ocr as ocrmod
from .common import (Item, LogFn, Rect, TextLine, flatten_items, noop_log, parse_dashes, rect_area,
                     rect_center, rect_norm, rect_size, to_hex)

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore


@dataclass
class PageSummary:
    number: int                    # 1-based
    width: float
    height: float
    n_drawings: int
    n_images: int
    image_cover: float             # fraction of page covered by raster images
    n_chars: int
    text_quality: str              # good | partial | garbled | none
    map_score: float
    kind: str                      # vector | raster | hybrid | text/empty


class PageRenderer:
    """Renders page regions to RGB arrays through a cached DisplayList (fast for heavy pages)."""

    def __init__(self, page):
        self.page = page
        self._dl = None

    @property
    def dl(self):
        if self._dl is None:
            self._dl = self.page.get_displaylist()
        return self._dl

    def __call__(self, clip: Rect, zoom: float) -> np.ndarray:
        r = fitz.Rect(*clip) & self.page.rect
        if r.is_empty:
            return np.zeros((0, 0, 3), np.uint8)
        pix = self.dl.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=r, alpha=False)
        a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        return np.ascontiguousarray(a[:, :, :3])


@dataclass
class PageData:
    path: str
    doc: "fitz.Document"
    page: "fitz.Page"
    number: int                                  # 1-based
    rect: Rect
    items: List[Item]
    images: List[Rect]
    text: List[TextLine]
    text_quality: str
    ocgs: List[str]
    producer: str
    creator: str
    kind: str
    ocr_used: str = ""                            # description of OCR work done
    glyph_items: int = 0                          # vector items recognised as text outlines
    notes: List[str] = field(default_factory=list)
    render: Optional[PageRenderer] = None

    @property
    def width(self) -> float:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> float:
        return self.rect[3] - self.rect[1]


# ---------------------------------------------------------------------------------------------
# Text quality
# ---------------------------------------------------------------------------------------------
def _char_ok(ch: str) -> bool:
    if ch.isspace():
        return True
    cat = unicodedata.category(ch)
    if cat.startswith("C"):          # control / private use / unassigned
        return False
    return ch != "�"


def text_is_garbled(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    bad = sum(1 for ch in s if not _char_ok(ch))
    if bad / len(s) > 0.2:
        return True
    # symbol soup without letters/digits (typical of Type3 fonts without ToUnicode)
    alnum = sum(1 for ch in s if ch.isalnum())
    return len(s) >= 4 and alnum / len(s) < 0.3


def pdf_text_lines(page) -> List[TextLine]:
    out = _pdf_text_lines(page)
    if page.rotation % 360:
        m = page.rotation_matrix
        for t in out:
            r = fitz.Rect(*t.rect) * m
            t.rect = (r.x0, r.y0, r.x1, r.y1)
    return out


def _pdf_text_lines(page) -> List[TextLine]:
    out: List[TextLine] = []
    try:
        d = page.get_text("dict", flags=fitz.TEXTFLAGS_TEXT if hasattr(fitz, "TEXTFLAGS_TEXT") else 0)
    except Exception:
        d = page.get_text("dict")
    # fonts without a usable Unicode map produce garbage for *every* span -> judge per font
    fstat: Dict[str, List[int]] = {}
    for b in d.get("blocks", []):
        for ln in b.get("lines", []):
            for s in ln.get("spans", []):
                t = s.get("text", "")
                if t.strip():
                    st = fstat.setdefault(s.get("font", ""), [0, 0])
                    st[0] += 1
                    st[1] += 1 if text_is_garbled(t) else 0
    bad_fonts = {f for f, (n, nb) in fstat.items() if nb >= 0.5 * n}
    for b in d.get("blocks", []):
        for ln in b.get("lines", []):
            spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            # split a line into separate entries where the horizontal gap between spans is large
            groups: List[List[dict]] = [[spans[0]]]
            for s in spans[1:]:
                prev = groups[-1][-1]
                gap = s["bbox"][0] - prev["bbox"][2]
                if gap > 2.5 * max(prev.get("size", 6), 4):
                    groups.append([s])
                else:
                    groups[-1].append(s)
            for g in groups:
                txt = "".join(s["text"] for s in g).strip()
                x0 = min(s["bbox"][0] for s in g)
                y0 = min(s["bbox"][1] for s in g)
                x1 = max(s["bbox"][2] for s in g)
                y1 = max(s["bbox"][3] for s in g)
                size = float(np.median([s.get("size", y1 - y0) for s in g]))
                bold = any("bold" in s.get("font", "").lower() or (s.get("flags", 0) & 16) for s in g)
                garbled = any(s.get("font", "") in bad_fonts for s in g)
                tl = TextLine((x0, y0, x1, y1), re.sub(r"\s+", " ", txt), "pdf", 0.0 if garbled else 1.0,
                              size, bold)
                if garbled:
                    tl.source = "garbled"
                out.append(tl)
    return out


def clean_ocr_text(s: str) -> str:
    s = s.strip().strip("[]|{}").strip()
    s = re.sub(r"[,;!|\]\[]+$", "", s).strip()
    return s


def summarize_page(doc, pno: int) -> PageSummary:
    page = doc[pno]
    pr = page.rect
    try:
        n_dr = len(page.get_cdrawings())
    except Exception:
        n_dr = len(page.get_drawings())
    imgs = []
    try:
        for inf in page.get_image_info():
            r = fitz.Rect(inf["bbox"]) & pr
            if not r.is_empty:
                imgs.append(r)
    except Exception:
        pass
    cover = min(1.0, sum(r.width * r.height for r in imgs) / max(1.0, pr.width * pr.height))
    txt = page.get_text()
    n_chars = len(txt.strip())
    if n_chars == 0:
        tq = "none"
    else:
        lines = [l for l in txt.splitlines() if l.strip()]
        bad = sum(1 for l in lines if text_is_garbled(l))
        tq = "good" if bad <= 0.1 * len(lines) else ("garbled" if bad >= 0.7 * len(lines) else "partial")
    if n_dr >= 200:
        kind = "hybrid" if cover > 0.4 else "vector"
    elif cover > 0.3:
        kind = "raster"
    elif n_dr > 0:
        kind = "vector"
    else:
        kind = "text/empty"
    score = n_dr + 20000.0 * cover
    return PageSummary(pno + 1, pr.width, pr.height, n_dr, len(imgs), cover, n_chars, tq, score, kind)


def analyze_document(path: str, log: LogFn = noop_log) -> Tuple["fitz.Document", List[PageSummary]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    doc = fitz.open(path)
    if doc.needs_pass:
        raise ValueError("PDF is password protected")
    summaries = [summarize_page(doc, i) for i in range(len(doc))]
    for s in summaries:
        log(f"  page {s.number}: {s.width:.0f}x{s.height:.0f} pt, {s.n_drawings:,} vector objects, "
            f"{s.n_images} image(s) covering {s.image_cover:.0%}, text {s.text_quality} -> {s.kind}")
    return doc, summaries


def pick_map_pages(summaries: List[PageSummary]) -> List[int]:
    """1-based page numbers that look like maps (best first)."""
    cands = [s for s in summaries if s.kind != "text/empty"]
    if not cands:
        return [summaries[0].number] if summaries else []
    best = max(c.map_score for c in cands)
    keep = [c for c in cands if c.map_score >= 0.25 * best]
    return [c.number for c in sorted(keep, key=lambda c: -c.map_score)]


# ---------------------------------------------------------------------------------------------
# Vector items
# ---------------------------------------------------------------------------------------------
def load_items(page, log: LogFn = noop_log) -> List[Item]:
    t0 = time.time()
    try:
        raw = page.get_cdrawings()
    except Exception:
        raw = page.get_drawings()
    items: List[Item] = []
    mat = None
    if page.rotation % 360:
        m = page.rotation_matrix          # unrotated page space -> displayed (rotated) page space
        mat = (m.a, m.b, m.c, m.d, m.e, m.f)
    for i, d in enumerate(raw):
        typ = d.get("type") or "s"
        fill = to_hex(d.get("fill")) if typ in ("f", "fs") else None
        stroke = to_hex(d.get("color")) if typ in ("s", "fs") else None
        fop = d.get("fill_opacity")
        sop = d.get("stroke_opacity")
        fop = 1.0 if fop is None else float(fop)
        sop = 1.0 if sop is None else float(sop)
        if fill is None and stroke is None:
            continue
        if (fill is None or fop <= 0.01) and (stroke is None or sop <= 0.01):
            continue
        raw_items = d.get("items") or []
        if not raw_items:
            continue
        r = d.get("rect")
        rect = rect_norm(tuple(r) if not hasattr(r, "x0") else (r.x0, r.y0, r.x1, r.y1))
        if mat is not None:
            a, b, c, dd, e, f = mat
            xs = [rect[0] * a + y * c + e for y in (rect[1], rect[3])] + [rect[2] * a + y * c + e for y in (rect[1], rect[3])]
            ys = [x * b + rect[1] * dd + f for x in (rect[0], rect[2])] + [x * b + rect[3] * dd + f for x in (rect[0], rect[2])]
            rect = (min(xs), min(ys), max(xs), max(ys))
        items.append(Item(
            idx=len(items), seq=int(d.get("seqno", i)), kind=typ, fill=fill, stroke=stroke,
            width=float(d.get("width") or 0.0), dashes=parse_dashes(d.get("dashes")),
            fill_op=fop, stroke_op=sop, even_odd=bool(d.get("even_odd")), layer=d.get("layer") or "",
            rect=rect, raw=raw_items, close_path=bool(d.get("closePath")), mat=mat))
    log(f"  {len(items):,} vector objects loaded in {time.time() - t0:.1f} s")
    return items


def page_images(page) -> List[Rect]:
    out = []
    try:
        for inf in page.get_image_info():
            r = fitz.Rect(inf["bbox"]) & page.rect
            if not r.is_empty:
                out.append((r.x0, r.y0, r.x1, r.y1))
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------------------------
# Vector-outlined text (glyphs drawn as filled paths) detection
# ---------------------------------------------------------------------------------------------
def detect_glyph_items(items: List[Item], log: LogFn = noop_log) -> Tuple[set, List[Rect]]:
    """Find filled paths that are letters drawn as outlines (no text layer).

    Text outlines are many tiny fills of one dark colour that join into character-sized
    components arranged in horizontal runs.  Returns (item indices, word boxes).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from shapely import STRtree, box as sbox

    cand = [it for it in items if it.has_fill and not it.has_stroke and it.size <= 8.0 and it.fill
            and max(_lum(it.fill)) <= 0.35]           # dark fills (text is printed dark)
    if len(cand) < 200:
        return set(), []
    boxes = [sbox(*it.rect).buffer(0.08, join_style=2) for it in cand]
    tree = STRtree(boxes)
    a, b = tree.query(boxes, predicate="intersects")
    n = len(cand)
    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    comp_rect: Dict[int, List[float]] = {}
    comp_cnt = Counter(lab.tolist())
    for it, l in zip(cand, lab):
        r = comp_rect.get(l)
        if r is None:
            comp_rect[l] = list(it.rect)
        else:
            r[0] = min(r[0], it.rect[0]); r[1] = min(r[1], it.rect[1])
            r[2] = max(r[2], it.rect[2]); r[3] = max(r[3], it.rect[3])
    comps = [(l, tuple(r)) for l, r in comp_rect.items()]
    hs = np.array([r[3] - r[1] for _, r in comps])
    if not len(hs):
        return set(), []
    # characters: components between 1.2 and 40 pt high, not too wide
    chars = [(l, r) for l, r in comps if 1.2 <= r[3] - r[1] <= 90 and (r[2] - r[0]) <= 1.6 * (r[3] - r[1]) + 1]
    if len(chars) < 50:
        return set(), []
    # link characters into words: similar height, same baseline, small horizontal gap
    cb = [sbox(r[0] - 0.7 * (r[3] - r[1]), r[1] + 0.25 * (r[3] - r[1]), r[2] + 0.7 * (r[3] - r[1]),
               r[3] - 0.25 * (r[3] - r[1])) for _, r in chars]
    t2 = STRtree(cb)
    a2, b2 = t2.query(cb, predicate="intersects")
    keep = []
    for i, j in zip(a2, b2):
        if i == j:
            continue
        hi, hj = chars[i][1][3] - chars[i][1][1], chars[j][1][3] - chars[j][1][1]
        if 0.45 <= hi / max(hj, 1e-6) <= 2.2:
            keep.append((i, j))
    m = len(chars)
    if keep:
        ka, kb = zip(*keep)
        g2 = coo_matrix((np.ones(len(ka), dtype=np.int8), (ka, kb)), shape=(m, m))
        nw, wl = connected_components(g2, directed=False)
    else:
        wl = np.arange(m)
    words: Dict[int, List[int]] = {}
    for i, w in enumerate(wl):
        words.setdefault(int(w), []).append(i)
    glyph_labels = set()
    word_boxes: List[Rect] = []
    for w, members in words.items():
        if len(members) < 2:
            # lone component: text only if it is made of many tiny pieces (letters are complex)
            l, r = chars[members[0]]
            if comp_cnt[l] < 12:
                continue
        x0 = min(chars[i][1][0] for i in members); y0 = min(chars[i][1][1] for i in members)
        x1 = max(chars[i][1][2] for i in members); y1 = max(chars[i][1][3] for i in members)
        word_boxes.append((x0, y0, x1, y1))
        for i in members:
            glyph_labels.add(chars[i][0])
    idx = {it.idx for it, l in zip(cand, lab) if l in glyph_labels}
    # punctuation (hyphens, dots, quote marks) inside / between the letters of a word
    if word_boxes:
        wtree = STRtree([sbox(*b).buffer(0.15 * (b[3] - b[1])) for b in word_boxes])
        for it, l in zip(cand, lab):
            if l in glyph_labels:
                continue
            r = comp_rect[l]
            hit = wtree.query(sbox(*r), predicate="within")
            if len(hit) and max(r[2] - r[0], r[3] - r[1]) <= 0.7 * min(word_boxes[int(h)][3] - word_boxes[int(h)][1]
                                                                    for h in hit):
                idx.add(it.idx)
    log(f"  vector-outlined text: {len(idx):,} glyph objects in {len(word_boxes):,} words")
    return idx, word_boxes


def _lum(h: str):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (r, g, b)


# ---------------------------------------------------------------------------------------------
# Text recovery
# ---------------------------------------------------------------------------------------------
def recover_text(page, items: List[Item], ocr_mode: str, render: PageRenderer, log: LogFn = noop_log,
                 cancel=None) -> Tuple[List[TextLine], str, str, set]:
    """Returns (text lines, text quality, OCR description, glyph item indices)."""
    lines = pdf_text_lines(page)
    good = [t for t in lines if t.source == "pdf" and not text_is_garbled(t.text)]
    bad = [t for t in lines if t.source == "garbled" or text_is_garbled(t.text)]
    pr = page.rect
    glyph_idx: set = set()
    note = ""
    if lines and not bad:
        quality = "good"
    elif lines and len(bad) < len(lines):
        quality = "partial"
    elif lines:
        quality = "garbled"
    else:
        quality = "none"

    want_ocr = ocr_mode != "off"
    if quality in ("garbled", "partial") and bad:
        log(f"  ! {len(bad)} of {len(lines)} text lines use fonts without a Unicode map (unreadable text)")
        if want_ocr and ocrmod.available():
            area = pr.width * pr.height
            zoom = 4.0 if area < 1.5e6 else (3.0 if area < 4e6 else 2.5)
            t0 = time.time()
            o = ocrmod.ocr_region(render, (pr.x0, pr.y0, pr.x1, pr.y1), zoom=zoom, cancel=cancel)
            # keep good PDF lines, replace garbled ones by OCR lines
            o = [t for t in o if not any(_overlap(t.rect, g.rect) > 0.5 for g in good)]
            lines = good + o
            note = f"OCR replaced unreadable text: {len(o)} lines read ({time.time() - t0:.1f} s)"
            log("  " + note)
        else:
            lines = good
            note = ("text unreadable and OCR " + ("disabled" if not want_ocr else
                    "engine not installed (pip install rapidocr-onnxruntime)"))
            log("  ! " + note)
    elif quality == "none" and len(items) < 50:
        # scanned / image-only page: OCR the whole page
        if want_ocr and ocrmod.available():
            t0 = time.time()
            area = pr.width * pr.height
            zoom = 3.0 if area < 1.5e6 else (2.2 if area < 4e6 else 1.6)
            lines = ocrmod.ocr_region(render, (pr.x0, pr.y0, pr.x1, pr.y1), zoom=zoom, cancel=cancel)
            note = f"image-only page: full-page OCR read {len(lines)} lines ({time.time() - t0:.1f} s)"
            log("  " + note)
        else:
            note = "image-only page without text layer - OCR " + ("disabled" if not want_ocr else "not installed")
            log("  ! " + note)
    elif quality == "none" and items:
        glyph_idx, word_boxes = detect_glyph_items(items, log)
        if word_boxes and want_ocr and ocrmod.available():
            t0 = time.time()
            lines = _ocr_word_boxes(render, word_boxes, cancel)
            note = (f"text drawn as vector outlines: {len(word_boxes)} words found, "
                    f"{len(lines)} read by OCR ({time.time() - t0:.1f} s)")
            log("  " + note)
        elif word_boxes:
            lines = [TextLine(b, "", "glyph", 0.0, b[3] - b[1]) for b in word_boxes]
            note = (f"text drawn as vector outlines ({len(word_boxes)} words) - content not read "
                    f"({'OCR disabled' if not want_ocr else 'OCR engine not installed'})")
            log("  ! " + note)
        elif want_ocr and ocrmod.available() and ocr_mode == "force":
            lines = ocrmod.ocr_region(render, (pr.x0, pr.y0, pr.x1, pr.y1), zoom=2.5, cancel=cancel)
            note = f"full-page OCR: {len(lines)} lines"
    if ocr_mode == "force" and quality == "good" and ocrmod.available():
        o = ocrmod.ocr_region(render, (pr.x0, pr.y0, pr.x1, pr.y1), zoom=2.5, cancel=cancel)
        o = [t for t in o if not any(_overlap(t.rect, g.rect) > 0.3 for g in lines)]
        lines = lines + o
        note = f"forced OCR added {len(o)} lines"
    return lines, quality, note, glyph_idx


def _overlap(a: Rect, b: Rect) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, rect_area(a))


def _ocr_word_boxes(render: PageRenderer, boxes: List[Rect], cancel=None) -> List[TextLine]:
    """OCR of text found by glyph detection: small labels -> recognition only (fast);
    large text (titles, scale, notes) -> detection + recognition on merged text blocks."""
    out: List[TextLine] = []
    if not boxes:
        return out
    hmed = float(np.median([b[3] - b[1] for b in boxes]))
    large = [b for b in boxes if b[3] - b[1] > 1.6 * hmed]
    boxes = [b for b in boxes if b[3] - b[1] <= 1.6 * hmed]
    blocks: List[List[float]] = []
    for b in sorted(large, key=lambda b: (b[1], b[0])):
        h = b[3] - b[1]
        g = [b[0] - 1.5 * h, b[1] - 0.6 * h, b[2] + 1.5 * h, b[3] + 0.6 * h]
        for bl in blocks:
            if not (g[0] > bl[2] or g[2] < bl[0] or g[1] > bl[3] or g[3] < bl[1]):
                bl[0] = min(bl[0], g[0]); bl[1] = min(bl[1], g[1]); bl[2] = max(bl[2], g[2]); bl[3] = max(bl[3], g[3])
                break
        else:
            blocks.append(g)
    for bl in blocks:
        hh = max(min(bl[3] - bl[1], 60.0), 4.0)
        zoom = max(1.0, min(6.0, 60.0 / hh))
        out += [t for t in ocrmod.ocr_region(render, tuple(bl), zoom=zoom, min_conf=0.3)]
    boxes = sorted(boxes, key=lambda b: (round((b[1] + b[3]) / 2 / 3), b[0]))
    phrases: List[List[float]] = []
    for b in boxes:
        h = b[3] - b[1]
        if phrases:
            p = phrases[-1]
            ph = p[3] - p[1]
            if abs((p[1] + p[3]) / 2 - (b[1] + b[3]) / 2) < 0.35 * max(h, ph) and 0 <= b[0] - p[2] < 1.2 * max(h, ph) \
                    and 0.6 < h / max(ph, 1e-6) < 1.6:
                p[0] = min(p[0], b[0]); p[1] = min(p[1], b[1]); p[2] = max(p[2], b[2]); p[3] = max(p[3], b[3])
                continue
        phrases.append(list(b))
    batch_imgs, batch_p = [], []

    def flush():
        for (txt, conf), pp in zip(ocrmod.recognize_batch(batch_imgs), batch_p):
            out.append(TextLine(tuple(pp), txt, "ocr", conf, pp[3] - pp[1]))
        batch_imgs.clear()
        batch_p.clear()

    for k, p in enumerate(phrases):
        if cancel is not None and k % 50 == 0 and cancel():
            break
        h = p[3] - p[1]
        zoom = max(2.0, min(10.0, 40.0 / max(h, 0.5)))
        pad = 0.2 * h
        img = render((p[0] - pad, p[1] - pad, p[2] + pad, p[3] + pad), zoom)
        if img.size == 0:
            continue
        batch_imgs.append(img)
        batch_p.append(p)
        if len(batch_imgs) >= 32:
            flush()
    flush()
    return out


def _upright(page, log: LogFn) -> None:
    """Choose the display rotation (in memory only) in which the PDF text runs left-to-right.

    PyMuPDF returns text and drawings in UNROTATED page space while renders follow /Rotate, so the
    whole analysis is done in one display space and converted back with page_matrix() later.
    Output coordinates are therefore identical whatever rotation is used."""
    try:
        d = page.get_text("dict")
    except Exception:
        return
    dx = dy = 0.0
    n = 0
    for b in d.get("blocks", []):
        for ln in b.get("lines", []):
            t = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            if len(t) < 2:
                continue
            ux, uy = ln.get("dir", (1, 0))
            dx += ux * len(t)
            dy += uy * len(t)
            n += len(t)
    if n < 20:
        return                                   # no text layer: keep the PDF's own display rotation
    orig = page.rotation
    best, best_s = orig, -9.0
    for r in (orig, 0, 90, 180, 270):
        page.set_rotation(r)
        m = page.rotation_matrix
        s = (dx * m.a + dy * m.c) / n            # x-component of the text direction after rotation
        if s > best_s + 1e-6:
            best, best_s = r, s
    page.set_rotation(best)
    if best != orig:
        log(f"  text runs sideways with /Rotate {orig} - page analysed with rotation {best} "
            f"(output coordinates are not affected)")


def load_page(doc, path: str, pno: int, ocr_mode: str = "auto", log: LogFn = noop_log,
              cancel=None) -> PageData:
    page = doc[pno]
    _upright(page, log)
    pr = page.rect
    s = summarize_page(doc, pno)
    log(f"Page {pno + 1}: loading vector objects ...")
    items = load_items(page, log) if s.n_drawings else []
    images = page_images(page)
    render = PageRenderer(page)
    text, quality, note, glyph_idx = recover_text(page, items, ocr_mode, render, log, cancel)
    for it in items:
        if it.idx in glyph_idx:
            it.role = "text"
    try:
        ocgs = sorted({v["name"] for v in (doc.get_ocgs() or {}).values()})
    except Exception:
        ocgs = []
    md = doc.metadata or {}
    pd = PageData(path, doc, page, pno + 1, (pr.x0, pr.y0, pr.x1, pr.y1), items, images, text, quality,
                  ocgs, md.get("producer", "") or "", md.get("creator", "") or "", s.kind, note,
                  len(glyph_idx), render=render)
    log(f"  text: {len(text)} lines ({quality}{', ' + note if note else ''}); "
        f"{len(ocgs)} CAD layers (OCG); {len(images)} raster image(s)")
    return pd
