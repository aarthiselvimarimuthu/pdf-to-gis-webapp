"""Optional OCR (RapidOCR / ONNX runtime - pip installable, no admin rights, works offline).

Used only when the PDF text layer is missing (text drawn as vector outlines) or unreadable
(fonts without a Unicode map), and for raster maps.  If the engine is not installed the
pipeline keeps working and reports the limitation.
"""
from __future__ import annotations

import threading
from typing import List, Optional

import numpy as np

from .common import LogFn, Rect, TextLine, noop_log

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

_ENGINE = None
_ENGINE_ERR: Optional[str] = None
_LOCK = threading.Lock()


def get_engine():
    """Lazy-load RapidOCR once per process."""
    global _ENGINE, _ENGINE_ERR
    with _LOCK:
        if _ENGINE is not None or _ENGINE_ERR is not None:
            return _ENGINE
        try:
            import logging
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            _ENGINE = RapidOCR()
            for name in ("RapidOCR", "rapidocr_onnxruntime", "OrtInferSession"):
                logging.getLogger(name).setLevel(logging.ERROR)
        except Exception as exc:  # not installed / model problem
            _ENGINE_ERR = f"{type(exc).__name__}: {exc}"
            _ENGINE = None
        return _ENGINE


def available() -> bool:
    return get_engine() is not None


def unavailable_reason() -> str:
    get_engine()
    return _ENGINE_ERR or ""


def _img(pix) -> np.ndarray:
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    return np.ascontiguousarray(a[:, :, :3])


def _entries(res):
    """Normalise RapidOCR results to (box|None, text, conf) across library versions."""
    out = []
    for r in res or []:
        try:
            if len(r) == 3:
                out.append((r[0], str(r[1]), float(r[2])))
            elif len(r) == 2:
                out.append((None, str(r[0]), float(r[1])))
        except (TypeError, ValueError):
            continue
    return out


def recognize_batch(imgs: List[np.ndarray]) -> List[tuple]:
    """Read a list of single-line text crops -> [(text, confidence)], recognition model only."""
    eng = get_engine()
    if eng is None or not imgs:
        return [("", 0.0)] * len(imgs)
    rec = getattr(eng, "text_recognizer", None) or getattr(eng, "text_rec", None)   # RapidOCR 1.2 / 1.3+
    if rec is not None:
        try:
            res = rec(list(imgs))
            res = res[0] if isinstance(res, tuple) else res
            out = []
            for r in res:
                txt = str(r[0]).strip().strip("[]|{}").strip()
                out.append((txt, float(r[1])))
            if len(out) == len(imgs):
                return out
        except Exception:
            pass
    out = []
    for im in imgs:          # fallback: full pipeline per crop
        try:
            res, _ = eng(im)
        except Exception:
            res = None
        ents = _entries(res)
        if ents and ents[0][0] is not None:
            ents.sort(key=lambda e: min(p[0] for p in e[0]))
        out.append((" ".join(e[1] for e in ents).strip(), float(np.mean([e[2] for e in ents])) if ents else 0.0))
    return out


def recognize(img: np.ndarray) -> tuple:
    return recognize_batch([img])[0]


def ocr_image(img: np.ndarray, x0: float, y0: float, zoom: float, min_conf: float = 0.45) -> List[TextLine]:
    """OCR an RGB array whose pixel (0,0) is page point (x0, y0) at `zoom` px/pt."""
    eng = get_engine()
    if eng is None:
        return []
    try:
        res, _ = eng(img)
    except Exception:
        return []
    out: List[TextLine] = []
    for box, txt, conf in _entries(res):
        if box is None:
            continue
        txt = (txt or "").strip().strip("[]|{}").strip()
        txt = txt.rstrip(",;!|[]").strip()
        if not txt or conf < min_conf:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        r = (x0 + min(xs) / zoom, y0 + min(ys) / zoom, x0 + max(xs) / zoom, y0 + max(ys) / zoom)
        out.append(TextLine(r, txt, "ocr", conf, (r[3] - r[1])))
    return out


def ocr_region(render, clip: Rect, zoom: float = 4.0, tile_px: int = 1100, overlap_px: int = 140,
               min_conf: float = 0.45, log: LogFn = noop_log, cancel=None) -> List[TextLine]:
    """OCR a page region, tiling large renders. `render(rect, zoom)` returns an RGB array.
    Returns lines in page coordinates."""
    if get_engine() is None:
        return []
    x0, y0, x1, y1 = clip
    W, H = (x1 - x0) * zoom, (y1 - y0) * zoom
    step = tile_px - overlap_px
    nx = max(1, int(np.ceil((W - overlap_px) / step)))
    ny = max(1, int(np.ceil((H - overlap_px) / step)))
    lines: List[TextLine] = []
    for j in range(ny):
        for i in range(nx):
            if cancel is not None and cancel():
                return lines
            tx0 = x0 + i * step / zoom
            ty0 = y0 + j * step / zoom
            tr = (tx0, ty0, min(x1, tx0 + tile_px / zoom), min(y1, ty0 + tile_px / zoom))
            if tr[2] - tr[0] < 2 or tr[3] - tr[1] < 2:
                continue
            img = render(tr, zoom)
            if img.size == 0 or float(img.min()) > 245:   # blank tile
                continue
            lines.extend(ocr_image(img, tr[0], tr[1], zoom, min_conf))
    return dedupe(lines)


def dedupe(lines: List[TextLine]) -> List[TextLine]:
    """Remove duplicates produced by overlapping tiles (keep the larger / more confident box)."""
    lines = sorted(lines, key=lambda t: (-(t.rect[2] - t.rect[0]) * (t.rect[3] - t.rect[1]), -t.conf))
    kept: List[TextLine] = []
    for t in lines:
        dup = False
        for k in kept:
            ix = max(0.0, min(t.rect[2], k.rect[2]) - max(t.rect[0], k.rect[0]))
            iy = max(0.0, min(t.rect[3], k.rect[3]) - max(t.rect[1], k.rect[1]))
            a = max(1e-9, (t.rect[2] - t.rect[0]) * (t.rect[3] - t.rect[1]))
            if ix * iy / a > 0.6:
                dup = True
                break
        if not dup:
            kept.append(t)
    return kept
