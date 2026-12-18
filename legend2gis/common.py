"""Shared constants, data classes and small helpers (colour maths, path flattening, names)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

LogFn = Callable[[str], None]
ProgressFn = Callable[[str, float], None]   # (stage name, 0..1)

BEZIER_STEPS = 8

# ---------------------------------------------------------------------------------------------
# Status vocabulary used in attribute tables and the report
# ---------------------------------------------------------------------------------------------
KNOWN = "KNOWN"                                  # legend name + geometry confident
KNOWN_UNCERTAIN_GEOM = "KNOWN_NAME_UNCERTAIN_GEOM"
UNKNOWN_NAME = "UNKNOWN_NAME_KNOWN_GEOM"
UNKNOWN = "UNKNOWN"                              # neither name nor geometry confident
AMBIGUOUS = "KNOWN_AMBIGUOUS"                    # several legend entries share one symbol

POINT, LINE, POLYGON = "Point", "Line", "Polygon"
GEOMS = (POINT, LINE, POLYGON)


def noop_log(_msg: str) -> None:
    pass


def noop_progress(_stage: str, _frac: float) -> None:
    pass


# ---------------------------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------------------------
def to_hex(c) -> Optional[str]:
    """PyMuPDF colour tuple (0..1, gray/rgb/cmyk) -> '#rrggbb'."""
    if c is None:
        return None
    c = tuple(c)
    if len(c) == 1:
        c = (c[0], c[0], c[0])
    elif len(c) == 4:  # CMYK -> RGB (naive)
        cc, m, y, k = c
        c = ((1 - cc) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in c[:3])


def hex_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_hex(r, g, b) -> str:
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


_LAB_CACHE: Dict[str, Tuple[float, float, float]] = {}


def hex_lab(h: str) -> Tuple[float, float, float]:
    """sRGB hex -> CIE L*a*b* (D65)."""
    if h in _LAB_CACHE:
        return _LAB_CACHE[h]
    rgb = np.array(hex_rgb(h), dtype=float) / 255.0
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = m @ rgb / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab = (116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2]))
    _LAB_CACHE[h] = lab
    return lab


def delta_e(a: Optional[str], b: Optional[str]) -> float:
    """CIE94-like perceptual colour distance (graphic arts weights). 0 = identical."""
    if not a or not b:
        return 100.0
    if a == b:
        return 0.0
    L1, a1, b1 = hex_lab(a)
    L2, a2, b2 = hex_lab(b)
    dL = L1 - L2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    dC = C1 - C2
    da, db = a1 - a2, b1 - b2
    dH2 = max(0.0, da * da + db * db - dC * dC)
    sC, sH = 1 + 0.045 * C1, 1 + 0.015 * C1
    return math.sqrt(dL * dL + (dC / sC) ** 2 + dH2 / (sH * sH))


def color_sim(a: Optional[str], b: Optional[str], tight: float = 2.5, loose: float = 22.0) -> float:
    """1.0 for (almost) identical colours, falling linearly to 0 at `loose` delta-E."""
    if not a or not b:
        return 0.0
    d = delta_e(a, b)
    if d <= tight:
        return 1.0
    return max(0.0, 1.0 - (d - tight) / (loose - tight))


def is_near_white(h: Optional[str], tol: int = 14) -> bool:
    if not h:
        return False
    return all(v >= 255 - tol for v in hex_rgb(h))


def is_gray(h: Optional[str], tol: int = 10) -> bool:
    if not h:
        return False
    r, g, b = hex_rgb(h)
    return max(r, g, b) - min(r, g, b) <= tol


COLOR_NAMES = {
    "#000000": "black", "#ffffff": "white", "#ff0000": "red", "#00ff00": "green", "#0000ff": "blue",
    "#ffff00": "yellow", "#ff00ff": "magenta", "#00ffff": "cyan", "#ff7f00": "orange", "#7f7f7f": "grey",
    "#954a00": "brown", "#7f00ff": "purple", "#ffc0cb": "pink", "#008000": "dark green", "#000080": "navy",
}


def color_name(h: Optional[str]) -> str:
    if not h:
        return ""
    best, bd = h, 1e9
    for k, v in COLOR_NAMES.items():
        d = delta_e(h, k)
        if d < bd:
            best, bd = v, d
    return best if bd < 18 else h


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------
def clean_layer_name(label: str, maxlen: int = 50) -> str:
    """Legend text -> GIS-safe layer name (letters, digits, underscore; starts with a letter)."""
    s = label.strip().replace('"', "in").replace("''", "in").replace("'", "ft").replace("&", "and")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    if not s:
        s = "Layer"
    if not s[0].isalpha():
        s = "L_" + s
    s = "_".join(w.capitalize() if w.isupper() or w.islower() else w for w in s.split("_"))
    return s[:maxlen].rstrip("_")


def norm_text(s: str) -> str:
    s = s.replace("”", '"').replace("“", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r"([a-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([a-z])", r"\1 \2", s)
    return [t for t in re.split(r"[^a-z0-9.]+", s) if t]


# ---------------------------------------------------------------------------------------------
# Rect helpers  (x0, y0, x1, y1) tuples in PyMuPDF page space (y down)
# ---------------------------------------------------------------------------------------------
Rect = Tuple[float, float, float, float]


def rect_norm(r) -> Rect:
    x0, y0, x1, y1 = r
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def rect_union(a: Optional[Rect], b: Rect) -> Rect:
    if a is None:
        return b
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def rect_w(r: Rect) -> float:
    return r[2] - r[0]


def rect_h(r: Rect) -> float:
    return r[3] - r[1]


def rect_size(r: Rect) -> float:
    return max(r[2] - r[0], r[3] - r[1])


def rect_center(r: Rect) -> Tuple[float, float]:
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def rect_contains_pt(r: Rect, p, tol: float = 0.0) -> bool:
    return r[0] - tol <= p[0] <= r[2] + tol and r[1] - tol <= p[1] <= r[3] + tol


def rect_hit(a: Rect, b: Rect, tol: float = 0.0) -> bool:
    return not (b[0] > a[2] + tol or b[2] < a[0] - tol or b[1] > a[3] + tol or b[3] < a[1] - tol)


def rect_inflate(r: Rect, d: float) -> Rect:
    return (r[0] - d, r[1] - d, r[2] + d, r[3] + d)


def rect_area(r: Rect) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def rect_overlap_frac(inner: Rect, outer: Rect) -> float:
    """Fraction of `inner` area lying inside `outer`."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    a = rect_area(inner)
    if a <= 0:
        return 1.0 if rect_contains_pt(outer, rect_center(inner)) else 0.0
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) / a


# ---------------------------------------------------------------------------------------------
# Drawing items
# ---------------------------------------------------------------------------------------------
@dataclass
class Item:
    """One PDF path object (normalised from PyMuPDF get_cdrawings)."""
    idx: int                      # index in page order
    seq: int                      # PDF painting order
    kind: str                     # 'f' fill, 's' stroke, 'fs' fill+stroke
    fill: Optional[str]
    stroke: Optional[str]
    width: float                  # stroke width (pt); 0 = hairline
    dashes: Optional[Tuple[float, ...]]
    fill_op: float
    stroke_op: float
    even_odd: bool
    layer: str                    # PDF optional content group (CAD layer) name
    rect: Rect
    raw: object = None            # PyMuPDF path segments (flattened lazily)
    close_path: bool = False
    role: str = ""                # filled in by the pipeline: legend/annotation/text/layout/map
    tag: object = None
    _paths: Optional[List[np.ndarray]] = None
    _closed: Optional[List[bool]] = None
    _is_rect: bool = False
    mat: Optional[tuple] = None   # (a, b, c, d, e, f) applied to coordinates (rotated pages)

    def _flatten(self):
        paths, closed, is_rect = flatten_items(self.raw or [])
        if self.mat is not None:
            a, b, c, d, e, f = self.mat
            M = np.array([[a, b], [c, d]])
            paths = [p @ M + np.array([e, f]) for p in paths]
            is_rect = is_rect and abs(b) < 1e-9 and abs(c) < 1e-9 or (is_rect and abs(a) < 1e-9 and abs(d) < 1e-9)
        if self.close_path and paths and not closed[-1] and len(paths[-1]) >= 3:
            paths[-1] = np.vstack([paths[-1], paths[-1][:1]])
            closed[-1] = True
        self._paths, self._closed, self._is_rect = paths, closed, is_rect
        self.raw = None

    @property
    def paths(self) -> List[np.ndarray]:
        """Flattened sub-paths (N x 2 vertex arrays, curves approximated)."""
        if self._paths is None:
            self._flatten()
        return self._paths

    @property
    def closed(self) -> List[bool]:
        if self._paths is None:
            self._flatten()
        return self._closed

    @property
    def is_rect(self) -> bool:
        if self._paths is None:
            self._flatten()
        return self._is_rect

    @property
    def size(self) -> float:
        return rect_size(self.rect)

    @property
    def has_fill(self) -> bool:
        return self.kind in ("f", "fs") and self.fill is not None

    @property
    def has_stroke(self) -> bool:
        return self.kind in ("s", "fs") and self.stroke is not None

    @property
    def visible_color(self) -> Optional[str]:
        return self.fill if self.has_fill else self.stroke

    def style_key(self, with_layer: bool = True) -> tuple:
        w = round(self.width, 2) if self.has_stroke else 0.0
        return (self.kind, self.fill if self.has_fill else None, self.stroke if self.has_stroke else None,
                w, self.dashes if self.has_stroke else None,
                round(self.fill_op, 2), round(self.stroke_op, 2), self.layer if with_layer else "")

    def n_vertices(self) -> int:
        return sum(len(p) for p in self.paths)


@dataclass
class TextLine:
    """One line of text with its box in PyMuPDF page space."""
    rect: Rect
    text: str
    source: str = "pdf"          # 'pdf' text layer | 'ocr'
    conf: float = 1.0
    size: float = 0.0            # font size / box height (pt)
    bold: bool = False

    @property
    def h(self) -> float:
        return self.rect[3] - self.rect[1]

    @property
    def cy(self) -> float:
        return (self.rect[1] + self.rect[3]) / 2


def _bezier(p0, p1, p2, p3, n=BEZIER_STEPS):
    t = np.linspace(0, 1, n + 1)[1:, None]
    p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
    return ((1 - t) ** 3) * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t * t * (1 - t) * p2 + (t ** 3) * p3


def parse_dashes(d) -> Optional[Tuple[float, ...]]:
    if not d:
        return None
    if isinstance(d, str):
        m = re.match(r"\s*\[([^\]]*)\]", d)
        if not m:
            return None
        vals = [float(v) for v in m.group(1).split() if v]
    else:
        vals = list(d)
    vals = tuple(round(v, 2) for v in vals if v > 0)
    return vals or None


def flatten_items(items_raw) -> Tuple[List[np.ndarray], List[bool], bool]:
    """PyMuPDF path items -> list of vertex arrays (one per sub-path), closed flags, is_rect."""
    paths: List[np.ndarray] = []
    closed: List[bool] = []
    cur: List = []
    last = None
    only_rect = True

    def flush():
        nonlocal cur
        if len(cur) >= 2:
            arr = np.asarray(cur, float)
            paths.append(arr)
            closed.append(bool(np.hypot(*(arr[0] - arr[-1])) < 1e-3))
        cur = []

    for seg in items_raw:
        op = seg[0]
        if op == "re":
            flush()
            r = seg[1]
            x0, y0, x1, y1 = (r[0], r[1], r[2], r[3]) if len(r) == 4 else (r.x0, r.y0, r.x1, r.y1)
            paths.append(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], float))
            closed.append(True)
            last = None
            continue
        only_rect = False
        if op == "qu":
            flush()
            q = seg[1]
            if hasattr(q, "ul"):
                pts = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]
            else:  # (ul, ur, ll, lr)
                pts = [tuple(q[0]), tuple(q[1]), tuple(q[3]), tuple(q[2])]
            paths.append(np.array(pts + [pts[0]], float))
            closed.append(True)
            last = None
            continue
        p0 = tuple(seg[1]) if not hasattr(seg[1], "x") else (seg[1].x, seg[1].y)
        if last is None or abs(p0[0] - last[0]) > 1e-3 or abs(p0[1] - last[1]) > 1e-3:
            flush()
            cur = [p0]
        if op == "l":
            p1 = seg[2]
            cur.append(tuple(p1) if not hasattr(p1, "x") else (p1.x, p1.y))
        elif op == "c":
            pts = [tuple(s) if not hasattr(s, "x") else (s.x, s.y) for s in seg[1:5]]
            cur.extend(map(tuple, _bezier(*pts)))
        last = cur[-1]
    flush()
    return paths, closed, only_rect and bool(paths)


def ring_area(p: np.ndarray) -> float:
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]) + x[-1] * y[0] - x[0] * y[-1]))


def path_length(p: np.ndarray) -> float:
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T)))


def pct(values: Sequence[float], q: float, default: float = 0.0) -> float:
    return float(np.percentile(values, q)) if len(values) else default
