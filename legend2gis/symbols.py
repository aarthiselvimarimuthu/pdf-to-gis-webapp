"""Symbol rendering + shape/colour descriptors used to compare map symbols with legend samples.

Each symbol (a set of vector items) is rasterised into a small normalised image: centred on its
bounding-box centre, scaled so that its circumscribed circle fills the frame (rotation safe).
Comparison = blurred-mask Dice similarity (max over rotations) + dominant-colour similarity.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import Item, Rect, color_sim, delta_e, hex_rgb, is_near_white, rect_center, ring_area

N = 32                    # template resolution
ANGLES = list(range(0, 360, 15))


@dataclass
class SymbolDesc:
    rgb: np.ndarray                     # N x N x 3 uint8 rendering
    mask: np.ndarray                    # N x N float (blurred ink)
    colors: List[Tuple[str, float]]     # dominant ink colours (hex, weight)
    size: float                         # max bbox dimension (pt)
    w: float
    h: float
    ink: float                          # fraction of frame covered by ink
    shape: str = ""                     # circle / square / triangle / diamond / cross / line / other
    circularity: float = 0.0
    n_vertices: int = 0
    radial: Optional[np.ndarray] = None  # ink distribution over 6 radius rings (sums to 1)
    coverage: float = 0.0               # fraction of 16 angular sectors that hold ink
    sym180: float = 0.0                 # point symmetry (full circle 1.0, half circle low)


def _scale_frame(rect: Rect, pad: float = 1.08):
    cx, cy = rect_center(rect)
    r = 0.5 * math.hypot(rect[2] - rect[0], rect[3] - rect[1]) * pad
    r = max(r, 1e-3)
    k = (N / 2) / r
    return cx, cy, k


def render(items: Sequence[Item], rect: Optional[Rect] = None, size: int = N) -> np.ndarray:
    """Rasterise items (painter's order) into a size x size RGB image on white."""
    if rect is None:
        x0 = min(i.rect[0] for i in items); y0 = min(i.rect[1] for i in items)
        x1 = max(i.rect[2] for i in items); y1 = max(i.rect[3] for i in items)
        rect = (x0, y0, x1, y1)
    cx, cy, k = _scale_frame(rect)
    k *= size / N
    ss = 3                                   # supersampling
    S = size * ss
    img = Image.new("RGB", (S, S), "white")
    dr = ImageDraw.Draw(img)

    def tr(p):
        return [((x - cx) * k * ss + S / 2, (y - cy) * k * ss + S / 2) for x, y in p]

    for it in sorted(items, key=lambda i: i.seq):
        if it.has_fill and it.fill_op > 0.05:
            polys = [p for p, c in zip(it.paths, it.closed) if len(p) >= 3]
            if not polys:
                polys = [p for p in it.paths if len(p) >= 3]
            if polys:
                if len(polys) == 1 or (not it.even_odd and all(len(p) <= 5 for p in polys)):
                    col = _blend(it.fill, it.fill_op)     # single ring or triangle strip: plain paint
                    for p in polys:
                        dr.polygon(tr(p), fill=col)
                else:
                    m = _poly_mask(polys, it.even_odd, tr, S)
                    img.paste(Image.new("RGB", (S, S), _blend(it.fill, it.fill_op)), (0, 0), m)
                    dr = ImageDraw.Draw(img)
        if it.has_stroke and it.stroke_op > 0.05:
            # stroke width is not scaled with the symbol (legend samples are often drawn larger than
            # the map symbols) -> draw strokes as thin lines so shapes stay comparable
            w = max(1, int(round(min(max(it.width, 0.35) * k, 1.3) * ss)))
            col = _blend(it.stroke, it.stroke_op)
            for p in it.paths:
                if len(p) >= 2:
                    dr.line(tr(p), fill=col, width=w, joint="curve")
    return np.asarray(img.resize((size, size), Image.BILINEAR))


def _blend(h: str, op: float) -> Tuple[int, int, int]:
    r, g, b = hex_rgb(h)
    op = max(0.0, min(1.0, op))
    return (int(255 - (255 - r) * op), int(255 - (255 - g) * op), int(255 - (255 - b) * op))


def _poly_mask(polys, even_odd: bool, tr, S) -> Image.Image:
    areas = [ring_area(p) for p in polys]
    order = np.argsort(areas)[::-1]
    acc = np.zeros((S, S), bool)
    big_sign = None
    for j in order:
        p = polys[j]
        m = Image.new("1", (S, S), 0)
        ImageDraw.Draw(m).polygon(tr(p), fill=1)
        mm = np.asarray(m, bool)
        x, y = p[:, 0], p[:, 1]
        sign = np.sign(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if big_sign is None:
            big_sign = sign
        if even_odd:
            acc ^= mm
        elif sign != big_sign and mm.sum() and (acc & mm).sum() >= 0.9 * mm.sum():
            acc &= ~mm
        else:
            acc |= mm
    return Image.fromarray((acc * 255).astype(np.uint8), "L")


def circle_frame(items: Sequence[Item]) -> Optional[Tuple[float, float, float]]:
    """If the symbol outline is a circle or circular arc, return (cx, cy, R).

    Part-circle symbols (half / quarter heads) are then compared in the frame of their full circle,
    which makes 'full vs part' and 'ring vs disc' differences visible to the shape comparison."""
    pts = [p for it in items for p in it.paths if len(p)]
    if not pts:
        return None
    P = np.vstack(pts)
    if len(P) < 8:
        return None
    try:
        import shapely
        hg = shapely.convex_hull(shapely.multipoints(P))
        if hg.geom_type != "Polygon":
            return None
        hull = np.asarray(hg.exterior.coords)[:-1]
    except Exception:
        return None
    if len(hull) < 6:
        return None
    H = hull
    for _ in range(3):
        A = np.column_stack([H[:, 0], H[:, 1], np.ones(len(H))])
        b = (H ** 2).sum(axis=1)
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        cx, cy = sol[0] / 2, sol[1] / 2
        r2 = sol[2] + cx * cx + cy * cy
        if r2 <= 0:
            return None
        R = math.sqrt(r2)
        d = np.abs(np.hypot(H[:, 0] - cx, H[:, 1] - cy) - R)
        keep = d <= max(2.5 * np.median(d), 0.04 * R)
        if keep.all() or keep.sum() < 6:
            break
        H = H[keep]
    d = np.abs(np.hypot(hull[:, 0] - cx, hull[:, 1] - cy) - R)
    on = (d <= 0.08 * R).mean()
    x0 = min(i.rect[0] for i in items); y0 = min(i.rect[1] for i in items)
    x1 = max(i.rect[2] for i in items); y1 = max(i.rect[3] for i in items)
    size = max(x1 - x0, y1 - y0)
    if on >= 0.7 and 0.3 * size <= R <= 0.75 * size:
        return cx, cy, R
    return None


def describe(items: Sequence[Item], rect: Optional[Rect] = None) -> SymbolDesc:
    if rect is None:
        x0 = min(i.rect[0] for i in items); y0 = min(i.rect[1] for i in items)
        x1 = max(i.rect[2] for i in items); y1 = max(i.rect[3] for i in items)
        rect = (x0, y0, x1, y1)
    frame = rect
    circ = circle_frame(items)
    if circ is not None:
        cx, cy, R = circ
        frame = (cx - R, cy - R, cx + R, cy + R)
    rgb = render(items, frame)
    strength = ink_strength(rgb)
    ink = strength > 0.3
    blurred = np.asarray(Image.fromarray((strength * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.9)),
                         float) / 255.0
    cols = vector_colors(items) or dominant_colors(rgb, ink)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    d = SymbolDesc(rgb, blurred, cols, max(w, h), w, h, float(ink.mean()))
    d.shape, d.circularity, d.n_vertices = classify_shape(ink)
    d.radial, d.coverage = _polar_profile(strength)
    m = blurred
    d.sym180 = float(2 * (m * m[::-1, ::-1]).sum() / max((m ** 2).sum() * 2, 1e-6))
    return d


_YY, _XX = np.mgrid[0:N, 0:N]
_RR = np.hypot(_XX + 0.5 - N / 2, _YY + 0.5 - N / 2) / (N / 2)
_AA = (np.degrees(np.arctan2(_YY + 0.5 - N / 2, _XX + 0.5 - N / 2)) % 360) // 22.5
_RBIN = np.minimum((_RR * 6).astype(int), 5)


def _polar_profile(strength: np.ndarray):
    """Rotation-invariant descriptors: ink per radius ring + angular coverage."""
    s = strength if strength.shape == (N, N) else np.asarray(Image.fromarray((strength * 255).astype(np.uint8)).resize((N, N)), float) / 255
    tot = float(s.sum())
    if tot <= 0:
        return np.zeros(6), 0.0
    rad = np.bincount(_RBIN.ravel(), weights=s.ravel(), minlength=6)[:6]
    rad = rad / max(rad.sum(), 1e-9)
    ang = np.bincount(_AA.ravel().astype(int), weights=s.ravel(), minlength=16)[:16]
    cov = float((ang >= 0.25 * ang.max()).mean()) if ang.max() > 0 else 0.0
    return rad, cov


def profile_scores(cands: List["SymbolDesc"], tmpls: List["SymbolDesc"]) -> np.ndarray:
    """n x m similarity of radial profile and angular coverage (0..1)."""
    A = np.stack([c.radial if c.radial is not None else np.zeros(6) for c in cands])
    B = np.stack([t.radial if t.radial is not None else np.zeros(6) for t in tmpls])
    l1 = np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    rs = 1.0 - l1 / 2.0
    ca = np.array([c.coverage for c in cands])[:, None]
    cb = np.array([t.coverage for t in tmpls])[None, :]
    cs = 1.0 - np.abs(ca - cb)
    sa = np.array([c.sym180 for c in cands])[:, None]
    sb = np.array([t.sym180 for t in tmpls])[None, :]
    ss = 1.0 - np.minimum(1.0, 1.5 * np.abs(sa - sb))
    return (0.4 * rs + 0.2 * cs + 0.4 * ss).astype(np.float32)


def ink_strength(rgb: np.ndarray) -> np.ndarray:
    """0..1 'how much ink' per pixel: dark OR saturated (yellow counts, pale grey barely does)."""
    a = rgb.astype(np.float32) / 255.0
    lin = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    L = np.where(Y > 0.008856, 116 * np.cbrt(Y) - 16, 903.3 * Y)          # 0..100
    chroma = (a.max(axis=2) - a.min(axis=2))                                # 0..1
    dark = np.clip((100.0 - L) / 70.0, 0, 1)
    return np.clip(np.maximum(dark, chroma * 1.1), 0, 1)


def vector_colors(items: Sequence[Item], k: int = 4) -> List[Tuple[str, float]]:
    """Exact symbol colours from the vector paint operations (fill area / stroke length x width)."""
    from .common import path_length
    w: Dict[str, float] = {}
    for it in items:
        if it.has_fill and it.fill and not is_near_white(it.fill, 20):
            a = sum(ring_area(p) for p in it.paths if len(p) >= 3)
            w[it.fill] = w.get(it.fill, 0.0) + a * it.fill_op
        if it.has_stroke and it.stroke and not is_near_white(it.stroke, 20) and not (it.has_fill and it.fill == it.stroke):
            ln = sum(path_length(p) for p in it.paths)
            w[it.stroke] = w.get(it.stroke, 0.0) + ln * max(it.width, 0.3) * it.stroke_op
    if not w:
        return []
    out: List[Tuple[str, float]] = []
    for h, v in sorted(w.items(), key=lambda kv: -kv[1]):
        for j, (h2, v2) in enumerate(out):
            if delta_e(h, h2) < 6:
                out[j] = (h2, v2 + v)
                break
        else:
            out.append((h, v))
    tot = sum(v for _, v in out) or 1.0
    out = [(h, v / tot) for h, v in out if v / tot >= 0.04][:k]
    s = sum(v for _, v in out) or 1.0
    return [(h, v / s) for h, v in out]


def dominant_colors(rgb: np.ndarray, ink: np.ndarray, k: int = 4) -> List[Tuple[str, float]]:
    px = rgb[ink]
    if len(px) == 0:
        return []
    q = (px // 16) * 16 + 8
    cnt = Counter(map(tuple, q.tolist()))
    tot = sum(cnt.values())
    out: List[Tuple[str, float]] = []
    for c, n in cnt.most_common(12):
        hx = "#%02x%02x%02x" % c
        for j, (h2, w2) in enumerate(out):
            if delta_e(hx, h2) < 10:
                out[j] = (h2, w2 + n / tot)
                break
        else:
            out.append((hx, n / tot))
    out = [o for o in out if o[1] >= 0.04][:k]
    s = sum(w for _, w in out) or 1.0
    return [(h, w / s) for h, w in out]


def colors_similarity(a: List[Tuple[str, float]], b: List[Tuple[str, float]]) -> float:
    if not a or not b:
        return 0.0

    def one(x, y):
        return sum(w * max(color_sim(c, c2, 6, 30) for c2, _ in y) for c, w in x)
    return 0.5 * (one(a, b) + one(b, a))


def classify_shape(ink: np.ndarray) -> Tuple[str, float, int]:
    """Coarse marker shape name from the ink mask (for reporting / attributes)."""
    try:
        import cv2
    except ImportError:
        return "", 0.0, 0
    m = (ink * 255).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return "", 0.0, 0
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    if per <= 0 or area <= 2:
        return "line", 0.0, 0
    circ = 4 * math.pi * area / (per * per)
    hull = cv2.convexHull(c)
    solidity = area / max(cv2.contourArea(hull), 1e-6)
    approx = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
    nv = len(approx)
    x, y, w, h = cv2.boundingRect(c)
    if min(w, h) <= 3 and max(w, h) > 8:
        return "line", circ, nv
    if solidity < 0.55:
        return ("cross" if nv <= 6 else "star/complex"), circ, nv
    if circ > 0.80:
        return "circle", circ, nv
    if nv == 3:
        return "triangle", circ, nv
    if nv == 4:
        rect_fill = area / max(w * h, 1)
        return ("square" if rect_fill > 0.8 else "diamond"), circ, nv
    if solidity < 0.8:
        return "complex", circ, nv
    return "polygon", circ, nv


def rotations(mask: np.ndarray, angles=ANGLES) -> np.ndarray:
    im = Image.fromarray((mask * 255).astype(np.uint8))
    return np.stack([np.asarray(im.rotate(a, resample=Image.BILINEAR), float) / 255.0 for a in angles])


class TemplateBank:
    """All legend point templates (with rotations) for fast batched shape comparison."""

    def __init__(self):
        self.keys: List[Tuple[int, int]] = []     # (entry index, variant index) per template
        self.descs: List[SymbolDesc] = []
        self._T = None
        self._norm = None
        self._owner = None

    def add(self, entry_idx: int, var_idx: int, d: SymbolDesc):
        self.keys.append((entry_idx, var_idx))
        self.descs.append(d)

    def build(self):
        mats, owner = [], []
        for t, d in enumerate(self.descs):
            rots = rotations(d.mask)
            mats.append(rots.reshape(len(rots), -1))
            owner += [t] * len(rots)
        if mats:
            self._T = np.vstack(mats).astype(np.float32)
            self._norm = (self._T ** 2).sum(axis=1)
            self._owner = np.array(owner)

    def shape_scores(self, masks: np.ndarray) -> np.ndarray:
        """masks: n x N x N -> n x n_templates Dice similarity (best rotation)."""
        if self._T is None or not len(masks):
            return np.zeros((len(masks), len(self.descs)), np.float32)
        M = masks.reshape(len(masks), -1).astype(np.float32)
        inter = M @ self._T.T                         # n x (templates*rotations)
        mn = (M ** 2).sum(axis=1)[:, None]
        dice = 2 * inter / np.maximum(mn + self._norm[None, :], 1e-6)
        out = np.zeros((len(masks), len(self.descs)), np.float32)
        for t in range(len(self.descs)):
            out[:, t] = dice[:, self._owner == t].max(axis=1)
        return out
