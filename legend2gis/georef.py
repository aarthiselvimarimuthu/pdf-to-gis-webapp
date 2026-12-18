"""Coordinate system & georeferencing.

Order of evidence (first that works wins):
  1. GeoPDF georeferencing embedded in the PDF (ISO 32000 /VP + /Measure /GEO, image /Measure,
     or the older /LGIDict)                                     -> real-world coordinates
  2. User control points (GCP file: QGIS .points / CSV / GeoPackage)  -> real-world coordinates
  3. CAD viewport scale (/VP /Measure /RL)                        -> scaled LOCAL coordinates
  4. Scale printed on the sheet ("1:1800", 1" = 175')             -> scaled LOCAL coordinates
  5. nothing                                                     -> UNREFERENCED (PDF points)

The CRS is never invented: it comes from the GeoPDF, the GCP file header, the user, or (as a
suggestion only) from datum/zone text printed on the sheet.
"""
from __future__ import annotations

import csv
import io
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import pdfobj
from .common import LogFn, Rect, TextLine, noop_log

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

INCH_M = 0.0254
PT_M = INCH_M / 72.0
FT_M = 0.3048
USFT_M = 1200.0 / 3937.0


def page_matrix(page):
    """PDF user space -> analysed page space (PyMuPDF page coords incl. display rotation)."""
    return page.transformation_matrix * page.rotation_matrix


# =============================================================================================
# PDF georeferencing dictionaries
# =============================================================================================
@dataclass
class Viewport:
    bbox_user: Tuple[float, float, float, float]     # PDF user space (y up)
    kind: str                                        # RL | GEO
    scale: float = 0.0                               # RL: units per pt
    units: str = ""
    gpts: List[float] = field(default_factory=list)  # GEO: lat/lon pairs
    lpts: List[float] = field(default_factory=list)
    gcs: Optional[dict] = None
    name: str = ""


def _units_from_measure(m: dict) -> Tuple[float, str]:
    x = m.get("X")
    if isinstance(x, list) and x and isinstance(x[0], dict):
        c = x[0].get("C", 0)
        u = str(x[0].get("U", "")).strip()
        try:
            return float(c), u
        except (TypeError, ValueError):
            return 0.0, u
    return 0.0, ""


def parse_viewports(doc, page) -> List[Viewport]:
    out: List[Viewport] = []
    vp = pdfobj.get_key(doc, page.xref, "VP")
    if vp is None:
        return out
    if isinstance(vp, dict):
        vp = [vp]
    if not isinstance(vp, list):
        return out
    for v in vp:
        if not isinstance(v, dict):
            continue
        bb = pdfobj.nums(v.get("BBox"))
        m = v.get("Measure")
        if len(bb) != 4 or not isinstance(m, dict):
            continue
        bb = (min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3]))
        sub = str(m.get("Subtype", "RL"))
        if sub == "GEO":
            out.append(Viewport(bb, "GEO", gpts=pdfobj.nums(m.get("GPTS")), lpts=pdfobj.nums(m.get("LPTS")),
                                gcs=m.get("GCS") if isinstance(m.get("GCS"), dict) else None,
                                name=str(v.get("Name", ""))))
        else:
            c, u = _units_from_measure(m)
            if c > 0:
                out.append(Viewport(bb, "RL", scale=c, units=u, name=str(v.get("Name", ""))))
    return out


def image_geo_measures(doc, page) -> List[Tuple[Rect, Viewport]]:
    """Raster GeoPDF: /Measure on image XObjects. Returns (placement rect in page coords, vp)."""
    out = []
    try:
        infos = page.get_image_info(xrefs=True)
    except Exception:
        return out
    for inf in infos:
        xr = inf.get("xref") or 0
        if not xr:
            continue
        m = pdfobj.get_key(doc, xr, "Measure")
        if isinstance(m, dict) and str(m.get("Subtype")) == "GEO":
            r = fitz.Rect(inf["bbox"])
            out.append(((r.x0, r.y0, r.x1, r.y1),
                        Viewport((0, 0, 1, 1), "GEO", gpts=pdfobj.nums(m.get("GPTS")), lpts=pdfobj.nums(m.get("LPTS")),
                                 gcs=m.get("GCS") if isinstance(m.get("GCS"), dict) else None, name="image")))
    return out


def _gcs_to_crs(gcs: Optional[dict]):
    from pyproj import CRS
    if not gcs:
        return CRS.from_epsg(4326)
    epsg = gcs.get("EPSG")
    if isinstance(epsg, (int, float)) and epsg > 0:
        try:
            return CRS.from_epsg(int(epsg))
        except Exception:
            pass
    wkt = gcs.get("WKT")
    if isinstance(wkt, str) and wkt.strip():
        try:
            return CRS.from_wkt(wkt)
        except Exception:
            pass
    return CRS.from_epsg(4326)


def geo_affine_from_vp(vp: Viewport, page_inv, place: Optional[Rect] = None):
    """Affine PyMuPDF page coords -> projected CRS coords from a GEO measure.

    LPTS are fractions of the viewport BBox (or of the image placement for raster GeoPDF);
    GPTS are latitude/longitude pairs.  Returns (affine 6-tuple, CRS, rms) or None.
    """
    from pyproj import CRS, Transformer
    g, l = vp.gpts, vp.lpts
    n = min(len(g), len(l)) // 2
    if n < 3:
        return None
    crs = _gcs_to_crs(vp.gcs)
    geog = crs.geodetic_crs or CRS.from_epsg(4326)
    to_proj = Transformer.from_crs(geog, crs, always_xy=True)
    src, dst = [], []
    for k in range(n):
        lat, lon = g[2 * k], g[2 * k + 1]
        X, Y = to_proj.transform(lon, lat)
        fx, fy = l[2 * k], l[2 * k + 1]
        if place is None:       # viewport bbox in user space -> page coords
            x0, y0, x1, y1 = vp.bbox_user
            ux, uy = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
            p = fitz.Point(ux, uy) * page_inv             # user -> page (PyMuPDF)
            src.append((p.x, p.y))
        else:                   # image unit square (y up) placed on the page
            x0, y0, x1, y1 = place
            src.append((x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)))
        dst.append((X, Y))
    A, rms, _ = fit_affine(np.array(src), np.array(dst))
    return A, crs, rms


def parse_lgidict(doc, page):
    """Legacy TerraGo/Adobe /LGIDict (CTM + projection). Returns (affine on user space, CRS) or None."""
    lgi = pdfobj.get_key(doc, page.xref, "LGIDict")
    if lgi is None:
        return None
    if isinstance(lgi, list):
        lgi = next((d for d in lgi if isinstance(d, dict)), None)
    if not isinstance(lgi, dict):
        return None
    ctm = pdfobj.nums(lgi.get("CTM"))
    proj = lgi.get("Projection") if isinstance(lgi.get("Projection"), dict) else {}
    crs = None
    try:
        from pyproj import CRS
        pt = str(proj.get("ProjectionType", "")).upper()
        datum = str(proj.get("Datum", "WE")).upper() if not isinstance(proj.get("Datum"), dict) else "WE"
        dmap = {"WE": "WGS84", "WGE": "WGS84", "NAR": "NAD83", "NAR-C": "NAD83", "NAS": "NAD27", "NAS-C": "NAD27"}
        dat = dmap.get(datum, "WGS84")
        if pt == "UT":
            zone = int(proj.get("Zone", 0))
            south = str(proj.get("Hemisphere", "N")).upper().startswith("S")
            crs = CRS.from_proj4(f"+proj=utm +zone={zone} {'+south ' if south else ''}+datum={dat} +units=m")
        elif pt in ("GEOGRAPHIC", "GG"):
            crs = CRS.from_epsg(4326)
    except Exception:
        crs = None
    if len(ctm) == 6 and crs is not None:
        return ctm, crs
    return None


# =============================================================================================
# Text cues: scale and CRS printed on the sheet
# =============================================================================================
@dataclass
class TextScale:
    ratio: float          # ground distance / paper distance
    text: str
    rect: Rect


_SCALE_RATIO = re.compile(r"(?<![\d.])1\s*:\s*(\d{1,3}(?:[ ,.]\d{3})+|\d{2,8})(?![\d])")
_SCALE_ENG = re.compile(
    r"(\d+(?:\.\d+)?)\s*(\"|''|in(?:ch(?:es)?)?\.?|cm|mm)\s*[=:]?\s*(\d+(?:[.,]\d+)?)\s*(?:-\s*\d+\"?\s*)?"
    r"('|ft\.?|feet|foot|m\b|meters?|metres?|km)", re.I)
_SCALE_FT_ONLY = re.compile(r"scale\b[^0-9]{0,6}(?:1\s*(?:\"|'')\s*[=:]?\s*)?(\d{1,5})\s*('|ft\.?|feet)", re.I)


def _rows(text: List[TextLine]) -> List[TextLine]:
    """Join text pieces that sit on one baseline (OCR often splits '1" = 175'' into parts)."""
    out = []
    ts = sorted([t for t in text if t.text], key=lambda t: (round(t.cy / max(t.h, 1)), t.rect[0]))
    used = set()
    for i, t in enumerate(ts):
        if i in used:
            continue
        row = [t]
        used.add(i)
        for j in range(i + 1, len(ts)):
            if j in used:
                continue
            u = ts[j]
            last = row[-1]
            h = max(last.h, u.h)
            if abs(u.cy - last.cy) < 0.5 * h and 0 <= u.rect[0] - last.rect[2] < 3 * h:
                row.append(u)
                used.add(j)
        if len(row) > 1:
            x0 = min(r.rect[0] for r in row); y0 = min(r.rect[1] for r in row)
            x1 = max(r.rect[2] for r in row); y1 = max(r.rect[3] for r in row)
            out.append(TextLine((x0, y0, x1, y1), " ".join(r.text for r in row), "row"))
    return out


def find_text_scales(text: List[TextLine]) -> List[TextScale]:
    out: List[TextScale] = []
    for t in list(text) + _rows(text):
        s = t.text.replace("’", "'").replace("”", '"').replace("″", '"')
        for m in _SCALE_RATIO.finditer(s):
            v = float(re.sub(r"[ ,.]", "", m.group(1)))
            if 10 <= v <= 1e7:
                out.append(TextScale(v, s, t.rect))
        for m in _SCALE_ENG.finditer(s):
            a = float(m.group(1))
            pu = m.group(2).lower()
            b = float(m.group(3).replace(",", "."))
            gu = m.group(4).lower()
            paper_m = a * {"cm": 0.01, "mm": 0.001}.get(pu, INCH_M)
            ground_m = b * {"m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0, "km": 1000.0}.get(
                gu.rstrip("."), FT_M)
            if paper_m > 0 and ground_m > 0:
                r = ground_m / paper_m
                if 1 <= r <= 1e7:
                    out.append(TextScale(r, s, t.rect))
        if not any(o.rect == t.rect for o in out):
            m = _SCALE_FT_ONLY.search(s)          # 'Scale ... 175'' (OCR lost the 1" =)
            if m and float(m.group(1)) >= 5:
                out.append(TextScale(float(m.group(1)) * FT_M / INCH_M, s + "  [read as 1 inch = "
                                     f"{m.group(1)} ft]", t.rect))
    return out


@dataclass
class CrsCandidate:
    epsg: Optional[int]
    name: str
    evidence: str
    conf: float


_DATUMS = [
    (r"NAD\s*-?\s*83\s*\(?\s*CSRS\s*\)?", "NAD83(CSRS)"),
    (r"NAD\s*-?\s*83\s*\(?\s*2011\s*\)?", "NAD83(2011)"),
    (r"NAD\s*-?\s*83\s*\(?\s*HARN\s*\)?", "NAD83(HARN)"),
    (r"NAD\s*-?\s*83", "NAD83"),
    (r"NAD\s*-?\s*27", "NAD27"),
    (r"WGS\s*-?\s*(19)?\s*84", "WGS 84"),
    (r"ETRS\s*-?\s*(19)?\s*89", "ETRS89"),
    (r"SIRGAS\s*-?\s*2000", "SIRGAS 2000"),
    (r"GDA\s*-?\s*2020", "GDA2020"),
    (r"GDA\s*-?\s*94", "GDA94"),
    (r"PSAD\s*-?\s*56", "PSAD56"),
    (r"OSGB\s*-?\s*36", "OSGB36"),
]
_STATES = ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
           "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky",
           "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri",
           "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
           "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
           "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
           "West Virginia", "Wisconsin", "Wyoming"]
_PROJ_CACHE: Optional[list] = None


def _projected_crs_list():
    global _PROJ_CACHE
    if _PROJ_CACHE is None:
        try:
            from pyproj.database import query_crs_info
            from pyproj.enums import PJType
            _PROJ_CACHE = [(int(i.code), i.name) for i in query_crs_info(auth_name="EPSG",
                                                                       pj_types=PJType.PROJECTED_CRS)
                           if not i.deprecated]
        except Exception:
            _PROJ_CACHE = []
    return _PROJ_CACHE


def find_crs_in_text(text: List[TextLine]) -> List[CrsCandidate]:
    full = " | ".join(t.text for t in list(text) + _rows(text) if t.text)
    up = full.upper()
    out: List[CrsCandidate] = []
    for m in re.finditer(r"EPSG\s*[:#]?\s*(\d{4,6})", up):
        code = int(m.group(1))
        try:
            from pyproj import CRS
            out.append(CrsCandidate(code, CRS.from_epsg(code).name, m.group(0), 0.9))
        except Exception:
            pass
    datum = None
    dtxt = ""
    for pat, name in _DATUMS:
        m = re.search(pat, up)
        if m:
            datum, dtxt = name, m.group(0)
            break
    zm = re.search(r"(?:UTM\s*)?ZONE\s*(\d{1,2})\s*([NS]\b|NORTH|SOUTH)?", up) or \
        re.search(r"UTM\s*(\d{1,2})\s*([NS])\b", up)
    if zm and (datum or "UTM" in up):
        zone = int(zm.group(1))
        hemi = (zm.group(2) or "N")[0]
        dat = datum or "WGS 84"
        want = f"{dat} / UTM zone {zone}{hemi}"
        for code, name in _projected_crs_list():
            if name.replace(" ", "").upper() == want.replace(" ", "").upper():
                out.append(CrsCandidate(code, name, f"{dtxt} {zm.group(0)}".strip(),
                                        0.75 if datum else 0.5))
                break
    if "STATE PLANE" in up or "SPCS" in up or re.search(r"\bSPC\b", up):
        st = next((s for s in _STATES if s.upper() in up), None)
        if st:
            zone_words = [w for w in ("EAST", "WEST", "NORTH", "SOUTH", "CENTRAL", "NORTH CENTRAL",
                                      "SOUTH CENTRAL") if re.search(rf"\b{w}\b", up)]
            ft = bool(re.search(r"US\s*(SURVEY)?\s*F(EE)?T|USFT|FEET|FT\b", up))
            dat = datum or "NAD83"
            best, bs = None, 0
            for code, name in _projected_crs_list():
                if not name.startswith(dat + " /") or st not in name:
                    continue
                s = 1
                for w in zone_words:
                    if w.title() in name:
                        s += 2
                if ft == ("ft" in name):
                    s += 1
                if s > bs:
                    best, bs = (code, name), s
            if best:
                out.append(CrsCandidate(best[0], best[1], f"State Plane {st} {' '.join(zone_words)}", 0.5))
    seen, uniq = set(), []
    for c in sorted(out, key=lambda c: -c.conf):
        if c.epsg not in seen:
            uniq.append(c)
            seen.add(c.epsg)
    return uniq


# =============================================================================================
# Affine helpers
# =============================================================================================
def fit_affine(src: np.ndarray, dst: np.ndarray):
    """Least squares affine (>=3 points) or similarity (2 points). Returns (A, rms, residuals)."""
    n = len(src)
    if n == 2:
        (x1, y1), (x2, y2) = src
        (X1, Y1), (X2, Y2) = dst
        zs, zd = complex(x2 - x1, y2 - y1), complex(X2 - X1, Y2 - Y1)
        if abs(zs) < 1e-12:
            raise ValueError("the two control points coincide")
        m = zd / zs
        t = complex(X1, Y1) - m * complex(x1, y1)
        A = (m.real, -m.imag, t.real, m.imag, m.real, t.imag)
    else:
        M = np.column_stack([src, np.ones(n)])
        px, *_ = np.linalg.lstsq(M, dst[:, 0], rcond=None)
        py, *_ = np.linalg.lstsq(M, dst[:, 1], rcond=None)
        A = (float(px[0]), float(px[1]), float(px[2]), float(py[0]), float(py[1]), float(py[2]))
    res = np.hypot(A[0] * src[:, 0] + A[1] * src[:, 1] + A[2] - dst[:, 0],
                   A[3] * src[:, 0] + A[4] * src[:, 1] + A[5] - dst[:, 1])
    rms = float(np.sqrt(np.mean(res ** 2))) if n else 0.0
    return A, rms, res


class Warp:
    """World -> corrected world: affine + optional smooth residual field (rubber sheet)."""

    def __init__(self, A, kind: str = "affine", field=None, center=(0.0, 0.0), scale: float = 1.0):
        self.A, self.kind, self.field, self.c, self.s = A, kind, field, center, scale

    def __call__(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        A = self.A
        X = A[0] * x + A[1] * y + A[2]
        Y = A[3] * x + A[4] * y + A[5]
        if self.field is None or X.size == 0:
            return X, Y
        shp = X.shape
        u = np.column_stack([(X.ravel() - self.c[0]) / self.s, (Y.ravel() - self.c[1]) / self.s])
        d = self.field(u) * self.s
        return X + d[:, 0].reshape(shp), Y + d[:, 1].reshape(shp)


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin-plate spline kernel r^2 log r, written with r^2 (0 at r = 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 0.5 * r2 * np.log(r2)
    return np.where(r2 > 0, k, 0.0)


def _residual_field(u: np.ndarray, r: np.ndarray, kind: str):
    """Smooth residual field. Evaluated element-wise with a FIXED summation order, so a vertex always
    gets exactly the same output whatever batch it is transformed in - shared vertices of
    neighbouring polygons stay identical (no micro overlaps / gaps)."""
    u = np.asarray(u, float)
    r = np.asarray(r, float)
    if kind == "tps":
        n = len(u)
        d2 = (u[:, None, 0] - u[None, :, 0]) ** 2 + (u[:, None, 1] - u[None, :, 1]) ** 2
        K = _tps_kernel(d2)
        P = np.column_stack([np.ones(n), u])
        M = np.zeros((n + 3, n + 3))
        M[:n, :n], M[:n, n:], M[n:, :n] = K, P, P.T
        rhs = np.zeros((n + 3, 2))
        rhs[:n] = r
        sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
        w, a = sol[:n], sol[n:]
        cx, cy = u[:, 0].copy(), u[:, 1].copy()

        def field(q):
            q = np.asarray(q, float)
            x, y = q[:, 0], q[:, 1]
            ox = a[0, 0] + a[1, 0] * x + a[2, 0] * y
            oy = a[0, 1] + a[1, 1] * x + a[2, 1] * y
            for j in range(n):                               # fixed order, element-wise
                kj = _tps_kernel((x - cx[j]) ** 2 + (y - cy[j]) ** 2)
                ox = ox + w[j, 0] * kj
                oy = oy + w[j, 1] * kj
            return np.column_stack([ox, oy])
        return field
    # 2nd order polynomial
    def design(q):
        x, y = q[:, 0], q[:, 1]
        return [np.ones(len(q)), x, y, x * x, x * y, y * y]
    coef, *_ = np.linalg.lstsq(np.column_stack(design(u)), r, rcond=None)

    def field(q):
        cols = design(np.asarray(q, float))
        ox = np.zeros(len(cols[0]))
        oy = np.zeros(len(cols[0]))
        for k, ccol in enumerate(cols):                      # fixed order, element-wise
            ox = ox + coef[k, 0] * ccol
            oy = oy + coef[k, 1] * ccol
        return np.column_stack([ox, oy])
    return field


def fit_warp(src: np.ndarray, dst: np.ndarray, method: str = "auto") -> Tuple["Warp", dict]:
    """Fit src -> dst (both world coordinates). auto = thin-plate spline with >= 10 points,
    2nd-order polynomial with >= 6, affine otherwise. Returns the warp and a quality report with a
    leave-one-out check (an exact spline always hits its own control points)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    A, rms_aff, res_aff = fit_affine(src, dst)
    kind = method
    if method == "auto":
        kind = "tps" if n >= 10 else ("poly2" if n >= 6 else "affine")
    if (kind == "tps" and n < 4) or (kind == "poly2" and n < 6):
        kind = "affine"

    def build(idx):
        Ai, _, _ = fit_affine(src[idx], dst[idx])
        if kind == "affine":
            return Warp(Ai)
        pred = np.column_stack([Ai[0] * src[idx, 0] + Ai[1] * src[idx, 1] + Ai[2],
                                Ai[3] * src[idx, 0] + Ai[4] * src[idx, 1] + Ai[5]])
        c = pred.mean(axis=0)
        sc = float(max(np.ptp(pred[:, 0]), np.ptp(pred[:, 1]), 1e-12))
        f = _residual_field((pred - c) / sc, (dst[idx] - pred) / sc, kind)
        return Warp(Ai, kind, f, (float(c[0]), float(c[1])), sc)

    W = build(np.arange(n))
    X, Y = W(src[:, 0], src[:, 1])
    res = np.hypot(X - dst[:, 0], Y - dst[:, 1])
    loo = []
    min_n = {"affine": 3, "poly2": 6, "tps": 4}[kind]
    if n - 1 >= min_n:
        for i in range(n):
            idx = np.array([j for j in range(n) if j != i])
            try:
                Wi = build(idx)
                xi, yi = Wi(src[i:i + 1, 0], src[i:i + 1, 1])
                loo.append(float(np.hypot(xi[0] - dst[i, 0], yi[0] - dst[i, 1])))
            except Exception:
                pass
    rep = dict(kind=kind, n=n, rms_affine=rms_aff, rms=float(np.sqrt(np.mean(res ** 2))) if n else 0.0,
               max=float(res.max()) if n else 0.0,
               check_rms=float(np.sqrt(np.mean(np.square(loo)))) if loo else None,
               residuals=[float(v) for v in res], check=[float(v) for v in loo])
    return W, rep


WARP_NAMES = {"affine": "affine", "poly2": "2nd-order polynomial", "tps": "thin-plate spline (rubber sheet)"}


def affine_scale(A) -> float:
    return math.sqrt(abs(A[0] * A[4] - A[1] * A[3]))


# =============================================================================================
# GCP files
# =============================================================================================
@dataclass
class GcpRow:
    sx: float
    sy: float
    wx: float
    wy: float
    space: str        # 'ambiguous' (QGIS source) | 'pdf' (explicit pdf_x/pdf_y) | 'local'
    label: str = ""


def read_gcp_file(path: str, log: LogFn = noop_log) -> Tuple[List[GcpRow], Optional[object], int]:
    """Read QGIS .points / CSV / GeoPackage GCPs. Returns (rows, CRS from header or None, skipped)."""
    ext = os.path.splitext(path.lower())[1]
    if ext == ".gpkg" and not path.lower().endswith(".gpkg.points"):
        return _read_gcp_gpkg(path, log)
    enc = "utf-8-sig"
    for e in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, encoding=e, newline="") as fh:
                fh.read()
            enc = e
            break
        except UnicodeDecodeError:
            continue
    with open(path, encoding=enc, newline="") as fh:
        raw = fh.read().splitlines()
    crs = None
    data = []
    for ln in raw:
        if ln.startswith("#"):
            m = re.match(r"#\s*CRS\s*:\s*(.+)", ln)
            if m:
                try:
                    from pyproj import CRS
                    crs = CRS.from_user_input(m.group(1).strip())
                except Exception:
                    crs = None
            continue
        if ln.strip():
            data.append(ln)
    rows, skipped = [], 0
    if not data:
        return rows, crs, skipped
    dialect = csv.Sniffer().sniff(data[0], delimiters=",;\t") if data else csv.excel
    for r in csv.DictReader(io.StringIO("\n".join(data)), dialect=dialect):
        k = {(kk or "").strip().lower(): (vv or "").strip() for kk, vv in r.items()}
        g = _parse_row(k)
        if g is None:
            skipped += 1
        else:
            rows.append(g)
    return rows, crs, skipped


def _parse_row(k: Dict[str, str], geom=None) -> Optional[GcpRow]:
    if k.get("enable", k.get("enabled", "1")) in ("0", "false", "False", "no"):
        return None
    try:
        if "mapx" in k:
            return GcpRow(float(k["sourcex"]), float(k["sourcey"]), float(k["mapx"]), float(k["mapy"]), "ambiguous")
        if "map_x" in k:
            return GcpRow(float(k.get("pixel_x", k.get("source_x", "nan"))), float(k.get("pixel_y", k.get("source_y", "nan"))),
                          float(k["map_x"]), float(k["map_y"]), "ambiguous")
        if geom is not None and not geom.is_empty:
            sx = k.get("pixelx", k.get("pixel_x", k.get("sourcex", k.get("source_x"))))
            sy = k.get("pixely", k.get("pixel_y", k.get("sourcey", k.get("source_y"))))
            return GcpRow(float(sx), float(sy), geom.x, geom.y, "ambiguous")
        if "from_x" in k:                      # alignment links in output coordinates
            return GcpRow(float(k["from_x"]), float(k["from_y"]), float(k["to_x"]), float(k["to_y"]), "world",
                          k.get("label", k.get("id", "")))
        if "pdf_x" in k:
            return GcpRow(float(k["pdf_x"]), float(k["pdf_y"]), float(k["world_x"]), float(k["world_y"]), "pdf",
                          k.get("label", k.get("id", "")))
        if "local_x" in k:
            return GcpRow(float(k["local_x"]), float(k["local_y"]), float(k["world_x"]), float(k["world_y"]), "local",
                          k.get("label", k.get("id", "")))
    except (TypeError, ValueError, KeyError):
        return None
    return None


def _read_gcp_gpkg(path: str, log: LogFn):
    import pyogrio
    import geopandas as gpd
    layers = [l[0] for l in pyogrio.list_layers(path)]
    layer = next((l for l in layers if l.lower() in ("gcppoints", "gcp_points", "gcp", "gcps")), layers[0])
    gdf = gpd.read_file(path, layer=layer)
    rows, skipped = [], 0
    for _, r in gdf.iterrows():
        k = {c.strip().lower(): str(r[c]).strip() for c in gdf.columns if c != "geometry"}
        g = _parse_row(k, r.geometry)
        if g is None:
            skipped += 1
        else:
            rows.append(g)
    return rows, gdf.crs, skipped


# =============================================================================================
# The transform used for output
# =============================================================================================
@dataclass
class GeoInfo:
    status: str = "UNREFERENCED"              # GEOREFERENCED | SCALED_LOCAL | UNREFERENCED
    method: str = ""
    crs: Optional[object] = None              # pyproj CRS of the output (None = local / unknown)
    crs_label: str = "undefined (local coordinates)"
    units: str = "pt"
    scale_m_per_pt: Optional[float] = None
    text_scales: List[TextScale] = field(default_factory=list)
    crs_candidates: List[CrsCandidate] = field(default_factory=list)
    gcp_report: Dict[str, object] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    viewport_rect: Optional[Rect] = None      # map viewport in page coords (from /VP)
    local_desc: str = ""


class CoordTransform:
    """PyMuPDF page coords (y down) -> output coords.

    local = (PDF user space - origin) * scale        (y up)
    world = A * local                                 (when georeferenced)
    """

    def __init__(self, page, info: GeoInfo, origin=(0.0, 0.0), scale: float = 1.0, page_affine=None):
        self.inv = ~page_matrix(page)                # page -> PDF user space
        self.ox, self.oy = origin
        self.s = scale
        self.A = None                                # local -> world
        self.page_affine = page_affine               # page coords -> world directly (GeoPDF)
        self.info = info
        self.post = None                             # world -> corrected world (GCP rubber-sheet), optional

    def local_of_page(self, x, y):
        a, b, c, d, e, f = self.inv.a, self.inv.b, self.inv.c, self.inv.d, self.inv.e, self.inv.f
        ux = x * a + y * c + e
        uy = x * b + y * d + f
        return (ux - self.ox) * self.s, (uy - self.oy) * self.s

    def __call__(self, x, y):
        X, Y = self._base(x, y)
        if self.post is not None:
            return self.post(X, Y)
        return X, Y

    def _base(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if self.page_affine is not None:
            P = self.page_affine
            return P[0] * x + P[1] * y + P[2], P[3] * x + P[4] * y + P[5]
        lx, ly = self.local_of_page(x, y)
        if self.A is not None:
            A = self.A
            return A[0] * lx + A[1] * ly + A[2], A[3] * lx + A[4] * ly + A[5]
        return lx, ly

    def geom(self, g):
        import shapely
        return shapely.transform(g, lambda a: np.column_stack(self(a[:, 0], a[:, 1])))


def build_transform(pd, map_region_hint: Optional[Rect], gcp_path: Optional[str], epsg: Optional[int],
                    gcp_space: str = "auto", log: LogFn = noop_log,
                    warp: str = "auto") -> Tuple[CoordTransform, GeoInfo]:
    from pyproj import CRS
    doc, page = pd.doc, pd.page
    info = GeoInfo()
    info.text_scales = find_text_scales(pd.text)
    info.crs_candidates = find_crs_in_text(pd.text)
    inv = ~page_matrix(page)
    vps = parse_viewports(doc, page)
    geo_vps = [v for v in vps if v.kind == "GEO"]
    rl_vps = [v for v in vps if v.kind == "RL"]
    if rl_vps:
        # the map viewport: smallest RL viewport that contains the data hint (v1.6 rule, kept for
        # backward compatibility of local coordinates and existing GCP files)
        cands = rl_vps
        if map_region_hint is not None:
            cx, cy = (map_region_hint[0] + map_region_hint[2]) / 2, (map_region_hint[1] + map_region_hint[3]) / 2
            u = fitz.Point(cx, cy) * inv
            inside = [v for v in cands if v.bbox_user[0] <= u.x <= v.bbox_user[2] and v.bbox_user[1] <= u.y <= v.bbox_user[3]]
            cands = inside or cands
        vp = sorted(cands, key=lambda v: (v.bbox_user[2] - v.bbox_user[0]) * (v.bbox_user[3] - v.bbox_user[1]))[0]
        r = fitz.Rect(vp.bbox_user[0], vp.bbox_user[1], vp.bbox_user[2], vp.bbox_user[3]) * page_matrix(page)
        info.viewport_rect = (r.x0, r.y0, r.x1, r.y1)
    else:
        vp = None

    T: Optional[CoordTransform] = None
    # ---- 1. GeoPDF -----------------------------------------------------------------------------
    for v in geo_vps:
        res = geo_affine_from_vp(v, page_matrix(page))
        if res:
            A, crs, rms = res
            T = CoordTransform(page, info, page_affine=A)
            info.status, info.crs = "GEOREFERENCED", crs
            info.method = f"GeoPDF viewport georeferencing (fit RMS {rms:.3f} {crs.axis_info[0].unit_name if crs.axis_info else ''})"
            info.units = crs.axis_info[0].unit_name if crs.axis_info else "?"
            break
    if T is None:
        for place, v in image_geo_measures(doc, page):
            res = geo_affine_from_vp(v, page_matrix(page), place)
            if res:
                A, crs, rms = res
                T = CoordTransform(page, info, page_affine=A)
                info.status, info.crs = "GEOREFERENCED", crs
                info.method = f"GeoPDF raster georeferencing (fit RMS {rms:.3f})"
                info.units = crs.axis_info[0].unit_name if crs.axis_info else "?"
                break
    if T is None:
        lgi = parse_lgidict(doc, page)
        if lgi:
            ctm, crs = lgi
            a, b, c, d, e, f = ctm
            # LGIDict CTM maps PDF user space -> projected coordinates; compose with page->user
            I = inv
            A = (a * I.a + c * I.b, a * I.c + c * I.d, a * I.e + c * I.f + e,
                 b * I.a + d * I.b, b * I.c + d * I.d, b * I.e + d * I.f + f)
            T = CoordTransform(page, info, page_affine=A)
            info.status, info.crs = "GEOREFERENCED", crs
            info.method = "GeoPDF /LGIDict (legacy) - verify position"
            info.units = "m"
            info.warnings.append("legacy LGIDict georeferencing decoded - check alignment against a basemap")

    # ---- local frame (scale) -----------------------------------------------------------------------
    if T is None:
        best_text = _pick_text_scale(info.text_scales)
        if vp is not None:
            units = vp.units or ""
            s = vp.scale
            unit_name = {"m": "m", "ft": "ft", "in": "in", "mi": "mi", "km": "km", "": "m (assumed)",
                         " ": "m (assumed)"}.get(units.strip().lower(), units)
            check = ""
            if best_text is not None:
                exp_m = best_text.ratio * PT_M
                if abs(s / exp_m - 1) < 0.03:
                    unit_name, check = "m", f" - confirmed by sheet scale '{best_text.text.strip()}'"
                elif abs(s / (exp_m / FT_M) - 1) < 0.03:
                    unit_name, check = "ft", f" - confirmed by sheet scale '{best_text.text.strip()}'"
                else:
                    info.warnings.append(f"viewport scale ({s:g} units/pt) disagrees with printed scale "
                                         f"'{best_text.text.strip()}' - check units")
            T = CoordTransform(page, info, origin=(vp.bbox_user[0], vp.bbox_user[1]), scale=s)
            info.status, info.units = "SCALED_LOCAL", unit_name
            info.scale_m_per_pt = s if unit_name.startswith("m") else (s * FT_M if unit_name == "ft" else None)
            info.method = f"CAD viewport scale 1 pt = {s:g} {unit_name}{check}"
            info.local_desc = "origin = lower-left corner of the CAD map viewport"
        elif best_text is not None:
            s = best_text.ratio * PT_M
            T = CoordTransform(page, info, origin=(0.0, 0.0), scale=s)
            info.status, info.units, info.scale_m_per_pt = "SCALED_LOCAL", "m", s
            info.method = f"printed sheet scale '{best_text.text.strip()}' (1:{best_text.ratio:,.0f}) -> 1 pt = {s:.4f} m"
            info.local_desc = "origin = lower-left corner of the PDF page"
            info.warnings.append("scale read from the sheet text - valid only if the PDF was not resized when printed")
        else:
            T = CoordTransform(page, info, origin=(0.0, 0.0), scale=1.0)
            info.status, info.units = "UNREFERENCED", "pt"
            info.method = "no scale or georeferencing in the PDF - coordinates are PDF points (1/72 inch)"
            info.local_desc = "origin = lower-left corner of the PDF page, y up"

    # ---- 2. user GCPs ------------------------------------------------------------------------------
    if gcp_path:
        if info.status == "GEOREFERENCED":
            try:
                _refine_with_links(T, pd, info, gcp_path, warp, log)
            except Exception as exc:
                info.warnings.append(f"alignment links not used: {exc}")
                log(f"  ! alignment links not used: {exc}")
        else:
            _apply_gcps(T, pd, info, gcp_path, epsg, gcp_space, map_region_hint, log, warp)
    if info.status != "GEOREFERENCED" and epsg and not gcp_path:
        info.warnings.append(f"EPSG:{epsg} given without control points - coordinates stay LOCAL, CRS not assigned")
    if info.crs is not None:
        try:
            code = info.crs.to_epsg(min_confidence=25)
        except Exception:
            code = None
        if info.crs_candidates and code and info.crs_candidates[0].epsg and info.crs_candidates[0].epsg != code:
            info.warnings.append(f"output CRS EPSG:{code} differs from the datum/zone printed on the sheet "
                                 f"({info.crs_candidates[0].name}, EPSG:{info.crs_candidates[0].epsg}) - "
                                 f"make sure the control points use the intended CRS")
        info.crs_label = f"EPSG:{code} - {info.crs.name}" if code else info.crs.name
    log(f"  Coordinates: {info.status} - {info.method}")
    if info.crs_candidates:
        c = info.crs_candidates[0]
        log(f"  CRS printed on sheet: {c.name} (EPSG:{c.epsg}) from '{c.evidence}'")
    return T, info


def _pick_text_scale(scales: List[TextScale]) -> Optional[TextScale]:
    if not scales:
        return None
    from collections import Counter
    cnt = Counter(round(s.ratio) for s in scales)
    labelled = [s for s in scales if re.search(r"scale", s.text, re.I)]
    if labelled:
        return labelled[0]
    r = cnt.most_common(1)[0][0]
    return next(s for s in scales if round(s.ratio) == r)


def _refine_with_links(T: CoordTransform, pd, info: GeoInfo, path: str, warp: str, log: LogFn):
    """PDF already georeferenced (GeoPDF): the GCP file holds ALIGNMENT LINKS - where a point lies in
    the output now (from_x/from_y, output CRS; or PDF page points) and where it is on the orthophoto
    (to_x/to_y, output CRS). An affine correction plus (with enough links) a rubber sheet is fitted."""
    rows, _, skipped = read_gcp_file(path, log)
    if len(rows) < 2:
        raise ValueError(f"{len(rows)} usable link(s) - at least 2 are needed (6+ for a rubber sheet)")
    W_, H_ = pd.width, pd.height
    cx, cy = T._base(np.array([0.0, W_, W_, 0.0]), np.array([0.0, 0.0, H_, H_]))
    wx0, wx1, wy0, wy1 = float(cx.min()), float(cx.max()), float(cy.min()), float(cy.max())
    mx, my = 0.5 * (wx1 - wx0), 0.5 * (wy1 - wy0)
    src = []
    for r in rows:
        in_world = wx0 - mx <= r.sx <= wx1 + mx and wy0 - my <= r.sy <= wy1 + my
        in_page = 0 <= r.sx <= W_ and 0 <= r.sy <= H_
        if r.space == "pdf" or (r.space == "ambiguous" and in_page and not in_world):
            X, Y = T._base(np.array([r.sx]), np.array([r.sy]))
            src.append((float(X[0]), float(Y[0])))
        else:
            src.append((r.sx, r.sy))
    src = np.asarray(src, float)
    dst = np.array([(r.wx, r.wy) for r in rows], float)
    Wp, rp = fit_warp(src, dst, warp)
    sc = affine_scale(Wp.A)
    if not 0.5 < sc < 2.0:
        raise ValueError(f"links imply a scale change of x{sc:.2f} - are from/to in the output CRS "
                         f"({info.crs.name if info.crs else '?'})?")
    T.post = Wp
    chk = f", check (leave-one-out) {rp['check_rms']:.3f}" if rp["check_rms"] is not None else ""
    info.method += (f"; aligned with {rp['n']} links: {WARP_NAMES[rp['kind']]} "
                    f"(affine RMS {rp['rms_affine']:.3f} -> {rp['rms']:.3f}{chk})")
    info.gcp_report = {"file": os.path.basename(path), "n": rp["n"], "skipped": skipped,
                       "source_space": "alignment links (output CRS)", "rms": rp["rms"], "max": rp["max"],
                       "scale": sc, "transform": WARP_NAMES[rp["kind"]], "rms_affine": rp["rms_affine"],
                       "check_rms": rp["check_rms"],
                       "residuals": [{"n": i + 1, "world_x": r.wx, "world_y": r.wy, "residual": e,
                                      "check": (rp["check"][i] if i < len(rp["check"]) else None)}
                                     for i, (r, e) in enumerate(zip(rows, rp["residuals"]))]}
    log(f"  Alignment: {info.method.split('; ', 1)[-1]}")


def _apply_gcps(T: CoordTransform, pd, info: GeoInfo, path: str, epsg: Optional[int], space: str,
                region: Optional[Rect], log: LogFn, warp: str = "affine"):
    from pyproj import CRS
    rows, hdr_crs, skipped = read_gcp_file(path, log)
    if skipped:
        log(f"  ! {skipped} GCP rows skipped (disabled or unreadable values)")
    if len(rows) < 2:
        raise ValueError(f"GCP file has {len(rows)} usable control point(s) - at least 2 are needed (3+ recommended)")
    W, H = pd.width, pd.height
    # candidate interpretations of the source coordinates
    def as_local(r: GcpRow, mode: str):
        if mode == "local":
            return r.sx, r.sy
        if mode == "pdf":            # PyMuPDF page points (y down)
            return T.local_of_page(r.sx, r.sy)
        if mode == "pdf_user":       # PDF user space (y up)
            return (r.sx - T.ox) * T.s, (r.sy - T.oy) * T.s
        if mode == "pixel_neg":      # QGIS raster pixel coords at 72 dpi (y negative)
            return T.local_of_page(r.sx, -r.sy)
        raise ValueError(mode)

    lx0, ly0 = T.local_of_page(0, H)
    lx1, ly1 = T.local_of_page(W, 0)
    ext = {"local": (min(lx0, lx1), min(ly0, ly1), max(lx0, lx1), max(ly0, ly1)),
           "pdf": (0, 0, W, H), "pdf_user": (0, 0, W, H), "pixel_neg": (0, -H, W, 0)}
    dst = np.array([(r.wx, r.wy) for r in rows])
    fixed = [r for r in rows if r.space != "ambiguous"]
    amb = [r for r in rows if r.space == "ambiguous"]
    modes = ["local", "pdf", "pdf_user", "pixel_neg"] if space == "auto" else [space]
    scores = {}
    for m in modes:
        e = ext[m]
        mx, my = 0.05 * (e[2] - e[0]), 0.05 * (e[3] - e[1])
        inside = np.mean([e[0] - mx <= r.sx <= e[2] + mx and e[1] - my <= r.sy <= e[3] + my for r in amb]) if amb else 1
        src = np.array([as_local(r, m if r.space == "ambiguous" else ("local" if r.space == "local" else "pdf"))
                        for r in rows])
        try:
            A, rms, res = fit_affine(src, dst)
        except Exception:
            continue
        sc = affine_scale(A)
        plaus = 1.0 if 0.6 < sc < 1.6 else 0.6      # local metres -> metric world ~ 1:1
        scores[m] = (inside * plaus, rms, A, res, src, sc)
    if not scores:
        raise ValueError("could not fit a transformation to the control points")
    order = sorted(scores, key=lambda m: (-scores[m][0], m != "local"))
    best = order[0]
    score, rms, A, res, src, sc = scores[best]
    T.A = A
    crs = None
    if epsg:
        crs = CRS.from_epsg(int(epsg))
        if hdr_crs is not None:
            try:
                if hdr_crs.to_epsg() and hdr_crs.to_epsg() != int(epsg):
                    info.warnings.append(f"EPSG:{epsg} entered but GCP file header says {hdr_crs.name} - entered value used")
            except Exception:
                pass
    elif hdr_crs is not None:
        crs = hdr_crs
        try:                                   # normalise a WKT header to its EPSG definition
            code = hdr_crs.to_epsg(min_confidence=25)
            if code:
                crs = CRS.from_epsg(code)
        except Exception:
            pass
    elif info.crs_candidates:
        info.warnings.append("no EPSG given and none in the GCP file - output CRS left undefined "
                             f"(sheet text suggests {info.crs_candidates[0].name})")
    info.crs = crs
    info.status = "GEOREFERENCED"
    names = {"local": "local coordinates of this tool's output", "pdf": "PDF page points",
             "pdf_user": "PDF user-space points", "pixel_neg": "raster pixels (72 dpi)"}
    info.method = (f"{len(rows)} control points, {'affine' if len(rows) >= 3 else 'similarity'} transform, "
                   f"RMS {rms:.3f}, max {float(np.max(res)):.3f} (source = {names[best]})")
    info.gcp_report = {
        "file": os.path.basename(path), "n": len(rows), "skipped": skipped, "source_space": names[best],
        "rms": rms, "max": float(np.max(res)), "scale": sc,
        "residuals": [{"n": i + 1, "world_x": r.wx, "world_y": r.wy, "residual": float(e)}
                      for i, (r, e) in enumerate(zip(rows, res))],
    }
    if rms > 5 * max(1e-9, np.median(res) + 1e-6) and len(rows) >= 4:
        info.warnings.append("some control points have large residuals - check the GCP table in the report")
    # rubber sheet on top of the affine fit (local distortion of the printed map)
    if warp != "affine" and len(rows) >= 6:
        pred = np.column_stack([A[0] * src[:, 0] + A[1] * src[:, 1] + A[2], A[3] * src[:, 0] + A[4] * src[:, 1] + A[5]])
        Wp, rp = fit_warp(pred, dst, warp)
        if rp["kind"] != "affine":
            T.post = Wp
            chk = f", check (leave-one-out) {rp['check_rms']:.3f}" if rp["check_rms"] is not None else ""
            info.method += f"; + {WARP_NAMES[rp['kind']]} (RMS {rp['rms']:.3f}{chk})"
            info.gcp_report.update(transform=WARP_NAMES[rp["kind"]], rms_affine=rms, check_rms=rp["check_rms"],
                                   rms=rp["rms"], max=rp["max"])
            for i, row in enumerate(info.gcp_report["residuals"]):
                row["residual"] = rp["residuals"][i]
                row["check"] = rp["check"][i] if i < len(rp["check"]) else None
    log(f"  Georeferencing: {info.method}")
