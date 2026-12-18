"""Steps 8-9: match map features to legend entries (dynamic symbology), confidence scoring,
unknown-feature handling and geometry decisions."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import symbols as sym
from .common import (AMBIGUOUS, KNOWN, KNOWN_UNCERTAIN_GEOM, LINE, POINT, POLYGON, UNKNOWN, UNKNOWN_NAME, Item,
                     LogFn, TextLine, clean_layer_name, color_name, color_sim, hex_lab, is_near_white, noop_log,
                     rect_center, tokens)
from .legend import LegendEntry
from .vector import StyleGroup, SymbolCand, iter_polygons, polygonize_network, rebuild_lines, stroke_lines

ACCEPT = 0.60          # legend match accepted
STRONG = 0.75          # no review needed


@dataclass
class Feature:
    geom: object                       # shapely geometry in PAGE coordinates
    gtype: str                         # Point | Line | Polygon
    layer: str
    name: str
    legend_text: str = ""
    category: str = ""
    entry: int = 0
    status: str = UNKNOWN
    conf_name: float = 0.0
    conf_geom: float = 0.0
    review: bool = False
    review_why: List[str] = field(default_factory=list)
    method: str = "vector"
    stroke: str = ""
    fill: str = ""
    line_w: float = 0.0
    dashed: bool = False
    opacity: float = 1.0
    shape: str = ""
    size: float = 0.0
    sym_color: str = ""
    cad_layer: str = ""
    style_id: str = ""
    label: str = ""
    best_guess: str = ""
    n_objects: int = 0
    z: float = -1.0                    # PDF painting order (later = on top); -1 = unknown
    src_gid: int = -1                  # style group the feature was built from (internal)

    @property
    def confidence(self) -> float:
        if self.entry:
            return round(min(self.conf_name, self.conf_geom), 2)
        return round(self.conf_geom * 0.5, 2)


@dataclass
class MatchResult:
    features: List[Feature]
    entry_stats: Dict[int, dict]
    group_info: List[dict]
    redundant_outlines: int = 0
    notes: List[str] = field(default_factory=list)
    scale_k: float = 1.0


# =============================================================================================
# helpers
# =============================================================================================
def _lab_arr(colors: List[Tuple[str, float]], k: int = 4):
    lab = np.zeros((k, 3))
    w = np.zeros(k)
    for i, (h, wt) in enumerate(colors[:k]):
        lab[i] = hex_lab(h)
        w[i] = wt
    return lab, w


def _color_scores(cands: List[sym.SymbolDesc], tmpls: List[sym.SymbolDesc]) -> np.ndarray:
    """Vectorised dominant-colour similarity (n x m)."""
    n, m = len(cands), len(tmpls)
    out = np.zeros((n, m), np.float32)
    if not n or not m:
        return out
    CL = np.zeros((n, 4, 3)); CW = np.zeros((n, 4))
    for i, d in enumerate(cands):
        CL[i], CW[i] = _lab_arr(d.colors)
    TL = np.zeros((m, 4, 3)); TW = np.zeros((m, 4))
    for j, d in enumerate(tmpls):
        TL[j], TW[j] = _lab_arr(d.colors)
    for s in range(0, n, 800):
        cl, cw = CL[s:s + 800], CW[s:s + 800]
        D = np.sqrt(((cl[:, None, :, None, :] - TL[None, :, None, :, :]) ** 2).sum(-1))   # b x m x 4 x 4
        S = np.clip(1.0 - (D - 6.0) / 30.0, 0.0, 1.0)
        S = np.where(TW[None, :, None, :] > 0, S, 0.0)
        a = (S.max(axis=3) * cw[:, None, :]).sum(axis=2)
        S2 = np.where(cw[:, None, :, None] > 0, S, 0.0)
        b = (S2.max(axis=2) * TW[None, :, :]).sum(axis=2)
        out[s:s + 800] = 0.5 * (a + b)
    return out


def _chroma_frac(d: sym.SymbolDesc) -> float:
    tot = 0.0
    for h, w in d.colors:
        L, a, b = hex_lab(h)
        if math.hypot(a, b) > 18:
            tot += w
    return tot


def _chroma_structure(cands: List[sym.SymbolDesc], tmpls: List[sym.SymbolDesc]) -> np.ndarray:
    a = np.array([_chroma_frac(d) for d in cands])[:, None]
    b = np.array([_chroma_frac(d) for d in tmpls])[None, :]
    return (1.0 - np.abs(a - b)).astype(np.float32)


def _name_sim(layer: str, label: str) -> float:
    a, b = set(tokens(layer)), set(tokens(label))
    a -= {"gps", "ab", "lyr", "layer"}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def style_id(*parts) -> str:
    return "S" + hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:6].upper()


def line_score(g: StyleGroup, e: LegendEntry) -> float:
    col = g.line_color
    if not col or not e.line_color:
        return 0.0
    cs = color_sim(col, e.line_color)
    if cs <= 0:
        return 0.0
    w1, w2 = g.line_width, e.line_width
    ws = (min(w1, w2) / max(w1, w2)) ** 0.5 if w1 > 0 and w2 > 0 else 0.8
    if g.is_dashed == e.dashed:
        ds = 1.0
        if e.dashed and g.dash_pattern[0] > 0 and e.dash[0] > 0:
            r1 = g.dash_pattern[0] / max(g.dash_pattern[1], 0.1)
            r2 = e.dash[0] / max(e.dash[1], 0.1)
            ds = 0.85 + 0.15 * (min(r1, r2) / max(r1, r2))
    else:
        ds = 0.45
    s = cs * (0.65 + 0.35 * ws) * ds
    if g.layer:
        s = min(1.0, s + 0.1 * _name_sim(g.layer, e.label))
    return float(s)


def poly_score(g: StyleGroup, e: LegendEntry, outline_only: bool = False) -> float:
    if outline_only:
        ref = e.stroke or e.fill
        cs = color_sim(g.stroke or g.fill, ref)
        s = cs * (0.85 if e.fill and not is_near_white(e.fill) else 1.0)
    else:
        if not g.fill:
            return 0.0
        if e.fill:
            s = color_sim(g.fill, e.fill)
        elif e.stroke:
            s = 0.8 * color_sim(g.fill, e.stroke)
        else:
            return 0.0
        if s > 0 and e.stroke and g.stroke and e.stroke != e.fill:
            s *= 0.75 + 0.25 * color_sim(g.stroke, e.stroke)
        if abs(g.fill_op - e.opacity) > 0.2:
            s *= 0.85
    if g.layer:
        s = min(1.0, s + 0.1 * _name_sim(g.layer, e.label))
    return float(s)


def _status(conf_name: float, conf_geom: float, known: bool) -> str:
    if known and conf_name >= ACCEPT:
        return KNOWN if conf_geom >= 0.6 else KNOWN_UNCERTAIN_GEOM
    return UNKNOWN_NAME if conf_geom >= 0.6 else UNKNOWN


# =============================================================================================
# main
# =============================================================================================
def match_all(entries: List[LegendEntry], groups: List[StyleGroup], syms: List[SymbolCand], text: List[TextLine],
              marker_size: float, opts: dict, log: LogFn = noop_log) -> MatchResult:
    ent = {e.idx: e for e in entries if not e.skip}
    feats: List[Feature] = []
    notes: List[str] = []
    cad_names = bool(opts.get("cad_names"))
    style_names: Dict[str, str] = opts.get("style_names") or {}
    min_rep = int(opts.get("min_repeat", 3))

    # ------------------------------------------------------------------ point symbols ----------
    pt_entries = [e for e in ent.values() if e.geom == POINT and e.variants]
    bank = sym.TemplateBank()
    for e in pt_entries:
        for vi, d in enumerate(e.variants):
            bank.add(e.idx, vi, d)
    bank.build()
    for s in syms:
        s.desc = sym.describe(s.items, s.rect)
    if bank.descs and syms:
        masks = np.stack([s.desc.mask for s in syms])
        SH = 0.7 * bank.shape_scores(masks) + 0.3 * sym.profile_scores([s.desc for s in syms], bank.descs)
        CO = _color_scores([s.desc for s in syms], bank.descs)          # n x t
        tsize = np.array([d.size for d in bank.descs])
        csize = np.array([s.size for s in syms])
        R = csize[:, None] / np.maximum(tsize[None, :], 1e-6)
        good = (SH > 0.8) & (CO > 0.8)
        k = float(np.median(R[good])) if good.sum() >= 8 else 1.0
        size_s = np.exp(-np.abs(np.log(np.maximum(R / k, 1e-6))) / 0.6)
        cvar = np.array([ent[bank.keys[t][0]].color_variable for t in range(len(bank.keys))])
        # colour-variable legend items (e.g. 'nozzle by colour'): hue is an attribute, so compare the
        # colour *structure* (how much of the symbol is chromatic vs black/grey) instead of the hue
        CS = _chroma_structure([s.desc for s in syms], bank.descs)
        COL = np.where(cvar[None, :], CS, CO)
        wsh = np.where(cvar, 0.7, 0.55)
        S = (wsh[None, :] * SH + (1 - wsh[None, :]) * COL) * (0.9 + 0.1 * size_s)
        # best template per entry
        eidx = np.array([bank.keys[t][0] for t in range(len(bank.keys))])
        uniq = sorted(set(eidx.tolist()))
        E = np.stack([S[:, eidx == u].max(axis=1) for u in uniq], axis=1)          # n x entries
        # colour-variable legend items ('by colour'): a one-colour shape must use a legend-palette
        # colour, and a symbol whose colour is the exact colour of a fixed-colour legend symbol of
        # similar shape belongs to that symbol rather than to the 'any colour' one
        var_cols = [u for u in range(len(uniq)) if ent[uniq[u]].color_variable]
        if var_cols:
            fixed = [t for t in range(len(bank.keys)) if not cvar[t]]
            pal = {u: [c for v in ent[uniq[u]].variants for c, _ in v.colors] for u in var_cols}
            for i, s in enumerate(syms):
                single = s.attrs.get("n_styles", 2) <= 1
                main = s.desc.colors[0][0] if s.desc.colors else None
                excl = False
                if fixed and main and math.hypot(*hex_lab(main)[1:]) > 25:      # chromatic colour only
                    excl = float(np.max(np.where(SH[i, fixed] >= 0.6, CO[i, fixed], 0))) >= 0.9
                for u in var_cols:
                    if single and (not main or max((color_sim(main, c, 6, 30) for c in pal[u]), default=0) < 0.85):
                        E[i, u] *= 0.7
                    if excl:
                        E[i, u] *= 0.75
        order = np.argsort(-E, axis=1)
        for i, s in enumerate(syms):
            b = order[i, 0]
            s.entry = uniq[b]
            s.score = float(E[i, b])
            if E.shape[1] > 1:
                b2 = order[i, 1]
                s.second = (uniq[b2], float(E[i, b2]))
            tm = np.where(eidx == uniq[b])[0]
            tb = tm[int(np.argmax(S[i, tm]))]
            s.variant = int(bank.keys[tb][1])
            s.shape_s, s.color_s = float(SH[i, tb]), float(CO[i, tb])
        # guard rails against line-work fragments and single-colour outlines posing as symbols
        for i, s in enumerate(syms):
            e = ent.get(s.entry)
            if e is None:
                continue
            if s.attrs.get("n_styles", 2) <= 1 and not any(it.has_fill for it in s.items) and s.score < STRONG:
                s.score = min(s.score, ACCEPT - 0.01)       # weak evidence: plain one-colour line work
                s.qc.append("single-colour outline shape with a weak match")
            if s.attrs.get("line_frag") and (e.color_variable or s.score < 0.85):
                s.score = min(s.score, ACCEPT - 0.01)
                s.qc.append("looks like a fragment of line work")
        _layer_consistency(syms, notes)
        log(f"  symbols: map/legend size ratio {k:.2f}; "
            f"{sum(1 for s in syms if s.score >= ACCEPT):,} of {len(syms):,} candidates match a legend symbol")
    else:
        k = 1.0

    # ------------------------------------------------------------ style groups -> legend ------
    line_entries = [e for e in ent.values() if e.geom == LINE]
    poly_entries = [e for e in ent.values() if e.geom == POLYGON]
    # legend made of area swatches only (e.g. CourseVision property maps): the map is an area
    # coverage - fills are never turned into points or centre-lines, outline strokes are not features
    area_only = bool(poly_entries) and not line_entries and not pt_entries
    if area_only:
        notes.append("legend shows areas only -> filled areas are written as polygons (never as points or "
                     "centre-lines); outline strokes around areas are not written as lines")
    ginfo: Dict[int, dict] = {}
    for g in groups:
        bl = max(((line_score(g, e), e.idx) for e in line_entries), default=(0.0, 0))
        bp = max(((poly_score(g, e), e.idx) for e in poly_entries), default=(0.0, 0))
        bo = max(((poly_score(g, e, outline_only=True), e.idx) for e in poly_entries
                  if (e.kind in ("outline area", "hatched area") or not g.fill)), default=(0.0, 0))
        ginfo[g.gid] = dict(line=bl, poly=bp, outline=bo)

    # unmatched symbols whose style is a legend line/area style go back to line/area processing
    used_items: set = set()
    pts: List[SymbolCand] = []
    rest: List[SymbolCand] = []
    for s in syms:
        if s.entry and s.score >= ACCEPT:
            pts.append(s)
            continue
        gids = {it.tag for it in s.items}
        # every part is drawn in a legend line/area style -> it is a small area / line piece
        if all(max(ginfo[g]["line"][0], ginfo[g]["poly"][0], ginfo[g]["outline"][0]) >= ACCEPT for g in gids):
            continue
        if not pt_entries:
            # no point symbols in the legend: a small area of a legend colour (bunker, tee) is an area,
            # and so is a plain one-colour fill - only multi-part symbols can be unknown points
            if any(max(ginfo[g]["poly"][0], ginfo[g]["outline"][0]) >= ACCEPT for g in gids):
                continue
            if s.attrs.get("n_styles", 2) <= 1 and all(it.has_fill for it in s.items):
                continue
        rest.append(s)
    unknown_pts = _repeated_symbols(rest, min_rep, groups)
    for s in pts + unknown_pts:
        for it in s.items:
            used_items.add(it.idx)
    rebuild_lines(groups, used_items)

    # ------------------------------------------------------------ emit point features ---------
    for s in pts:
        e = ent[s.entry]
        f = _point_feature(s, e, k)
        feats.append(f)
    for s in unknown_pts:
        f = _point_feature(s, None, k)
        feats.append(f)

    # ------------------------------------------------------------ lines & polygons ------------
    all_fill_polys: List[Tuple[Polygon, StyleGroup]] = []
    for g in groups:
        for poly, thin, its in g.areas:
            if its and all(it.idx in used_items for it in its):
                continue
            all_fill_polys.append((poly, g))
    redundant = 0
    knockouts = 0
    poly_tree = shapely.STRtree([p.boundary for p, _ in all_fill_polys]) if all_fill_polys else None
    for g in groups:
        gi = ginfo[g.gid]
        lscore, lidx = gi["line"]
        pscore, pidx = gi["poly"]
        oscore, oidx = gi["outline"]
        if (not g.fill or is_near_white(g.fill, 18)) and (not g.stroke or is_near_white(g.stroke, 18)) \
                and max(lscore, pscore, oscore) < ACCEPT:
            knockouts += len(g.items)           # paper-coloured masks/knock-outs, not map features
            continue
        if (not g.fill or g.fill_op < 0.02) and (not g.stroke or g.stroke_op < 0.02):
            knockouts += len(g.items)           # fully transparent: nothing visible on the map
            continue
        areas = [(p, thin, its) for p, thin, its in g.areas if not (its and all(it.idx in used_items for it in its))]
        lines = list(g.lines)
        if areas and pscore >= ACCEPT and any(p.src == "fill" for p in g.pieces):
            lines = stroke_lines(g, used_items)        # fills are output as polygons, not centre-lines
        elif area_only and any(p.src == "fill" for p in g.pieces):
            lines = stroke_lines(g, used_items)        # no line legend: a fill is never a centre-line
        cad = g.layer
        sid = style_id(g.fill, g.stroke, round(g.line_width, 1), g.is_dashed, g.layer)
        base = dict(stroke=g.stroke or "", fill=g.fill or "", line_w=round(g.line_width, 2), dashed=g.is_dashed,
                    opacity=round(g.fill_op if g.fill else g.stroke_op, 2), cad_layer=cad, style_id=sid,
                    src_gid=g.gid)
        # ---- filled areas
        if areas:
            if pscore >= ACCEPT:
                e = ent[pidx]
                for p, thin, its in areas:
                    feats.append(_feat(p, POLYGON, e, pscore, 0.95 if not thin else 0.8, base, len(its),
                                       ["thin fill - could be a line"] if thin else []))
                    feats[-1].z = _zof(its)
            elif lscore >= ACCEPT and all(thin for _, thin, _ in areas):
                pass                                    # represented by its centre-lines below
            else:
                thick = [(p, its) for p, thin, its in areas if not thin]
                thin_only = [(p, its) for p, thin, its in areas if thin]
                for p, its in thick:
                    feats.append(_unknown(p, POLYGON, 0.9, base, len(its), cad_names, style_names,
                                          _guess(pscore, pidx, ent)))
                    feats[-1].z = _zof(its)
                if not g.pieces or area_only:           # thin fills without line work -> polygons
                    for p, its in thin_only:
                        feats.append(_unknown(p, POLYGON, 0.6, base, len(its), cad_names, style_names,
                                              _guess(pscore, pidx, ent), ["thin fill - could be a line"]))
                        feats[-1].z = _zof(its)
        if not lines:
            continue
        # drop strokes that only redraw the outline of a filled area
        if poly_tree is not None and not g.fill:
            kept = []
            for ln in lines:
                if _is_outline(ln, g, poly_tree, all_fill_polys, any_color=area_only):
                    redundant += 1
                else:
                    kept.append(ln)
            lines = kept
        if not lines:
            continue
        tol = max(g.gap_tol, 1.0)
        if lscore >= ACCEPT and lscore >= max(pscore, oscore) - 0.02:
            e = ent[lidx]
            feats += _line_features(lines, e, lscore, base, tol, g)
        elif max(pscore, oscore) >= ACCEPT:
            e = ent[pidx] if pscore >= oscore else ent[oidx]
            sc = max(pscore, oscore)
            closed = [ln for ln in lines if ln.is_closed and Polygon(ln.coords).area > 4 * tol * tol]
            faces, left, ratio = polygonize_network([ln for ln in lines if ln not in closed], tol)
            for ln in closed:
                feats.append(_feat(_valid(Polygon(ln.coords)), POLYGON, e, sc, 0.8, base, 1, ["polygon from outline"]))
            for p in faces:
                feats.append(_feat(p, POLYGON, e, sc, 0.7, base, 1, ["polygon closed from boundary network"]))
            for ln in left:
                if not g.fill and e.fill and not is_near_white(e.fill) and ln.length < 25 * tol:
                    redundant += 1               # stray piece of an outline drawn around a filled area
                    continue
                feats.append(_feat(ln, LINE, e, sc, 0.45, base, 1, ["boundary of an area that does not close"]))
        else:
            guess = _guess(max(lscore, pscore, oscore), lidx if lscore >= max(pscore, oscore) else
                           (pidx if pscore >= oscore else oidx), ent)
            for ln in lines:
                area = Polygon(ln.coords).area if ln.is_closed and len(ln.coords) >= 4 else 0.0
                if ln.is_closed and area > max(25 * g.line_width ** 2, 6 * tol * tol):
                    feats.append(_unknown(_valid(Polygon(ln.coords)), POLYGON, 0.65, base, 1, cad_names, style_names,
                                          guess, ["closed outline without fill -> polygon"]))
                else:
                    feats.append(_unknown(ln, LINE, 0.85 if ln.length > 3 * tol else 0.55, base, 1, cad_names,
                                          style_names, guess))
    # ------------------------------------------------------------ hidden by areas painted on top --
    gz = {g.gid: float(max((it.seq for it in g.items if it.idx not in used_items), default=-1)) for g in groups}
    for f in feats:
        if f.gtype == LINE and f.src_gid in gz:
            f.z = gz[f.src_gid]
    feats, hidden = _drop_hidden(feats)
    if hidden:
        notes.append(f"{hidden} line/point feature(s) dropped: completely covered by areas painted on top "
                     f"of them (not visible on the map)")
    # ------------------------------------------------------------ ambiguity / labels / stats ---
    _ambiguity(feats, ent)
    _attach_labels(feats, text, marker_size)
    for f in feats:
        f.status = AMBIGUOUS if f.status == AMBIGUOUS else _status(f.conf_name, f.conf_geom, f.entry > 0)
        if f.status != KNOWN or f.confidence < STRONG:
            f.review = True
        if f.status in (UNKNOWN, UNKNOWN_NAME) and not f.review_why:
            f.review_why.append("not identified in the legend")
    stats = _entry_stats(feats, entries)
    if hidden:
        log(f"  {hidden} hidden line/point feature(s) dropped (covered by areas painted on top)")
    log(f"  features: {len(feats):,} ({sum(1 for f in feats if f.entry > 0):,} matched to the legend, "
        f"{sum(1 for f in feats if f.entry < 0):,} named from the style table, "
        f"{sum(1 for f in feats if not f.entry):,} unknown); {redundant} duplicate outline strokes removed, "
        f"{knockouts} white mask objects ignored")
    gl = []
    for g in groups:
        gi = ginfo[g.gid]
        gl.append(dict(gid=g.gid, style=g.desc(), n=len(g.items), lines=len(g.lines), areas=len(g.areas),
                       line_match=gi["line"], poly_match=gi["poly"]))
    res = MatchResult(feats, stats, gl, redundant, notes, k)
    res.knockouts = knockouts
    return res


def _drop_hidden(feats: List[Feature]) -> Tuple[List[Feature], int]:
    """Lines / point symbols painted *before* opaque areas that cover them are invisible on the map
    (construction lines, hole lines, hidden layers) - they are not map features."""
    polys = [f for f in feats if f.gtype == POLYGON and f.z >= 0 and f.opacity >= 0.95]
    if not polys:
        return feats, 0
    tree = shapely.STRtree([p.geom for p in polys])
    zs = np.array([p.z for p in polys])
    out, hidden = [], 0
    for f in feats:
        if f.gtype == POLYGON or f.z < 0:
            out.append(f)
            continue
        cand = [int(i) for i in tree.query(f.geom, predicate="intersects") if zs[int(i)] > f.z]
        if not cand:
            out.append(f)
            continue
        try:
            if f.gtype == POINT:
                covered = any(polys[i].geom.covers(f.geom) for i in cand)
            else:
                U = shapely.union_all([polys[i].geom for i in cand])
                covered = f.geom.difference(U).length <= 0.05 * max(f.geom.length, 1e-9)
        except Exception:
            covered = False
        if covered:
            hidden += 1
        else:
            out.append(f)
    return out, hidden


def _zof(its) -> float:
    """Painting order of a filled area = last PDF paint operation that drew it."""
    return float(max((it.seq for it in its), default=-1))


def _valid(p):
    if p.is_valid:
        return p
    from shapely.validation import make_valid
    v = make_valid(p)
    polys = list(iter_polygons(v))
    return max(polys, key=lambda q: q.area) if polys else p


def _guess(score: float, idx: int, ent: Dict[int, LegendEntry]) -> str:
    if idx and score >= 0.35 and idx in ent:
        return f"{ent[idx].label} ({score:.2f})"
    return ""


def _feat(geom, gtype: str, e: LegendEntry, score: float, cgeom: float, base: dict, n: int,
          why: Optional[List[str]] = None) -> Feature:
    f = Feature(geom, gtype, e.layer, e.label, e.label, e.category or f"{e.geom} ({e.kind})", e.idx, KNOWN,
                score * e.label_conf,
                cgeom * (0.6 + 0.4 * e.geom_conf) if gtype == e.geom else cgeom * 0.75, n_objects=n, **base)
    f.review_why = list(why or [])
    if gtype != e.geom:
        f.review_why.append(f"legend shows a {e.geom.lower()} symbol, map draws a {gtype.lower()}")
    if score < STRONG:
        f.review_why.append(f"legend match {score:.2f}")
    return f


def _unknown(geom, gtype: str, cgeom: float, base: dict, n: int, cad_names: bool, style_names: Dict[str, str],
             guess: str = "", why: Optional[List[str]] = None) -> Feature:
    sid = base.get("style_id", "")
    if sid in style_names:
        nm = style_names[sid]
        f = Feature(geom, gtype, clean_layer_name(nm), nm, "", "user style name", 0, KNOWN, 0.9, cgeom,
                    n_objects=n, **base)
        f.entry = -1
        f.review_why = ["named from the user style-name table"]
        return f
    layer = f"Unknown_{gtype}"
    if cad_names and base.get("cad_layer"):
        layer = "CAD_" + clean_layer_name(base["cad_layer"])
    f = Feature(geom, gtype, layer, "Unknown", "", "Unknown", 0, UNKNOWN_NAME, 0.0, cgeom, n_objects=n, **base)
    f.best_guess = guess
    f.review_why = list(why or [])
    if guess:
        f.review_why.append(f"closest legend item: {guess}")
    return f


def _point_feature(s: SymbolCand, e: Optional[LegendEntry], k: float) -> Feature:
    d = s.desc
    main = d.colors[0][0] if d and d.colors else ""
    nonblack = [c for c, w in (d.colors if d else []) if not (c.startswith("#0") and c[3] in "0123" and c[5] in "0123")]
    base = dict(stroke="", fill=main, line_w=0.0, dashed=False, opacity=1.0, shape=d.shape if d else "",
                size=round(s.size, 2), cad_layer=s.layer)
    if e is not None:
        sid = style_id("P", e.idx, s.variant)
        f = Feature(Point(s.center), POINT, e.layer, e.label, e.label, e.category or f"{e.geom} ({e.kind})", e.idx, KNOWN,
                    s.score * e.label_conf, 0.92 * (0.6 + 0.4 * e.geom_conf), style_id=sid, n_objects=len(s.items),
                    **base)
        if e.color_variable:
            f.sym_color = color_name(nonblack[0] if nonblack else main)
        if s.score < STRONG:
            f.review_why.append(f"symbol match {s.score:.2f} (shape {s.shape_s:.2f}, colour {s.color_s:.2f})")
        if s.second[0] and s.second[1] > s.score - 0.05:
            f.review_why.append(f"similar to legend item {s.second[0]} ({s.second[1]:.2f})")
    else:
        sid = style_id("U", s.cluster)
        f = Feature(Point(s.center), POINT, "Unknown_Point", "Unknown", "", "Unknown", 0, UNKNOWN_NAME, 0.0,
                    0.8 if len(s.items) > 1 else 0.6, style_id=sid, n_objects=len(s.items), **base)
        f.sym_color = color_name(nonblack[0] if nonblack else main)
        f.review_why.append("repeated symbol not found in the legend")
        if s.entry and s.score >= 0.35:
            f.best_guess = f"legend item {s.entry} ({s.score:.2f})"
    f.review_why += s.qc
    f.z = float(max((it.seq for it in s.items), default=-1))
    return f


def _line_features(lines: List[LineString], e: LegendEntry, score: float, base: dict, tol: float,
                   g: StyleGroup) -> List[Feature]:
    out = []
    closed_n = sum(1 for ln in lines if ln.is_closed)
    faces, left, ratio = ([], lines, 0.0)
    if len(lines) >= 2 or closed_n:
        faces, left, ratio = polygonize_network(lines, tol)
    if faces and ratio >= 0.7:
        for p in faces:
            out.append(_feat(p, POLYGON, e, score, 0.75, base, 1,
                             [f"line symbol forms closed areas ({ratio:.0%} of its length) -> polygon"]))
        for ln in left:
            out.append(_feat(ln, LINE, e, score, 0.7, base, 1, ["open part of an area boundary network"]))
        return out
    for ln in lines:
        why = []
        cg = 0.92
        if ln.is_closed:
            why.append("closed line kept as line (legend shows a line)")
            cg = 0.7
        if ln.length < 2 * tol:
            why.append("very short line")
            cg = 0.5
        out.append(_feat(ln, LINE, e, score, cg, base, 1, why))
    return out


def _is_outline(ln: LineString, g: StyleGroup, tree, polys, any_color: bool = False) -> bool:
    """True when >= 90 % of the line runs along the boundary of filled areas of a similar colour
    (any colour when the legend has areas only: an outline is cartography, not a feature)."""
    buf = max(1.0, 2.5 * g.width)
    cand = tree.query(ln, predicate="dwithin", distance=buf)
    if not len(cand):
        return False
    col = g.stroke
    similar = [polys[int(i)][0].boundary for i in cand
               if any_color or color_sim(col, polys[int(i)][1].stroke) > 0.5
               or color_sim(col, polys[int(i)][1].fill) > 0.5 or polys[int(i)][1].gid == g.gid]
    if not similar:
        return False
    n = int(min(200, max(8, ln.length / 1.0)))
    pts = shapely.line_interpolate_point(ln, np.linspace(0, ln.length, n))
    try:
        d = shapely.distance(pts[:, None], np.array(similar, dtype=object)[None, :]).min(axis=1)
    except Exception:
        return False
    return float(np.mean(d <= buf)) >= 0.9


def _repeated_symbols(cands: List[SymbolCand], min_rep: int, groups: List[StyleGroup]) -> List[SymbolCand]:
    """Unknown point symbols = compact multi-part (or filled) shapes stamped several times."""
    pool = []
    for s in cands:
        multi = len({(it.fill, it.stroke) for it in s.items}) >= 2 or len(s.items) >= 2
        filled = any(it.has_fill for it in s.items)
        if not (multi or filled) or s.desc is None or s.desc.ink < 0.02:
            continue
        pool.append(s)
    protos: List[SymbolCand] = []
    members: Dict[int, List[SymbolCand]] = defaultdict(list)
    P = None
    for s in pool:
        best, bs = -1, 0.0
        if protos:
            m = s.desc.mask.reshape(-1)
            inter = P @ m
            dice = 2 * inter / np.maximum((P ** 2).sum(axis=1) + (m ** 2).sum(), 1e-6)
            for j in np.argsort(-dice)[:5]:
                if dice[j] < 0.8:
                    break
                p = protos[j]
                if not (0.8 <= s.size / max(p.size, 1e-6) <= 1.25):
                    continue
                cs = sym.colors_similarity(s.desc.colors, p.desc.colors)
                if cs >= 0.75 and dice[j] > bs:
                    best, bs = j, float(dice[j])
        if best < 0:
            protos.append(s)
            row = s.desc.mask.reshape(1, -1).astype(np.float32)
            P = row if P is None else np.vstack([P, row])
            best = len(protos) - 1
        s.cluster = best
        members[best].append(s)
    out = []
    for j, ms in members.items():
        if len(ms) >= min_rep:
            out += ms
    return out


def _layer_consistency(syms: List[SymbolCand], notes: List[str]):
    """CAD layers are consistent: a symbol in a layer full of entry X that only narrowly prefers
    entry Y is most likely X as well."""
    by = defaultdict(list)
    for s in syms:
        if s.layer:
            by[s.layer].append(s)
    for lay, ss in by.items():
        acc = [s.entry for s in ss if s.score >= STRONG]
        if len(acc) < 5:
            continue
        cnt = Counter(acc)
        top, n = cnt.most_common(1)[0]
        if n / len(acc) < 0.85 or len(cnt) > 1 and cnt.most_common(2)[1][1] / len(acc) > 0.1:
            continue
        fixed = 0
        for s in ss:
            if s.entry != top and s.second[0] == top and s.second[1] >= s.score - 0.06 and s.second[1] >= 0.5:
                s.entry, s.score = top, s.second[1]
                s.qc.append(f"assigned by CAD-layer consistency ('{lay}')")
                fixed += 1
        if fixed:
            notes.append(f"{fixed} symbol(s) in CAD layer '{lay}' re-assigned by layer consistency")


def _ambiguity(feats: List[Feature], ent: Dict[int, LegendEntry]):
    for f in feats:
        if f.entry > 0 and f.entry in ent and ent[f.entry].ambiguous_with:
            e = ent[f.entry]
            group = sorted([e.idx] + e.ambiguous_with)
            labels = [ent[i].label for i in group if i in ent]
            f.layer = "_or_".join(ent[i].layer for i in group if i in ent)[:60]
            f.name = " / ".join(labels)
            f.status = AMBIGUOUS
            f.review_why.append("legend items with identical symbols: " + " | ".join(labels))


def _attach_labels(feats: List[Feature], text: List[TextLine], msize: float):
    tl = [t for t in text if t.text and len(t.text) <= 24]
    if not tl:
        return
    pts = [f for f in feats if f.gtype == POINT]
    if pts:
        centres = shapely.points([rect_center(t.rect) for t in tl])
        tree = shapely.STRtree(centres)
        r = max(2.5 * msize, 6.0)
        for f in pts:
            idx = tree.query(f.geom, predicate="dwithin", distance=r)
            if len(idx):
                j = min(idx, key=lambda i: f.geom.distance(centres[int(i)]))
                f.label = tl[int(j)].text
    polys = [f for f in feats if f.gtype == POLYGON]
    if polys:
        ptree = shapely.STRtree([f.geom for f in polys])
        for t in tl:
            c = Point(rect_center(t.rect))
            for i in ptree.query(c, predicate="within"):
                f = polys[int(i)]
                if not f.label or len(t.text) > len(f.label):
                    f.label = t.text


def _entry_stats(feats: List[Feature], entries: List[LegendEntry]) -> Dict[int, dict]:
    st: Dict[int, dict] = {e.idx: dict(Point=0, Line=0, Polygon=0, review=0, conf=[]) for e in entries}
    amb = {e.idx: e.ambiguous_with for e in entries}
    for f in feats:
        if f.entry > 0 and f.entry in st:
            targets = [f.entry] + (amb.get(f.entry, []) if f.status == AMBIGUOUS else [])
            for t in targets:
                if t not in st:
                    continue
                d = st[t]
                d[f.gtype] += 1
                d["review"] += 1 if f.review else 0
                d["conf"].append(f.confidence)
    for d in st.values():
        c = d.pop("conf")
        d["mean_conf"] = round(float(np.mean(c)), 2) if c else 0.0
    return st
