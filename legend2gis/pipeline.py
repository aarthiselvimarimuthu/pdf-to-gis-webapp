"""Orchestrates the 12-step workflow for one PDF page."""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from . import __version__
from . import document, georef, layout, legend, matching, topology, vector
from .common import LINE, POINT, POLYGON, LogFn, ProgressFn, noop_log, noop_progress, rect_size


@dataclass
class Options:
    page: Optional[int] = None              # 1-based; None = auto (best map page)
    all_pages: bool = False
    formats: List[str] = field(default_factory=lambda: ["GPKG"])
    gcp: Optional[str] = None
    epsg: Optional[int] = None
    gcp_space: str = "auto"
    ocr: str = "auto"                        # auto | off | force
    cad_names: bool = False                  # name unmatched features after PDF CAD layers (OCG)
    style_names: Optional[str] = None        # CSV style_id,name
    legend_overrides: Optional[Dict] = None  # {idx: {"geom": .., "label": .., "skip": ..}}
    min_repeat: int = 3
    preview: bool = True
    raster_dpi: int = 200
    # GIS topology (see topology.py) - tolerances in PDF points (1 pt = 0.353 mm on the sheet)
    topology: bool = True
    gaps: str = "fill"                       # fill | slivers | off
    gap_width: float = 2.0
    min_area: float = 1.0
    line_snap: float = 1.0
    container_layers: List[str] = field(default_factory=list)
    smooth: float = 0.6                      # pt, 0 = off (shared edges smoothed once - topology kept)
    smooth_lines: bool = False               # also smooth vector lines (raster-traced lines always)
    warp: str = "auto"                       # GCP correction: auto | affine | poly2 | tps

    def topo_options(self) -> "topology.TopoOptions":
        return topology.TopoOptions(enabled=self.topology, gap_width=self.gap_width, min_area=self.min_area,
                                    gaps=self.gaps, line_snap=self.line_snap,
                                    container_layers=list(self.container_layers),
                                    smooth=max(0.0, self.smooth), smooth_lines=self.smooth_lines)


@dataclass
class PageResult:
    page: int
    pd: object
    lay: object
    entries: List
    match: object
    T: object
    geo: object
    kind: str
    timings: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    topo: object = None                     # topology.TopoReport (cleaning)
    topo_check: object = None               # topology.TopoCheck (final check of the written layers)


@dataclass
class RunResult:
    pdf: str
    out_dir: str
    summaries: List
    map_pages: List[int]
    pages: List[PageResult]
    files: List[str] = field(default_factory=list)
    validation: Dict = field(default_factory=dict)
    report_html: str = ""
    report_json: str = ""
    started: str = ""
    seconds: float = 0.0


class Cancelled(Exception):
    pass


def load_style_names(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    import csv
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            k = {(a or "").strip().lower(): (b or "").strip() for a, b in r.items()}
            sid, nm = k.get("style_id", ""), k.get("name", "")
            if sid and nm:
                out[sid] = nm
    return out


def analyse_page(doc, path: str, pno: int, opts: Options, log: LogFn, progress: ProgressFn,
                 cancel: Optional[Callable[[], bool]] = None) -> PageResult:
    """Steps 2-6 (+ georeferencing): everything up to the legend interpretation."""
    t = {}
    t0 = time.time()
    progress("Reading PDF page", 0.05)
    pd = document.load_page(doc, path, pno, opts.ocr, log, cancel)
    t["read+text"] = time.time() - t0
    if cancel and cancel():
        raise Cancelled()
    progress("Finding legend and map", 0.25)
    t1 = time.time()
    lay = layout.detect_legend(pd, log)
    vps = [v for v in georef.parse_viewports(doc, pd.page) if v.kind in ("RL", "GEO")]
    vp_rect = None
    if vps:
        import pymupdf as fitz
        v = sorted(vps, key=lambda v: (v.bbox_user[2] - v.bbox_user[0]) * (v.bbox_user[3] - v.bbox_user[1]))[0]
        r = fitz.Rect(*v.bbox_user) * georef.page_matrix(pd.page)
        if r.width * r.height > 0.1 * pd.width * pd.height:
            vp_rect = (r.x0, r.y0, r.x1, r.y1)
    lay = layout.detect_layout(pd, lay, vp_rect, log)
    progress("Reading legend symbols", 0.35)
    entries = legend.build_entries(lay, log)
    _apply_overrides(entries, opts.legend_overrides)
    t["layout+legend"] = time.time() - t1
    return PageResult(pno + 1, pd, lay, entries, None, None, None, pd.kind, t)


def _apply_overrides(entries, ov: Optional[Dict]):
    if not ov:
        return
    for e in entries:
        o = ov.get(e.idx) or ov.get(str(e.idx))
        if not o:
            continue
        if o.get("skip"):
            e.skip = True
        g = o.get("geom")
        if g in (POINT, LINE, POLYGON) and g != e.geom:
            e.notes.append(f"geometry set to {g} by the user (detected {e.geom or '?'})")
            e.geom, e.geom_conf = g, 1.0
            if g == LINE and not e.line_color:
                e.line_color = e.display_color
            if g == POLYGON and not e.fill and not e.stroke:
                e.fill = e.display_color
        lab = o.get("label")
        if lab and lab.strip() and lab.strip() != e.label:
            from .common import clean_layer_name
            e.label = lab.strip()
            e.layer = clean_layer_name(e.label)
            e.label_conf = 1.0
            e.notes.append("label edited by the user")


def extract_page(pr: PageResult, opts: Options, log: LogFn, progress: ProgressFn,
                 cancel: Optional[Callable[[], bool]] = None) -> PageResult:
    """Steps 7-9 + coordinate transform."""
    pd, lay, entries = pr.pd, pr.lay, pr.entries
    t0 = time.time()
    map_items = [it for it in pd.items if it.role == "map"]
    use_layers = bool(pd.ocgs) and len({it.layer for it in map_items}) > 1
    pts = [e for e in entries if e.geom == POINT and e.variants]
    marker_hint = float(np.median([e.size for e in pts])) if pts else 0.0
    lw = [e.line_width for e in entries if e.geom == LINE and e.line_width > 0]
    lw_hint = float(np.median(lw)) if lw else 0.8
    style_names = load_style_names(opts.style_names)
    if pd.kind == "raster" or (len(map_items) < 50 and pd.images and
                               max((r[2] - r[0]) * (r[3] - r[1]) for r in pd.images) > 0.3 * pd.width * pd.height):
        from . import raster
        progress("Raster map: colour segmentation", 0.45)
        pr.kind = "raster"
        res = raster.extract_raster(pd, lay, entries, opts, log, cancel)
        pr.match = res
        if not entries and getattr(res, "entries", None):
            pr.entries = res.entries
    else:
        progress("Extracting vector geometry", 0.45)
        groups, syms, msize, _ = vector.extract(map_items, marker_hint, lw_hint, use_layers, log)
        if cancel and cancel():
            raise Cancelled()
        progress("Matching features to the legend", 0.65)
        pr.match = matching.match_all(entries, groups, syms, pd.text, msize,
                                      dict(cad_names=opts.cad_names, style_names=style_names,
                                           min_repeat=opts.min_repeat), log)
        pr.kind = "vector"
    pr.timings["extract+match"] = time.time() - t0
    # ---- GIS topology: no overlaps, no gaps, noded lines -------------------------------------------
    t1 = time.time()
    progress("Cleaning topology", 0.75)
    feats, pr.topo = topology.clean_features(pr.match.features, opts.topo_options(), log)
    pr.match.features = feats
    if pr.topo.enabled:
        polys = [f for f in feats if f.gtype == POLYGON]
        for f in polys:
            f.label = ""
        matching._attach_labels(polys, pd.text, 0.0)          # labels again: areas were cut / split
        pr.match.entry_stats = matching._entry_stats(feats, pr.entries)
    pr.timings["topology"] = time.time() - t1
    progress("Georeferencing", 0.8)
    feats = pr.match.features
    hint = lay.map_region
    T, geo = georef.build_transform(pd, hint, opts.gcp, opts.epsg, opts.gcp_space, log, warp=opts.warp)
    pr.T, pr.geo = T, geo
    return pr


def analyse(pdf_path: str, opts: Options, log: LogFn = noop_log, progress: ProgressFn = noop_progress,
            cancel=None):
    """Steps 1-6 only (used by the GUI 'Analyse' button to show the legend before extracting)."""
    log(f"PDF: {pdf_path}")
    doc, summaries = document.analyze_document(pdf_path, log)
    map_pages = document.pick_map_pages(summaries)
    pages = _pages_to_run(opts, summaries, map_pages)
    results = [analyse_page(doc, pdf_path, p - 1, opts, log, progress, cancel) for p in pages]
    return doc, summaries, map_pages, results


def _pages_to_run(opts: Options, summaries, map_pages) -> List[int]:
    if opts.page:
        if not 1 <= opts.page <= len(summaries):
            raise ValueError(f"page {opts.page} requested - the PDF has {len(summaries)} page(s)")
        return [opts.page]
    if opts.all_pages:
        return map_pages
    return map_pages[:1]


def run(pdf_path: str, out_dir: str, opts: Options, log: LogFn = noop_log, progress: ProgressFn = noop_progress,
        cancel: Optional[Callable[[], bool]] = None, analysed=None) -> RunResult:
    """Full workflow: analyse -> extract -> georeference -> export -> validate -> report."""
    from . import export as ex
    from . import report as rp
    t0 = time.time()
    started = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    os.makedirs(out_dir, exist_ok=True)
    if analysed is None:
        doc, summaries, map_pages, page_results = analyse(pdf_path, opts, log, progress, cancel)
    else:
        doc, summaries, map_pages, page_results = analysed
        for pr in page_results:
            _apply_overrides(pr.entries, opts.legend_overrides)
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base)[:60] or "map"
    run_res = RunResult(pdf_path, out_dir, summaries, map_pages, [], started=started)
    all_layers = []
    method = "vector"
    for pr in page_results:
        if cancel and cancel():
            raise Cancelled()
        try:
            extract_page(pr, opts, log, progress, cancel)
        except Cancelled:
            raise
        except Exception as exc:          # keep going with other pages, report the failure
            pr.errors.append(f"extraction failed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())
            continue
        progress("Building GIS layers", 0.86)
        method = "raster-cv" if pr.kind == "raster" else "vector"
        sfx = f"_p{pr.page}" if len(page_results) > 1 else ""
        layers, stats = ex.build_layers(pr.match.features, pr.T, pr.geo, pr.entries, os.path.basename(pdf_path),
                                        pr.page, method, log)
        for l in layers:
            l.name = l.name + sfx
        if pr.topo is not None and pr.topo.enabled:
            progress("Checking topology", 0.88)
            snap_out = opts.line_snap * topology.scale_pt_to_output(pr.T)
            cont = {c + x + sfx for c in pr.topo.container_layers for x in ("", "_" + POLYGON)}
            cont_names = [l.name for l in layers if l.name in cont]
            pr.topo_check = topology.check_layers(layers, snap_out, cont_names)
            poly_err = sum(r["errors"] for r in pr.topo_check.rules if r["rule"].startswith("Polygon"))
            if poly_err:
                log(f"  topology check: {poly_err} polygon error(s) after the coordinate transform - repairing")
                try:
                    topology.repair_output_layers(layers, topology.scale_pt_to_output(pr.T), opts.topo_options(),
                                                  cont_names, log)
                    pr.topo.notes.append(f"{poly_err} polygon topology error(s) found after the coordinate "
                                         f"transform were repaired in output coordinates")
                except Exception as exc:
                    pr.topo.notes.append(f"output-space topology repair failed: {exc}")
                pr.topo_check = topology.check_layers(layers, snap_out, cont_names)
            n = pr.topo_check.total_errors
            log(f"  topology check: {n} error(s) in the output layers")
            if n:
                pr.warnings.append(f"topology check found {n} error(s) - see the Topology_Errors layer")
                gdf = topology.errors_layer(pr.topo_check, layers[0].gdf.crs if layers else None)
                if gdf is not None:
                    layers.append(ex.OutLayer("Topology_Errors" + sfx, POINT, gdf, 0, "#ff0000"))
        pr.warnings += pr.geo.warnings
        all_layers.append((pr, layers, stats))
        run_res.pages.append(pr)
    if not run_res.pages:
        raise RuntimeError("no page could be processed - see the log")
    progress("Writing output files", 0.9)
    layers = [l for _, ls, _ in all_layers for l in ls]
    geo_ok = all(pr.geo.status == "GEOREFERENCED" for pr in run_res.pages)
    exp = ex.export(layers, out_dir, base, opts.formats, geo_ok, log)
    stats = {k: sum(s[k] for _, _, s in all_layers) for k in ("invalid_fixed", "dropped_empty", "duplicates")}
    files = list(exp.files)
    # helper outputs: legend interpretation + style groups (for naming unknowns) + preview + report
    leg_path = os.path.join(out_dir, "LEGEND_ENTRIES.json")
    with open(leg_path, "w", encoding="utf-8") as fh:
        json.dump({str(pr.page): [e.to_dict() for e in pr.entries] for pr in run_res.pages}, fh, indent=1)
    files.append(leg_path)
    feats_all = [f for pr in run_res.pages for f in pr.match.features]
    if any(f.entry == 0 for f in feats_all):
        files.append(ex.write_style_table(feats_all, os.path.join(out_dir, "STYLE_GROUPS.csv")))
    progress("Validating and writing report", 0.95)
    previews = {}
    if opts.preview:
        for pr in run_res.pages:
            p = os.path.join(out_dir, f"PREVIEW_page{pr.page}.png")
            try:
                rp.make_preview(pr, p)
                previews[pr.page] = p
                files.append(p)
            except Exception as exc:
                pr.warnings.append(f"preview failed: {exc}")
    val = rp.validate(exp)
    val.update(stats)
    run_res.files = files
    run_res.seconds = time.time() - t0
    data = rp.collect(run_res, exp, val)
    run_res.validation = val
    jp = os.path.join(out_dir, "REPORT.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, default=str)
    hp = rp.write_html(data, os.path.join(out_dir, "REPORT.html"), previews)
    xp = rp.write_xlsx(data, os.path.join(out_dir, "REPORT.xlsx"))
    run_res.report_html, run_res.report_json = hp, jp
    run_res.files += [p for p in (hp, jp, xp) if p]
    progress("Done", 1.0)
    log(f"Done in {time.time() - t0:.1f} s -> {out_dir}")
    return run_res
