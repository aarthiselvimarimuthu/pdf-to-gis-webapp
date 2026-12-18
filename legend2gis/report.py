"""Step 12: validation + extraction report (HTML, JSON, XLSX) and preview image."""
from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from . import __version__
from .common import (AMBIGUOUS, KNOWN, KNOWN_UNCERTAIN_GEOM, LINE, POINT, POLYGON, UNKNOWN, UNKNOWN_NAME, hex_rgb,
                     is_near_white, LogFn, noop_log)


def make_preview(pr, path: str, max_px: int = 1800) -> str:
    """Faded page render with extracted features drawn on top (page coordinates)."""
    from PIL import Image, ImageDraw
    pd = pr.pd
    W, H = pd.width, pd.height
    z = max_px / max(W, H)
    img = pd.render((0, 0, W, H), z)
    im = Image.fromarray(img).convert("RGB")
    im = Image.blend(im, Image.new("RGB", im.size, "white"), 0.72)
    dr = ImageDraw.Draw(im, "RGBA")

    def T(p):
        return (p[0] * z, p[1] * z)
    feats = pr.match.features if pr.match else []
    for f in feats:
        if f.gtype != POLYGON:
            continue
        c = _col(f)
        try:
            dr.polygon([T(p) for p in f.geom.exterior.coords], fill=c + (70,), outline=c + (255,))
        except Exception:
            pass
    for f in feats:
        if f.gtype != LINE:
            continue
        c = _col(f)
        dr.line([T(p) for p in f.geom.coords], fill=c + (255,), width=2)
    r = max(2, int(2.2 * z))
    for f in feats:
        if f.gtype != POINT:
            continue
        c = _col(f)
        x, y = T((f.geom.x, f.geom.y))
        dr.ellipse([x - r, y - r, x + r, y + r], fill=c + (255,), outline=(30, 30, 30, 255) if f.entry else (220, 0, 0, 255))
    lay = pr.lay
    if lay.legend_box:
        b = lay.legend_box
        dr.rectangle([b[0] * z, b[1] * z, b[2] * z, b[3] * z], outline=(0, 120, 255, 255), width=3)
    if lay.map_region:
        b = lay.map_region
        dr.rectangle([b[0] * z, b[1] * z, b[2] * z, b[3] * z], outline=(0, 170, 90, 200), width=2)
    im.save(path)
    return path


def _col(f):
    h = f.fill if (f.fill and not is_near_white(f.fill)) else (f.stroke or "#d03030")
    try:
        c = hex_rgb(h)
    except Exception:
        c = (208, 48, 48)
    if not f.entry:
        # unknown features: keep their own colour but darker so they stand out less than known ones
        c = tuple(int(v * 0.8) for v in c)
    return c


# ---------------------------------------------------------------------------------------------
def collect(run, export_res, val: dict) -> dict:
    """Everything the report needs, as plain data (also written as JSON)."""
    pages = []
    for s in run.summaries:
        pages.append(dict(page=s.number, size=f"{s.width:.0f} x {s.height:.0f} pt", vector_objects=s.n_drawings,
                          images=s.n_images, image_cover=round(s.image_cover, 3), text=s.text_quality, kind=s.kind,
                          map_page=s.number in run.map_pages))
    out = dict(tool=f"Legend2GIS {__version__}", pdf=os.path.basename(run.pdf), pdf_path=run.pdf,
               started=run.started, seconds=round(run.seconds, 1), pages=pages, map_pages=run.map_pages,
               output_dir=run.out_dir, files=[os.path.relpath(f, run.out_dir) for f in run.files],
               formats_skipped=export_res.skipped if export_res else [], page_results=[], validation=val)
    for pr in run.pages:
        m = pr.match
        feats = m.features if m else []
        geo = pr.geo
        ent_rows = []
        for e in pr.entries:
            st = m.entry_stats.get(e.idx, {}) if m else {}
            ent_rows.append(dict(e.to_dict(), points=st.get(POINT, 0), lines=st.get(LINE, 0),
                                 polygons=st.get(POLYGON, 0), review=st.get("review", 0),
                                 mean_conf=st.get("mean_conf", 0.0),
                                 found=bool(st.get(POINT, 0) + st.get(LINE, 0) + st.get(POLYGON, 0))))
        status = Counter(f.status for f in feats)
        review = [f for f in feats if f.review]
        reasons = Counter()
        for f in review:
            for w in (f.review_why or ["low confidence"])[:1]:
                reasons[w.split(" (")[0].split(":")[0][:70]] += 1
        layers = []
        if export_res:
            for ol in export_res.layers:
                g = ol.gdf
                layers.append(dict(layer=ol.name, geometry=ol.gtype, features=len(g),
                                   review=int(g["review"].sum()) if len(g) else 0,
                                   mean_conf=round(float(g["conf"].mean()), 2) if len(g) else 0,
                                   legend_item=ol.legend_idx, color=ol.color))
        lay = pr.lay
        out["page_results"].append(dict(
            page=pr.page, kind=pr.kind, timings={k: round(v, 1) for k, v in pr.timings.items()},
            text_quality=pr.pd.text_quality, ocr=pr.pd.ocr_used, cad_layers=len(pr.pd.ocgs),
            legend=dict(found=lay.legend_found, method=lay.legend_method, confidence=lay.legend_conf,
                        title=lay.legend_title.text if lay.legend_title else "", entries=ent_rows,
                        notes=lay.notes),
            map_region=dict(rect=[round(v, 1) for v in lay.map_region] if lay.map_region else None,
                            method=lay.map_method),
            object_roles=lay.counts,
            features=dict(total=len(feats), by_status=dict(status),
                          by_geometry=dict(Counter(f.gtype for f in feats)),
                          matched=sum(1 for f in feats if f.entry > 0), unknown=sum(1 for f in feats if f.entry == 0),
                          review=len(review), review_reasons=dict(reasons.most_common(12)),
                          redundant_outlines=getattr(m, "redundant_outlines", 0),
                          white_masks=getattr(m, "knockouts", 0)),
            layers=layers,
            georef=dict(status=geo.status, method=geo.method, crs=geo.crs_label, units=geo.units,
                        scale_m_per_pt=geo.scale_m_per_pt, local=geo.local_desc,
                        text_scales=[dict(ratio=s.ratio, text=s.text) for s in geo.text_scales],
                        crs_on_sheet=[dict(epsg=c.epsg, name=c.name, evidence=c.evidence) for c in geo.crs_candidates],
                        gcp=geo.gcp_report, warnings=geo.warnings),
            review_rows=[dict(layer=f.layer, geometry=f.gtype, status=f.status, confidence=f.confidence,
                              reason="; ".join(dict.fromkeys(f.review_why))[:200], best_guess=f.best_guess,
                              x=round(f.geom.centroid.x, 1), y=round(f.geom.centroid.y, 1), cad_layer=f.cad_layer)
                         for f in review[:5000]],
            topology=dict(clean=pr.topo.to_dict() if getattr(pr, "topo", None) is not None else None,
                          check=pr.topo_check.to_dict() if getattr(pr, "topo_check", None) is not None else None),
            warnings=pr.warnings + lay.notes + (m.notes if m else []) +
            (pr.topo.notes if getattr(pr, "topo", None) is not None else []), errors=pr.errors))
    return out


# ---------------------------------------------------------------------------------------------
_CSS = """
:root{--bg:#f5f5f7;--card:#fff;--ink:#1d1d1f;--sub:#6e6e73;--line:#e5e5ea;--accent:#0a66d8;
--ok:#1f8a4c;--warn:#b25e00;--bad:#c62828;--chip:#f0f0f3}
@media (prefers-color-scheme: dark){:root{--bg:#111113;--card:#1c1c1e;--ink:#f2f2f7;--sub:#a1a1a6;
--line:#2c2c2e;--accent:#4c9bff;--chip:#2c2c2e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:28px;line-height:1.15;letter-spacing:-0.02em;margin:0 0 4px}
h2{font-size:19px;letter-spacing:-0.01em;margin:0 0 12px}
.sub{color:var(--sub);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin:16px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.kpi b{display:block;font-size:24px;letter-spacing:-0.02em}.kpi span{color:var(--sub);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--sub);font-weight:600;font-size:12px;position:sticky;top:0;background:var(--card)}
.scroll{max-height:460px;overflow:auto;border-radius:8px}
.sw{display:inline-block;width:14px;height:14px;border-radius:4px;border:1px solid rgba(0,0,0,.2);vertical-align:-2px}
.chip{display:inline-block;padding:2px 8px;border-radius:999px;background:var(--chip);font-size:12px;white-space:nowrap}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
img.prev{width:100%;height:auto;border-radius:10px;border:1px solid var(--line);background:#fff}
ul{margin:6px 0 0 18px;padding:0}code{font-size:12px}
"""


def _e(x) -> str:
    return html.escape(str(x if x is not None else ""))


def _status_chip(s: str) -> str:
    cls = {"GEOREFERENCED": "ok", "SCALED_LOCAL": "warn", "UNREFERENCED": "bad"}.get(s, "")
    return f'<span class="chip {cls}">{_e(s.replace("_", " ").title())}</span>'


def write_html(data: dict, path: str, preview_paths: Dict[int, str]):
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Extraction report - {_e(data['pdf'])}</title><style>{_CSS}</style></head><body><main>"]
    parts.append(f"<h1>Extraction report</h1><div class='sub'>{_e(data['pdf'])} &middot; {_e(data['tool'])} &middot; "
                 f"{_e(data['started'])} &middot; {data['seconds']} s</div>")
    for pr in data["page_results"]:
        f = pr["features"]
        g = pr["georef"]
        known = f["matched"]
        tot = max(f["total"], 1)
        parts.append("<div class='kpis' style='margin-top:20px'>"
                     f"<div class='kpi'><b>{f['total']:,}</b><span>features (page {pr['page']})</span></div>"
                     f"<div class='kpi'><b>{known:,}</b><span>matched to legend ({known / tot:.0%})</span></div>"
                     f"<div class='kpi'><b>{f['unknown']:,}</b><span>unknown (Unknown_* layers)</span></div>"
                     f"<div class='kpi'><b class='{'warn' if f['review'] else 'ok'}'>{f['review']:,}</b><span>flagged for review</span></div>"
                     f"<div class='kpi'><b>{len(pr['layers'])}</b><span>output layers</span></div>"
                     f"<div class='kpi'><b>{_status_chip(g['status'])}</b><span>coordinates</span></div>"
                     + _topo_kpi(pr.get("topology")) + "</div>")
        if pr["page"] in preview_paths and os.path.exists(preview_paths[pr["page"]]):
            with open(preview_paths[pr["page"]], "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode()
            parts.append("<div class='card'><h2>Preview</h2><div class='sub'>Extracted features over the faded PDF page. "
                         "Blue frame = legend, green frame = map region; red-outlined dots = unknown symbols.</div>"
                         f"<img class='prev' alt='preview' src='data:image/png;base64,{b64}'></div>")
        # --- document
        parts.append("<div class='card'><h2>1. PDF analysis</h2><table><tr><th>Page</th><th>Size</th><th>Vector objects</th>"
                     "<th>Images</th><th>Text layer</th><th>Type</th><th>Map page</th></tr>")
        for p in data["pages"]:
            parts.append(f"<tr><td>{p['page']}</td><td>{_e(p['size'])}</td><td>{p['vector_objects']:,}</td>"
                         f"<td>{p['images']} ({p['image_cover']:.0%})</td><td>{_e(p['text'])}</td><td>{_e(p['kind'])}</td>"
                         f"<td>{'yes' if p['map_page'] else ''}</td></tr>")
        parts.append("</table>")
        parts.append(f"<p class='sub'>Processed as: <b>{_e(pr['kind'])}</b>. Text: {_e(pr['text_quality'])}"
                     f"{(' - ' + _e(pr['ocr'])) if pr['ocr'] else ''}. CAD layers (OCG): {pr['cad_layers']}. "
                     f"Map region: {_e(pr['map_region']['method'])}. Object roles: "
                     + ", ".join(f"{_e(k)} {v:,}" for k, v in sorted(pr["object_roles"].items())) + "</p></div>")
        # --- legend
        L = pr["legend"]
        parts.append("<div class='card'><h2>2. Legend</h2>")
        if L["found"]:
            parts.append(f"<p class='sub'>Detected ({_e(L['method'])}, confidence {L['confidence']:.2f})"
                         f"{' - title &quot;' + _e(L['title']) + '&quot;' if L['title'] else ''}. "
                         f"{len(L['entries'])} entries. Geometry type comes from the legend symbol and is checked "
                         f"against the map features.</p>")
            parts.append("<div class='scroll'><table><tr><th>#</th><th></th><th>Legend label</th><th>Layer</th><th>Geometry</th>"
                         "<th>Symbol</th><th>Geom. conf.</th><th>Pts</th><th>Lines</th><th>Polys</th><th>Mean conf.</th>"
                         "<th>Notes</th></tr>")
            for r in L["entries"]:
                cnt = r["points"] + r["lines"] + r["polygons"]
                parts.append(f"<tr><td>{r['idx']}</td><td><span class='sw' style='background:{_e(r['display_color'])}'></span></td>"
                             f"<td>{_e(r['label'])}</td><td><code>{_e(r['layer'])}</code></td><td>{_e(r['geom'] or '?')}</td>"
                             f"<td>{_e(r['kind'])}{' ' + _e(r['shape']) if r['shape'] else ''}</td><td>{r['geom_conf']:.2f}</td>"
                             f"<td>{r['points'] or ''}</td><td>{r['lines'] or ''}</td><td>{r['polygons'] or ''}</td>"
                             f"<td>{r['mean_conf'] if cnt else ''}</td>"
                             f"<td class='{'warn' if not cnt else ''}'>{'not found on the map. ' if not cnt and not r['skip'] else ''}"
                             f"{'skipped by user. ' if r['skip'] else ''}{_e(r['notes'])}</td></tr>")
            parts.append("</table></div>")
        else:
            parts.append("<p class='warn'>No legend detected - every feature is classified by geometry only and "
                         "written to Unknown_Point / Unknown_Line / Unknown_Polygon with its symbology "
                         "(style_id, colours). Name the style groups in STYLE_GROUPS.csv and re-run with "
                         "that file to get named layers.</p>")
            for n in L["notes"]:
                parts.append(f"<p class='sub'>{_e(n)}</p>")
        parts.append("</div>")
        # --- layers
        parts.append("<div class='card'><h2>3. Output layers</h2><div class='scroll'><table><tr><th></th><th>Layer</th>"
                     "<th>Geometry</th><th>Features</th><th>For review</th><th>Mean conf.</th></tr>")
        for l in pr["layers"]:
            parts.append(f"<tr><td><span class='sw' style='background:{_e(l['color'])}'></span></td><td><code>{_e(l['layer'])}</code></td>"
                         f"<td>{_e(l['geometry'])}</td><td>{l['features']:,}</td><td>{l['review']:,}</td><td>{l['mean_conf']}</td></tr>")
        parts.append("</table></div>")
        bs = f["by_status"]
        parts.append("<p class='sub'>Status: " + ", ".join(f"{_e(k)} {v:,}" for k, v in bs.items()) +
                     f". Removed: {f['redundant_outlines']} outline strokes that duplicate filled areas, "
                     f"{f['white_masks']} white mask objects.</p></div>")
        # --- georef
        crs_txt = ", ".join(f"{c['name']} (EPSG:{c['epsg']}) from: {c['evidence']}" for c in g["crs_on_sheet"]) or "none found"
        scale_txt = ", ".join(s["text"] for s in g["text_scales"]) or "none found"
        parts.append(f"<div class='card'><h2>4. Coordinates and georeferencing</h2><p>{_status_chip(g['status'])} "
                     f"{_e(g['method'])}</p><table><tr><th>Output CRS</th><td>{_e(g['crs'])}</td></tr>"
                     f"<tr><th>Units</th><td>{_e(g['units'])}</td></tr>"
                     f"<tr><th>Local origin</th><td>{_e(g['local'])}</td></tr>"
                     f"<tr><th>Scale text on sheet</th><td>{_e(scale_txt)}</td></tr>"
                     f"<tr><th>CRS printed on sheet</th><td>{_e(crs_txt)}</td></tr></table>")
        if g["status"] != "GEOREFERENCED":
            parts.append("<p class='warn'>The PDF does not carry real-world georeferencing, so the output is in a "
                         "LOCAL coordinate system (no CRS assigned on purpose). To place it on a map: open the "
                         "GeoPackage in QGIS, use Raster/Layer &gt; Georeferencer on the output layers, save the control "
                         "points (.points) and run this tool again with that GCP file and the EPSG code.</p>")
        if g["gcp"]:
            gc = g["gcp"]
            chk = gc.get("check_rms")
            tr = gc.get("transform")
            parts.append(f"<p class='sub'>GCP file {_e(gc.get('file'))}: {gc.get('n')} points ({gc.get('skipped')} skipped), "
                         f"source = {_e(gc.get('source_space'))}"
                         + (f", transform = <b>{_e(tr)}</b> (affine RMS {gc.get('rms_affine', 0):.3f})" if tr else "")
                         + f", RMS {gc.get('rms', 0):.3f}, max {gc.get('max', 0):.3f}"
                         + (f", <b>check error (leave-one-out) {chk:.3f}</b> - the honest accuracy estimate; a "
                            f"rubber sheet always fits its own points exactly" if chk is not None else "") + ".</p>"
                         "<div class='scroll'><table><tr><th>#</th><th>World X</th><th>World Y</th><th>Residual</th>"
                         "<th>Check (point left out)</th></tr>")
            ref = max(chk if chk is not None else gc.get("rms", 0), 1e-6)
            for r in gc.get("residuals", []):
                cv = r.get("check")
                cls = "bad" if (cv if cv is not None else r["residual"]) > 3 * ref else ""
                parts.append(f"<tr><td>{r['n']}</td><td>{r['world_x']:.3f}</td><td>{r['world_y']:.3f}</td>"
                             f"<td>{r['residual']:.3f}</td><td class='{cls}'>{'' if cv is None else f'{cv:.3f}'}</td></tr>")
            parts.append("</table></div>")
        if g["warnings"]:
            parts.append("<ul>" + "".join(f"<li class='warn'>{_e(w)}</li>" for w in g["warnings"]) + "</ul>")
        parts.append("</div>")
        parts.append(_topo_html(pr.get("topology")))
        # --- review
        parts.append(f"<div class='card'><h2>5. Features requiring manual review ({f['review']:,})</h2>")
        if f["review_reasons"]:
            parts.append("<p class='sub'>Main reasons: " + "; ".join(f"{_e(k)} ({v:,})" for k, v in
                                                                     f["review_reasons"].items()) + "</p>")
        parts.append("<p class='sub'>Every feature carries <code>review</code>=1 and <code>review_why</code> in its "
                     "attribute table - filter on them in QGIS. Full list in REPORT.xlsx.</p>"
                     "<div class='scroll'><table><tr><th>Layer</th><th>Geometry</th><th>Status</th><th>Conf.</th>"
                     "<th>Reason</th><th>Closest legend item</th></tr>")
        for r in pr["review_rows"][:300]:
            parts.append(f"<tr><td><code>{_e(r['layer'])}</code></td><td>{_e(r['geometry'])}</td><td>{_e(r['status'])}</td>"
                         f"<td>{r['confidence']}</td><td>{_e(r['reason'])}</td><td>{_e(r['best_guess'])}</td></tr>")
        parts.append("</table></div></div>")
        if pr["warnings"] or pr["errors"]:
            parts.append("<div class='card'><h2>Warnings</h2><ul>" +
                         "".join(f"<li class='warn'>{_e(w)}</li>" for w in pr["warnings"]) +
                         "".join(f"<li class='bad'>{_e(w)}</li>" for w in pr["errors"]) + "</ul></div>")
    # --- validation & files
    v = data["validation"]
    parts.append("<div class='card'><h2>6. Validation</h2><table>"
                 f"<tr><th>Geometries repaired</th><td>{v.get('invalid_fixed', 0)}</td></tr>"
                 f"<tr><th>Empty geometries dropped</th><td>{v.get('dropped_empty', 0)}</td></tr>"
                 f"<tr><th>Duplicate features removed</th><td>{v.get('duplicates', 0)}</td></tr>"
                 f"<tr><th>Files re-opened and counted</th><td class='{'ok' if v.get('readback_ok') else 'bad'}'>"
                 f"{v.get('readback_checked', 0)} layers, {v.get('readback_mismatch', 0)} mismatches</td></tr></table>")
    if data["formats_skipped"]:
        parts.append("<ul>" + "".join(f"<li class='warn'>{_e(s)}</li>" for s in data["formats_skipped"]) + "</ul>")
    parts.append("<p class='sub'>Files written:</p><ul>" + "".join(f"<li><code>{_e(f)}</code></li>"
                                                                  for f in data["files"][:200]) + "</ul></div>")
    parts.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(parts))
    return path


def _topo_kpi(t) -> str:
    if not t or not t.get("check"):
        return "<div class='kpi'><b class='warn'>off</b><span>topology</span></div>"
    n = t["check"]["total_errors"]
    return f"<div class='kpi'><b class='{'ok' if n == 0 else 'bad'}'>{n:,}</b><span>topology errors</span></div>"


def _topo_html(t) -> str:
    if not t or not t.get("clean"):
        return ""
    c, k = t["clean"], t.get("check")
    out = ["<div class='card'><h2>Topology (GIS rules)</h2>"]
    if not c.get("enabled"):
        out.append("<p class='warn'>Topology cleaning was switched off for this run - polygons may overlap, "
                   "have gaps, and lines may not be noded.</p></div>")
        return "".join(out)
    o = c.get("options", {})
    out.append(f"<p class='sub'>Overlaps are resolved in PDF painting order (an area drawn on top of another one keeps "
               f"the ground it covers, exactly as the map looks). Gaps narrower than {o.get('gap_width_pt')} pt "
               f"(&asymp;{0.3528 * float(o.get('gap_width_pt', 0)):.2f} mm on the sheet) are closed by the neighbour that "
               f"shares the longest edge; larger enclosed empty areas: <b>{_e(o.get('gaps'))}</b>. "
               f"Line under/overshoot tolerance {o.get('line_snap_pt')} pt. Smoothing tolerance "
               f"{o.get('smooth_pt', 0)} pt (0 = off): every shared edge is smoothed once so neighbours stay identical; "
               f"corners between long straight edges stay sharp.</p>")
    if k:
        out.append("<table><tr><th>Rule (checked on the written layers)</th><th>Scope</th><th>Checked</th>"
                   "<th>Errors</th></tr>")
        for r in k["rules"]:
            cls = "ok" if r["errors"] == 0 else "bad"
            out.append(f"<tr><td>{_e(r['rule'])}</td><td>{_e(r['scope'])}</td><td>{r['checked']:,}</td>"
                       f"<td class='{cls}'><b>{r['errors']:,}</b></td></tr>")
        out.append("</table>")
        if k["total_errors"]:
            out.append(f"<p class='bad'>{k['total_errors']:,} error(s) remain - their locations are in the "
                       f"<code>Topology_Errors</code> layer.</p>")
        else:
            out.append("<p class='ok'><b>0 topology errors.</b></p>")
    fx = [("polygons in / out", f"{c['poly_in']:,} / {c['poly_out']:,}"),
          ("overlapping area removed (pt&sup2;)", f"{c['overlap_area_removed']:,}"),
          ("areas completely covered by areas drawn on top", c["features_hidden"]),
          ("extra parts from areas cut in pieces", c["parts_split"]),
          ("slivers / narrow gaps closed", f"{c['slivers_filled']:,} ({c['sliver_area']:,} pt&sup2;)"),
          ("sliver fragments merged into neighbours", c["fragments_merged"]),
          ("enclosed gaps written to Unknown_Polygon (category Topology gap fill)", c["gap_areas"]),
          ("enclosed gaps kept as holes", c["holes_kept"]),
          ("invalid polygons repaired / dropped", f"{c['poly_repaired']} / {c['poly_dropped_invalid']}"),
          ("container layers (overlap checked within the layer)", ", ".join(c["container_layers"]) or "none"),
          ("lines in / out", f"{c['line_in']:,} / {c['line_out']:,}"),
          ("undershoots snapped / overshoots trimmed", f"{c['undershoots_snapped']} / {c['overshoots_trimmed']}"),
          ("line ends joined", c["ends_joined"]),
          ("vertices added at intersections / at connections to other layers",
           f"{c['lines_noded']} / {c['touch_vertices']}"),
          ("overlapping line pieces removed / short stubs removed", f"{c['overlaps_removed']} / {c['stubs_removed']}"),
          ("lines split at self-crossings", c["self_crossings_split"]),
          ("duplicate points removed", c["points_dup"]),
          ("edges smoothed (each shared edge once) / lines smoothed",
           f"{c.get('arcs_smoothed', 0):,} / {c.get('lines_smoothed', 0):,}"),
          ("largest shift caused by smoothing (pt)", c.get("smooth_max_shift", 0)),
          ("smoothing note", c.get("smooth_skipped") or "-")]
    out.append("<p class='sub' style='margin-top:14px'>What the cleaning changed:</p><table>" +
               "".join(f"<tr><th>{k2}</th><td>{_e(v)}</td></tr>" for k2, v in fx) + "</table>")
    out.append("</div>")
    return "".join(out)


def write_xlsx(data: dict, path: str) -> Optional[str]:
    try:
        import pandas as pd
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return None
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summ = [("PDF", data["pdf"]), ("Tool", data["tool"]), ("Run", data["started"]), ("Seconds", data["seconds"]),
                ("Map pages", ", ".join(map(str, data["map_pages"])))]
        for pr in data["page_results"]:
            f, g = pr["features"], pr["georef"]
            summ += [(f"Page {pr['page']} type", pr["kind"]), ("Legend found", pr["legend"]["found"]),
                     ("Legend entries", len(pr["legend"]["entries"])), ("Features", f["total"]),
                     ("Matched to legend", f["matched"]), ("Unknown", f["unknown"]), ("For review", f["review"]),
                     ("Coordinates", g["status"]), ("Method", g["method"]), ("CRS", g["crs"]), ("Units", g["units"]),
                     ("Topology errors", (pr.get("topology") or {}).get("check", {}) and
                      pr["topology"]["check"]["total_errors"])]
        pd.DataFrame(summ, columns=["Item", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        for pr in data["page_results"]:
            sfx = f" p{pr['page']}" if len(data["page_results"]) > 1 else ""
            if pr["legend"]["entries"]:
                pd.DataFrame(pr["legend"]["entries"]).to_excel(xw, sheet_name=("Legend" + sfx)[:31], index=False)
            pd.DataFrame(pr["layers"]).to_excel(xw, sheet_name=("Layers" + sfx)[:31], index=False)
            pd.DataFrame(pr["review_rows"]).to_excel(xw, sheet_name=("Review" + sfx)[:31], index=False)
            t = pr.get("topology") or {}
            if t.get("check"):
                pd.DataFrame(t["check"]["rules"]).to_excel(xw, sheet_name=("Topology" + sfx)[:31], index=False)
                if t["check"]["errors"]:
                    pd.DataFrame(t["check"]["errors"]).to_excel(xw, sheet_name=("Topology errors" + sfx)[:31],
                                                                index=False)
        for ws in xw.sheets.values():
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="1F4E78")
                c.alignment = Alignment(vertical="center")
            for col in ws.columns:
                w = max((len(str(c.value)) for c in col[:200] if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = min(60, max(8, w + 2))
            ws.freeze_panes = "A2"
    return path


def validate(export_res) -> dict:
    if export_res is None:
        return {}
    rb = export_res.readback
    mism = [k for k, (a, b) in rb.items() if a != b]
    return dict(readback_checked=len(rb), readback_mismatch=len(mism), readback_ok=not mism, mismatched=mism)
