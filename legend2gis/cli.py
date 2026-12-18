"""Command line interface.  Without a PDF argument the GUI opens."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from . import __app_name__, __version__
from .pipeline import Options, analyse, run

FMT_ALIASES = {"GPKG": "GPKG", "GEOPACKAGE": "GPKG", "SHP": "SHP", "SHAPEFILE": "SHP", "ESRI SHAPEFILE": "SHP",
               "GEOJSON": "GEOJSON", "JSON": "GEOJSON", "KML": "KML"}


def _load_overrides(path: Optional[str]):
    """Accepts {idx: {geom,label,skip}} or an edited LEGEND_ENTRIES.json ({page: [entries]})."""
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out = {}
    if isinstance(data, dict) and all(isinstance(v, list) for v in data.values()):
        data = [e for v in data.values() for e in v]
    if isinstance(data, list):
        for e in data:
            out[int(e["idx"])] = {k: e[k] for k in ("geom", "label", "skip") if k in e}
    elif isinstance(data, dict):
        out = {int(k): v for k, v in data.items()}
    return out


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(prog="legend2gis", description=f"{__app_name__} {__version__}: legend-driven "
                                 "extraction of vector/raster PDF maps to GPKG, Shapefile, GeoJSON and KML.")
    ap.add_argument("pdf", nargs="?", help="input PDF (omit to open the GUI)")
    ap.add_argument("-o", "--out", help="output folder (default: <pdf>_GIS)")
    ap.add_argument("--page", type=int, help="page number (default: best map page)")
    ap.add_argument("--all-pages", action="store_true", help="process every page that looks like a map")
    ap.add_argument("--format", default="GPKG,SHP", help="comma list: GPKG,SHP,GEOJSON,KML (default GPKG,SHP)")
    ap.add_argument("--gcp", help="control points: QGIS Georeferencer .points / CSV / GeoPackage")
    ap.add_argument("--epsg", type=int, help="EPSG code of the GCP world coordinates (default: from the GCP file)")
    ap.add_argument("--gcp-space", default="auto", choices=["auto", "local", "pdf", "pdf_user", "pixel_neg"],
                    help="what the GCP source X/Y are (auto = detect)")
    ap.add_argument("--ocr", default="auto", choices=["auto", "off", "force"], help="OCR for unreadable/outlined text")
    ap.add_argument("--cad-names", action="store_true", help="name unknown features after the PDF CAD layers (OCG)")
    ap.add_argument("--style-names", help="CSV style_id,name (fill in STYLE_GROUPS.csv from a previous run)")
    ap.add_argument("--legend", help="legend corrections: edited LEGEND_ENTRIES.json (geom / label / skip)")
    ap.add_argument("--analyze-only", action="store_true", help="only read the legend and write LEGEND_ENTRIES.json")
    ap.add_argument("--no-preview", action="store_true", help="skip the preview PNG")
    tg = ap.add_argument_group("topology (default: on - no overlaps, no gaps, noded lines)")
    tg.add_argument("--no-topology", action="store_true", help="write geometry exactly as extracted (not recommended)")
    tg.add_argument("--gaps", default="fill", choices=["fill", "slivers", "off"],
                    help="larger empty areas enclosed by mapped areas: fill = Unknown_Polygon features, category 'Topology gap fill' (default), "
                         "slivers = only close narrow gaps, off = keep every gap")
    tg.add_argument("--gap-width", type=float, default=2.0, metavar="PT",
                    help="gaps/slivers narrower than this many PDF points are closed (default 2.0 = 0.7 mm on paper)")
    tg.add_argument("--min-area", type=float, default=1.0, metavar="PT2",
                    help="polygon fragments smaller than this (pt^2) are merged into a neighbour (default 1.0)")
    tg.add_argument("--snap", type=float, default=1.0, metavar="PT",
                    help="line under/overshoot tolerance in PDF points (default 1.0)")
    tg.add_argument("--smooth", type=float, default=0.6, metavar="PT",
                    help="smoothing tolerance in PDF points (default 0.6; 0 = off). Shared edges are smoothed once, "
                         "corners between long straight edges stay sharp, edges move < tolerance/2")
    tg.add_argument("--smooth-lines", action="store_true",
                    help="also smooth vector line work (raster-traced lines are always smoothed)")
    tg.add_argument("--warp", default="auto", choices=["auto", "affine", "poly2", "tps"],
                    help="GCP / alignment-link correction: auto = thin-plate spline with >= 10 points, "
                         "2nd-order polynomial with >= 6, else affine")
    tg.add_argument("--container-layers", default="",
                    help="comma list of polygon layers that enclose others (e.g. Property_Boundary) - not cut")
    ap.add_argument("--self-test", action="store_true", help="check the installation on a generated sample map")
    ap.add_argument("--version", action="version", version=f"{__app_name__} {__version__}")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):      # never crash on a console code page
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    if a.self_test:
        from .selftest import run_selftest
        return 0 if run_selftest() else 1
    if not a.pdf:
        from .gui import launch
        launch()
        return 0
    fmts = []
    for f in a.format.split(","):
        k = FMT_ALIASES.get(f.strip().upper())
        if not k:
            ap.error(f"unknown format '{f}'")
        fmts.append(k)
    opts = Options(page=a.page, all_pages=a.all_pages, formats=fmts, gcp=a.gcp, epsg=a.epsg, gcp_space=a.gcp_space,
                   ocr=a.ocr, cad_names=a.cad_names, style_names=a.style_names,
                   legend_overrides=_load_overrides(a.legend), preview=not a.no_preview,
                   topology=not a.no_topology, gaps=a.gaps, gap_width=max(0.0, a.gap_width),
                   min_area=max(0.0, a.min_area), line_snap=max(0.0, a.snap),
                   smooth=max(0.0, a.smooth), smooth_lines=a.smooth_lines, warp=a.warp,
                   container_layers=[c.strip() for c in a.container_layers.split(",") if c.strip()])
    out = a.out or os.path.splitext(a.pdf)[0] + "_GIS"

    def log(m):
        print(m, flush=True)
    if a.analyze_only:
        os.makedirs(out, exist_ok=True)
        _, _, _, prs = analyse(a.pdf, opts, log)
        p = os.path.join(out, "LEGEND_ENTRIES.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump({str(pr.page): [e.to_dict() for e in pr.entries] for pr in prs}, fh, indent=1)
        log(f"Legend written to {p} - edit geom/label/skip and pass it back with --legend")
        return 0
    res = run(a.pdf, out, opts, log)
    log(f"Report: {res.report_html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
