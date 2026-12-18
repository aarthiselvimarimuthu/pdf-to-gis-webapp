"""Steps 10-11: GIS layers + export (GeoPackage, Shapefile, GeoJSON, KML) with QGIS styles."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import warnings

warnings.filterwarnings("ignore", message=".*crs.*was not provided.*")
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import (LINE, POINT, POLYGON, LogFn, hex_rgb, is_near_white, noop_log)

FORMATS = {
    "GPKG": dict(driver="GPKG", ext=".gpkg", label="GeoPackage (.gpkg)"),
    "SHP": dict(driver="ESRI Shapefile", ext=".shp", label="Shapefile (.shp)"),
    "GEOJSON": dict(driver="GeoJSON", ext=".geojson", label="GeoJSON (.geojson)"),
    "KML": dict(driver="KML", ext=".kml", label="KML (.kml)"),
}
OGR_TYPE = {POINT: "Point", LINE: "LineString", POLYGON: "Polygon"}

# attribute schema (<= 10 characters: valid for Shapefile too)
FIELDS = ["name", "legend", "category", "geom_type", "status", "conf", "conf_name", "conf_geom", "review",
          "review_why", "best_guess", "method", "stroke", "fill", "line_w", "dashed", "opacity", "sym_shape",
          "sym_size", "sym_color", "cad_layer", "style_id", "label", "n_objects", "length", "area", "units",
          "src_pdf", "page"]


@dataclass
class OutLayer:
    name: str
    gtype: str
    gdf: object
    legend_idx: int = 0
    color: str = "#808080"
    kind: str = ""
    dashed: bool = False
    shape: str = "circle"
    categorize: str = ""                     # attribute for categorised style ('' = single symbol)
    cat_colors: Dict[str, str] = field(default_factory=dict)


@dataclass
class ExportResult:
    layers: List[OutLayer]
    files: List[str]
    skipped: List[str]
    invalid_fixed: int
    dropped_empty: int
    duplicates: int
    readback: Dict[str, Tuple[int, int]]


def _safe_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", name)[:80]


def build_layers(features, T, geo, entries, pdf_name: str, page: int, method: str, log: LogFn = noop_log):
    """Features (page coords) -> GeoDataFrames in output coordinates, one per (layer, geometry)."""
    import geopandas as gpd
    import shapely
    from shapely.validation import make_valid

    ent = {e.idx: e for e in entries}
    crs = geo.crs if geo.status == "GEOREFERENCED" else None
    units = geo.units if geo.status != "GEOREFERENCED" else (
        geo.crs.axis_info[0].unit_name if geo.crs is not None and geo.crs.axis_info else geo.units)
    by: Dict[Tuple[str, str], List] = defaultdict(list)
    for f in features:
        by[(f.layer, f.gtype)].append(f)
    # dominant geometry per layer name keeps the plain name; others get a suffix
    dom: Dict[str, str] = {}
    for (name, gt), fs in by.items():
        e = ent.get(fs[0].entry) if fs[0].entry > 0 else None
        if e is not None and e.geom == gt:
            dom[name] = gt
    for (name, gt), fs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        dom.setdefault(name, gt)
    layers: List[OutLayer] = []
    invalid_fixed = dropped = dups = 0
    for (name, gt), fs in sorted(by.items()):
        lname = name if (dom.get(name) == gt or name.startswith("Unknown_")) else f"{name}_{gt}"
        geoms, rows = [], []
        seen = set()
        for f in fs:
            g0 = T.geom(f.geom)
            if not g0.is_valid:
                invalid_fixed += 1
                parts = _same_type_parts(make_valid(g0), gt)      # keep every part (no new gaps)
            else:
                parts = _same_type_parts(g0, gt)
            if not parts:
                dropped += 1
                continue
            for g in parts:
                key = (gt, shapely.to_wkb(g, output_dimension=2) if gt == POINT else round(g.length, 6), g.bounds)
                if key in seen:
                    dups += 1
                    continue
                seen.add(key)
                geoms.append(g)
                rows.append(dict(
                    name=f.name, legend=f.legend_text, category=f.category, geom_type=gt, status=f.status,
                    conf=f.confidence, conf_name=round(f.conf_name, 2), conf_geom=round(f.conf_geom, 2),
                    review=int(bool(f.review)), review_why="; ".join(dict.fromkeys(f.review_why))[:250],
                    best_guess=f.best_guess[:120], method=method, stroke=f.stroke, fill=f.fill,
                    line_w=float(f.line_w), dashed=int(bool(f.dashed)), opacity=float(f.opacity),
                    sym_shape=f.shape, sym_size=float(f.size), sym_color=f.sym_color, cad_layer=f.cad_layer,
                    style_id=f.style_id, label=f.label[:80], n_objects=int(f.n_objects),
                    length=round(float(g.length), 3) if gt != POINT else 0.0,
                    area=round(float(g.area), 3) if gt == POLYGON else 0.0,
                    units=units, src_pdf=pdf_name, page=int(page)))
        if not geoms:
            continue
        gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)
        e = ent.get(fs[0].entry) if fs[0].entry > 0 else None
        ol = OutLayer(lname, gt, gdf, e.idx if e else 0)
        if e is not None:
            ol.color = (e.line_color if gt == LINE and e.line_color else None) or e.fill or e.display_color or "#808080"
            ol.kind, ol.dashed, ol.shape = e.kind, e.dashed, e.shape or "circle"
            if e.color_variable and gt == POINT:
                ol.categorize = "sym_color"
                ol.cat_colors = {c: _name_to_hex(c, fs) for c in sorted(set(gdf["sym_color"]))}
        else:
            ol.categorize = "style_id"
            cc = {}
            for f in fs:
                if f.style_id not in cc:
                    c = f.fill if (f.fill and not is_near_white(f.fill)) else (f.stroke or f.fill or "#808080")
                    cc[f.style_id] = c or "#808080"
            ol.cat_colors = cc
            ol.dashed = any(f.dashed for f in fs)
        layers.append(ol)
    # every legend item is an output layer, even when nothing of it was found on the map
    have = {l.name for l in layers} | {l.name.rsplit("_" + l.gtype, 1)[0] for l in layers}
    have_entries = {l.legend_idx for l in layers if l.legend_idx}
    n_empty = 0
    for e in entries:
        if e.skip or e.geom not in OGR_TYPE or e.idx in have_entries or e.layer in have or e.ambiguous_with:
            continue
        empty = gpd.GeoDataFrame({k: [] for k in FIELDS}, geometry=gpd.GeoSeries([], crs=crs), crs=crs)
        ol = OutLayer(e.layer, e.geom, empty, e.idx)
        ol.color = (e.line_color if e.geom == LINE and e.line_color else None) or e.fill or e.display_color or "#808080"
        ol.kind, ol.dashed, ol.shape = e.kind, e.dashed, e.shape or "circle"
        layers.append(ol)
        n_empty += 1
    if n_empty:
        log(f"  {n_empty} legend item(s) not found on the map - written as empty layers")
    log(f"  {len(layers)} output layers; {invalid_fixed} geometries repaired, {dropped} empty dropped, "
        f"{dups} duplicates removed")
    return layers, dict(invalid_fixed=invalid_fixed, dropped_empty=dropped, duplicates=dups)


def _same_type_parts(g, gt):
    """All single parts of the layer's geometry type (Polygon / LineString / Point)."""
    from .topology import line_parts, poly_parts
    if g is None or g.is_empty:
        return []
    if gt == POLYGON:
        return poly_parts(g)
    if gt == LINE:
        return line_parts(g)
    if g.geom_type == "Point":
        return [g]
    return [p for p in getattr(g, "geoms", []) if p.geom_type == "Point"]


def _same_type(g, gt):
    from .vector import iter_polygons
    if gt == POLYGON:
        polys = list(iter_polygons(g))
        return max(polys, key=lambda p: p.area) if polys else None
    if gt == LINE:
        if g.geom_type == "LineString":
            return g
        parts = [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString"]
        return max(parts, key=lambda p: p.length) if parts else None
    return g if g.geom_type == "Point" else None


def _name_to_hex(name: str, fs) -> str:
    for f in fs:
        if f.sym_color == name and f.fill:
            return f.fill
    from .common import COLOR_NAMES
    for k, v in COLOR_NAMES.items():
        if v == name:
            return k
    return name if name.startswith("#") else "#808080"


# ---------------------------------------------------------------------------------------------
# QGIS styles (.qml) - embedded in GeoPackage, side-car files for Shapefile/GeoJSON
# ---------------------------------------------------------------------------------------------
def _qc(h: str, a: int = 255) -> str:
    try:
        r, g, b = hex_rgb(h)
    except Exception:
        r, g, b = 128, 128, 128
    return f"{r},{g},{b},{a}"


_MARKER = {"circle": "circle", "square": "square", "triangle": "triangle", "diamond": "diamond",
           "cross": "cross2", "star/complex": "star", "polygon": "pentagon", "complex": "star", "line": "line"}


def _symbol(gt: str, color: str, name: str, shape: str = "circle", dashed: bool = False) -> str:
    if gt == POINT:
        outline = "35,35,35,255" if not color.startswith("#0000") else "255,255,255,255"
        return f"""<symbol type="marker" name="{name}" alpha="1" clip_to_extent="1" force_rhr="0"><layer class="SimpleMarker" enabled="1" pass="0" locked="0"><Option type="Map">
<Option name="color" type="QString" value="{_qc(color)}"/><Option name="name" type="QString" value="{_MARKER.get(shape, 'circle')}"/>
<Option name="outline_color" type="QString" value="{outline}"/><Option name="outline_width" type="QString" value="0.2"/>
<Option name="outline_width_unit" type="QString" value="MM"/><Option name="size" type="QString" value="2.4"/><Option name="size_unit" type="QString" value="MM"/>
</Option></layer></symbol>"""
    if gt == LINE:
        return f"""<symbol type="line" name="{name}" alpha="1" clip_to_extent="1" force_rhr="0"><layer class="SimpleLine" enabled="1" pass="0" locked="0"><Option type="Map">
<Option name="line_color" type="QString" value="{_qc(color)}"/><Option name="line_style" type="QString" value="{'dash' if dashed else 'solid'}"/>
<Option name="line_width" type="QString" value="0.5"/><Option name="line_width_unit" type="QString" value="MM"/>
<Option name="capstyle" type="QString" value="round"/><Option name="joinstyle" type="QString" value="round"/>
</Option></layer></symbol>"""
    return f"""<symbol type="fill" name="{name}" alpha="1" clip_to_extent="1" force_rhr="0"><layer class="SimpleFill" enabled="1" pass="0" locked="0"><Option type="Map">
<Option name="color" type="QString" value="{_qc(color, 140)}"/><Option name="style" type="QString" value="solid"/>
<Option name="outline_color" type="QString" value="{_qc(color)}"/><Option name="outline_style" type="QString" value="{'dash' if dashed else 'solid'}"/>
<Option name="outline_width" type="QString" value="0.4"/><Option name="outline_width_unit" type="QString" value="MM"/>
</Option></layer></symbol>"""


def build_qml(ol: OutLayer) -> str:
    head = "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n<qgis version=\"3.28.0\" styleCategories=\"Symbology\">\n"
    if ol.categorize and ol.cat_colors:
        items = sorted(ol.cat_colors.items())
        cats = "\n".join(f'<category render="true" symbol="{i}" value="{v}" label="{v}" type="string"/>'
                         for i, (v, _) in enumerate(items))
        syms = "\n".join(_symbol(ol.gtype, c if c.startswith("#") else "#808080", str(i), ol.shape, ol.dashed)
                         for i, (_, c) in enumerate(items))
        body = (f'<renderer-v2 type="categorizedSymbol" attr="{ol.categorize}" symbollevels="0" enableorderby="0" '
                f'forceraster="0">\n<categories>\n{cats}\n</categories>\n<symbols>\n{syms}\n</symbols>\n</renderer-v2>\n')
    else:
        body = (f'<renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">\n<symbols>\n'
                f'{_symbol(ol.gtype, ol.color, "0", ol.shape, ol.dashed)}\n</symbols>\n</renderer-v2>\n')
    return head + body + "</qgis>\n"


def _gpkg_style(path: str, layer: str, qml: str):
    con = sqlite3.connect(path)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT,
            f_table_catalog TEXT(256), f_table_schema TEXT(256), f_table_name TEXT(256), f_geometry_column TEXT(256),
            styleName TEXT(30), styleQML TEXT, styleSLD TEXT, useAsDefault BOOLEAN, description TEXT, owner TEXT(30),
            ui TEXT(30), update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        con.execute("""INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier, last_change)
                       VALUES ('layer_styles', 'attributes', 'layer_styles', strftime('%Y-%m-%dT%H:%M:%fZ','now'))""")
        con.execute("DELETE FROM layer_styles WHERE f_table_name=?", (layer,))
        con.execute("""INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column,
                       styleName, styleQML, styleSLD, useAsDefault, description, owner, ui)
                       VALUES ('', '', ?, 'geom', ?, ?, '', 1, 'Symbology read from the PDF legend', '', '')""",
                    (layer, layer, qml))
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------------------------
def export(layers: List[OutLayer], out_dir: str, base: str, formats: List[str], georeferenced: bool,
           log: LogFn = noop_log) -> ExportResult:
    import pyogrio
    os.makedirs(out_dir, exist_ok=True)
    files, skipped = [], []
    readback: Dict[str, Tuple[int, int]] = {}
    for fmt in formats:
        fmt = fmt.upper()
        spec = FORMATS.get(fmt)
        if spec is None:
            skipped.append(f"{fmt}: unknown format")
            continue
        if fmt == "KML" and not georeferenced:
            skipped.append("KML not written: KML needs real-world longitude/latitude but the coordinates are "
                           "local (no georeferencing) - add control points (GCP) to enable KML")
            log("  ! " + skipped[-1])
            continue
        if fmt == "GPKG":
            path = os.path.join(out_dir, base + ".gpkg")
            path = _free_path(path, log)
            for ol in layers:
                try:
                    pyogrio.write_dataframe(ol.gdf, path, layer=ol.name, driver="GPKG",
                                            geometry_type=OGR_TYPE[ol.gtype], promote_to_multi=False)
                except Exception as exc:
                    if len(ol.gdf):
                        raise
                    skipped.append(f"GPKG: empty legend layer {ol.name} not written ({exc})")
                    continue
                _gpkg_style(path, ol.name, build_qml(ol))
                readback[f"GPKG:{ol.name}"] = (len(ol.gdf), pyogrio.read_info(path, layer=ol.name)["features"])
            files.append(path)
            log(f"  GeoPackage: {os.path.basename(path)} ({len(layers)} layers)")
            continue
        folder = os.path.join(out_dir, f"{base}_{fmt}")
        os.makedirs(folder, exist_ok=True)
        for ol in layers:
            gdf = ol.gdf
            p = os.path.join(folder, _safe_file(ol.name) + spec["ext"])
            try:
                for ext in (spec["ext"], ".shx", ".dbf", ".prj", ".cpg", ".qml") if fmt == "SHP" else (spec["ext"],):
                    q = os.path.splitext(p)[0] + ext
                    if os.path.exists(q):
                        os.remove(q)
            except PermissionError:
                p = _free_path(p, log)
            kw = {}
            if fmt in ("GEOJSON", "KML") and gdf.crs is not None and not gdf.crs.is_geographic:
                gdf = gdf.to_crs("EPSG:4326")           # RFC 7946 / KML: WGS84 lon/lat
            if fmt == "SHP":
                kw["encoding"] = "UTF-8"
            if fmt == "GEOJSON" and gdf.crs is None:
                kw["layer_options"] = {"RFC7946": "NO"}
            try:
                pyogrio.write_dataframe(gdf, p, driver=spec["driver"], geometry_type=OGR_TYPE[ol.gtype],
                                        promote_to_multi=False, **kw)
            except Exception as exc:
                if len(gdf):
                    raise
                skipped.append(f"{fmt}: empty legend layer {ol.name} not written ({exc})")
                continue
            with open(os.path.splitext(p)[0] + ".qml", "w", encoding="utf-8") as fh:
                fh.write(build_qml(ol))
            try:
                readback[f"{fmt}:{ol.name}"] = (len(ol.gdf), pyogrio.read_info(p)["features"])
            except Exception:
                readback[f"{fmt}:{ol.name}"] = (len(ol.gdf), -1)
            files.append(p)
        log(f"  {spec['label']}: {len(layers)} files in {os.path.basename(folder)}")
    return ExportResult(layers, files, skipped, 0, 0, 0, readback)


def _free_path(path: str, log: LogFn) -> str:
    """Delete an old output file; if it is locked (open in QGIS / ArcGIS) use a new name instead."""
    if not os.path.exists(path):
        return path
    try:
        os.remove(path)
        return path
    except PermissionError:
        import datetime as _dt
        stem, ext = os.path.splitext(path)
        new = f"{stem}_{_dt.datetime.now():%H%M%S}{ext}"
        log(f"  ! {os.path.basename(path)} is open in another program - writing {os.path.basename(new)} instead")
        return new


def write_style_table(features, path: str):
    """STYLE_GROUPS.csv - one row per unknown symbology; fill 'name' and re-run with --style-names."""
    import csv
    rows: Dict[str, dict] = {}
    cnt = Counter()
    for f in features:
        if f.entry != 0:
            continue
        cnt[f.style_id] += 1
        if f.style_id not in rows:
            rows[f.style_id] = dict(style_id=f.style_id, geometry=f.gtype, fill=f.fill, stroke=f.stroke,
                                    line_w=f.line_w, dashed=int(f.dashed), sym_shape=f.shape,
                                    sym_color=f.sym_color, cad_layer=f.cad_layer, best_guess=f.best_guess, name="")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["style_id", "name", "geometry", "count", "fill", "stroke", "line_w",
                                           "dashed", "sym_shape", "sym_color", "cad_layer", "best_guess"])
        w.writeheader()
        for sid, r in sorted(rows.items(), key=lambda kv: -cnt[kv[0]]):
            r["count"] = cnt[sid]
            w.writerow(r)
    return path
