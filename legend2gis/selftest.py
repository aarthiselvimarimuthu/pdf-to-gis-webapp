"""Installation self-test: draws a small map PDF with a legend, converts it and checks the result."""
from __future__ import annotations

import os
import shutil
import tempfile

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore


def make_sample(path: str):
    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    red, blue, green, black = (0.9, 0.1, 0.1), (0.0, 0.3, 0.9), (0.2, 0.7, 0.2), (0, 0, 0)
    # --- map body: 12 valves, 3 water mains, 2 parks, 1 boundary without legend entry
    for i in range(12):
        x, y = 80 + (i % 4) * 90, 120 + (i // 4) * 110
        p.draw_circle((x, y), 4, color=black, fill=red, width=0.5)
    p.draw_polyline([(60, 100), (200, 140), (380, 120)], color=blue, width=1.5)
    p.draw_polyline([(60, 300), (220, 330), (400, 290)], color=blue, width=1.5)
    p.draw_polyline([(100, 420), (100, 560), (250, 600)], color=blue, width=1.5)
    p.draw_polyline([(260, 420), (380, 430), (390, 520), (270, 530), (260, 420)], color=green, fill=green, width=0.5)
    p.draw_rect(fitz.Rect(120, 620, 230, 700), color=green, fill=green, width=0.5)
    p.draw_polyline([(40, 60), (430, 60), (430, 740), (40, 740), (40, 60)], color=(0.5, 0.3, 0.1), width=0.8)
    # --- legend
    p.insert_text((460, 100), "LEGEND", fontsize=12)
    p.draw_circle((470, 125), 4, color=black, fill=red, width=0.5)
    p.insert_text((485, 129), "Valve", fontsize=9)
    p.draw_line((462, 150), (478, 150), color=blue, width=1.5)
    p.insert_text((485, 153), "Water Main", fontsize=9)
    p.draw_rect(fitz.Rect(462, 170, 478, 180), color=green, fill=green, width=0.5)
    p.insert_text((485, 178), "Park", fontsize=9)
    p.insert_text((460, 220), "Scale 1:1000", fontsize=8)
    doc.save(path)


def make_topology_sample(path: str):
    """Stacked fills (painted on top of each other), a narrow gap, crossing pipes, an undershoot and an
    overshoot - the typical topology problems of CourseVision / CAD exports."""
    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    rough, fair, bunk, pipe = (0.15, 0.45, 0.0), (0.6, 0.9, 0.0), (1.0, 1.0, 0.0), (0.0, 0.3, 0.9)
    # painting order: rough, fairway on top of it, bunker on top of the fairway
    p.draw_rect(fitz.Rect(60, 80, 400, 380), color=None, fill=rough, width=0)
    p.draw_polyline([(120, 120), (340, 140), (360, 300), (140, 330), (120, 120)], color=None, fill=fair, width=0)
    p.draw_circle((250, 220), 30, color=None, fill=bunk, width=0)
    # a fairway that should touch the rough but leaves a 0.8 pt gap
    p.draw_rect(fitz.Rect(400.8, 80, 430, 380), color=None, fill=fair, width=0)
    # pipes: crossing (needs a node), undershoot (0.6 pt short), overshoot (0.7 pt past)
    p.draw_line((60, 500), (400, 500), color=pipe, width=1.5)
    p.draw_line((200, 420), (200, 600), color=pipe, width=1.5)
    p.draw_line((300, 420), (300, 499.4), color=pipe, width=1.5)
    p.draw_line((350, 420), (350, 500.7), color=pipe, width=1.5)
    # legend
    p.insert_text((460, 100), "LEGEND", fontsize=12)
    for k, (c, lab) in enumerate([(rough, "Rough"), (fair, "Fairway"), (bunk, "Bunker")]):
        y = 120 + 22 * k
        p.draw_rect(fitz.Rect(462, y, 478, y + 10), color=None, fill=c, width=0)
        p.insert_text((485, y + 8), lab, fontsize=9)
    p.draw_line((462, 191), (478, 191), color=pipe, width=1.5)
    p.insert_text((485, 194), "Pipe", fontsize=9)
    doc.save(path)


def _topology_selftest(tmp: str, log) -> bool:
    from .pipeline import Options, run
    import pyogrio
    import shapely
    pdf = os.path.join(tmp, "topology_map.pdf")
    make_topology_sample(pdf)
    res = run(pdf, os.path.join(tmp, "out_topo"), Options(formats=["GPKG"], ocr="off", preview=False),
              log=lambda m: None)
    ok = True
    chk = res.pages[0].topo_check
    n_err = chk.total_errors if chk is not None else -1
    flag = "OK " if n_err == 0 else "BAD"
    ok &= n_err == 0
    log(f"  [{flag}] topology check: {n_err} error(s) (expected 0)")
    if chk is not None:
        for r in chk.rules:
            if r["errors"]:
                log(f"        {r['rule']}: {r['errors']}")
    gpkg = os.path.join(tmp, "out_topo", "topology_map.gpkg")
    polys = []
    for name, _ in pyogrio.list_layers(gpkg):
        if name in ("layer_styles", "Topology_Errors"):
            continue
        df = pyogrio.read_dataframe(gpkg, layer=name)
        polys += [g for g in df.geometry if g is not None and g.geom_type == "Polygon"]
    tot = sum(g.area for g in polys)
    uni = shapely.union_all(polys).area if polys else 0.0
    flag = "OK " if polys and abs(tot - uni) <= 1e-6 * max(uni, 1) else "BAD"
    ok &= flag == "OK "
    log(f"  [{flag}] stacked fills -> non-overlapping polygons (sum of areas {tot:.3f} = union {uni:.3f})")
    cl = res.pages[0].topo
    flag = "OK " if cl is not None and cl.arcs_smoothed >= 1 and not cl.smooth_skipped else "BAD"
    ok &= flag == "OK "
    log(f"  [{flag}] edges smoothed with topology kept ({cl.arcs_smoothed if cl else 0} edges, largest shift "
        f"{cl.smooth_max_shift if cl else 0:.3f} pt{'; ' + cl.smooth_skipped if cl and cl.smooth_skipped else ''})")
    # the rough is a rectangle: its 4 corners must still be there after smoothing
    rough = pyogrio.read_dataframe(gpkg, layer="Rough") if "Rough" in [n for n, _ in pyogrio.list_layers(gpkg)] else None
    corners_ok = False
    if rough is not None and len(rough):
        g = max(rough.geometry, key=lambda q: q.area)
        xs, ys = g.exterior.xy
        b = g.bounds
        have = {(round(x, 3), round(y, 3)) for x, y in zip(xs, ys)}
        corners_ok = all((round(x, 3), round(y, 3)) in have for x, y in
                         [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
    ok &= corners_ok
    log(f"  [{'OK ' if corners_ok else 'BAD'}] rectangle corners kept sharp after smoothing")
    flag = "OK " if cl is not None and cl.slivers_filled >= 1 else "BAD"
    ok &= flag == "OK "
    log(f"  [{flag}] 0.8 pt gap closed ({cl.slivers_filled if cl else 0} sliver(s) filled)")
    flag = "OK " if cl is not None and cl.undershoots_snapped >= 1 and cl.overshoots_trimmed >= 1 else "BAD"
    ok &= flag == "OK "
    log(f"  [{flag}] line undershoot snapped / overshoot trimmed "
        f"({cl.undershoots_snapped if cl else 0} / {cl.overshoots_trimmed if cl else 0})")
    return ok


def make_area_legend_sample(path: str):
    """CourseVision-like sheet: the legend shows only area swatches. Small bunkers, a thin cart path,
    outline strokes around areas and a dashed line hidden under the fills must NOT become points/lines."""
    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    rough, bunk, cart, grey = (0.15, 0.45, 0.0), (1.0, 1.0, 0.0), (0.61, 0.61, 0.61), (0.5, 0.5, 0.5)
    sh = p.new_shape()                                         # hidden construction line, painted first
    sh.draw_line((80, 230), (380, 230))
    sh.finish(color=grey, width=0.8, dashes="[4 3] 0")
    sh.commit()
    p.draw_rect(fitz.Rect(60, 80, 400, 380), color=None, fill=rough, width=0)
    for k in range(6):                                         # small bunkers
        x, y = 100 + 45 * k, 130 + 25 * (k % 3)
        p.draw_oval(fitz.Rect(x, y, x + 9, y + 6), color=None, fill=bunk, width=0)
    p.draw_rect(fitz.Rect(90, 300, 330, 302.2), color=None, fill=cart, width=0)     # thin cart path
    p.draw_rect(fitz.Rect(60, 80, 400, 380), color=(0, 0, 0), fill=None, width=0.6)  # outline stroke
    # two-column legend with tight rows (swatch 11 pt, row pitch 13.5 pt): every row must get only
    # its own swatch; 'Lake' and 'Greens' are not on the map -> empty layers
    lake, green = (0.0, 0.44, 1.0), (0.22, 0.66, 0.0)
    p.insert_text((430, 100), "Legend", fontsize=12)
    col1 = [(rough, "Rough"), (bunk, "Bunkers"), (lake, "Lake")]
    col2 = [(cart, "Cart Path"), (green, "Greens")]
    for x0, col in ((430, col1), (520, col2)):
        for k, (c, lab) in enumerate(col):
            y = 110 + 13.5 * k
            p.draw_rect(fitz.Rect(x0, y, x0 + 22, y + 11), color=c, fill=c, width=0.06)
            p.insert_text((x0 + 27, y + 9), lab, fontsize=10)
    doc.save(path)


def _area_legend_selftest(tmp: str, log) -> bool:
    from .pipeline import Options, run
    import pyogrio
    pdf = os.path.join(tmp, "area_legend_map.pdf")
    make_area_legend_sample(pdf)
    run(pdf, os.path.join(tmp, "out_area"), Options(formats=["GPKG"], ocr="off", preview=False), log=lambda m: None)
    gpkg = os.path.join(tmp, "out_area", "area_legend_map.gpkg")
    info = {}
    for name, gtype in pyogrio.list_layers(gpkg):
        if name != "layer_styles":
            info[name] = (str(gtype), pyogrio.read_info(gpkg, layer=name)["features"])
    not_poly = {k: v for k, v in info.items() if "Polygon" not in v[0] and k != "Topology_Errors"}
    ok = not not_poly
    log(f"  [{'OK ' if ok else 'BAD'}] area-only legend -> polygon layers only "
        f"({', '.join(f'{k}: {v[1]}' for k, v in sorted(info.items()))})")
    nb = info.get("Bunkers", ("", 0))[1]
    log(f"  [{'OK ' if nb == 6 else 'BAD'}] small bunkers as polygons: {nb} (expected 6)")
    nc = info.get("Cart_Path", ("", 0))[1]
    log(f"  [{'OK ' if nc == 1 else 'BAD'}] thin cart path as a polygon: {nc} (expected 1)")
    merged = [k for k in info if "_or_" in k]
    log(f"  [{'OK ' if not merged else 'BAD'}] each legend row read with its own swatch "
        f"(merged layers: {merged or 'none'})")
    want = {"Rough", "Bunkers", "Lake", "Cart_Path", "Greens"}
    missing = sorted(want - set(info))
    log(f"  [{'OK ' if not missing else 'BAD'}] one layer per legend item, also when not on the map "
        f"(missing: {missing or 'none'})")
    return ok and nb == 6 and nc == 1 and not merged and not missing


def _warp_selftest(tmp: str, log) -> bool:
    """12 GCPs with a non-linear distortion -> thin-plate spline; topology must stay clean."""
    import math
    from .pipeline import Options, run
    pdf = os.path.join(tmp, "topology_map.pdf")
    gcp = os.path.join(tmp, "warp_gcps.csv")
    with open(gcp, "w", encoding="utf-8") as fh:
        fh.write("pdf_x,pdf_y,world_x,world_y\n")
        for x in (40, 230, 420, 560):
            for y in (60, 380, 700):
                wx = 500000 + 0.5 * x + 3.0 * math.sin(y / 150.0)
                wy = 4000000 - 0.5 * y + 2.5 * math.cos(x / 120.0)
                fh.write(f"{x},{y},{wx:.4f},{wy:.4f}\n")
    res = run(pdf, os.path.join(tmp, "out_warp"), Options(formats=["GPKG"], ocr="off", preview=False, gcp=gcp,
                                                         epsg=32617, warp="auto"), log=lambda m: None)
    pr = res.pages[0]
    gr = pr.geo.gcp_report or {}
    tps = "spline" in str(gr.get("transform", ""))
    log(f"  [{'OK ' if tps else 'BAD'}] rubber sheet from 12 GCPs: {gr.get('transform', 'none')} "
        f"(affine RMS {gr.get('rms_affine', 0):.3f} m, check {gr.get('check_rms') or 0:.3f} m)")
    n_err = pr.topo_check.total_errors if pr.topo_check is not None else -1
    log(f"  [{'OK ' if n_err == 0 else 'BAD'}] topology after the non-linear warp: {n_err} error(s)")
    return tps and n_err == 0


def run_selftest(log=print) -> bool:
    from .pipeline import Options, run
    tmp = tempfile.mkdtemp(prefix="legend2gis_selftest_")
    try:
        pdf = os.path.join(tmp, "selftest_map.pdf")
        make_sample(pdf)
        res = run(pdf, os.path.join(tmp, "out"), Options(formats=["GPKG", "SHP", "GEOJSON"], ocr="off"),
                  log=lambda m: None)
        import pyogrio
        gpkg = os.path.join(tmp, "out", "selftest_map.gpkg")
        layers = {l[0]: pyogrio.read_info(gpkg, layer=l[0])["features"] for l in pyogrio.list_layers(gpkg)
                  if l[0] != "layer_styles"}
        want = {"Valve": 12, "Water_Main": 3, "Park": 2}
        ok = True
        for k, n in want.items():
            got = layers.get(k, 0)
            flag = "OK " if got == n else "BAD"
            ok &= got == n
            log(f"  [{flag}] {k}: {got} features (expected {n})")
        unk = {k: v for k, v in layers.items() if k.startswith("Unknown")}
        log(f"  [{'OK ' if unk else 'BAD'}] boundary without legend entry -> {unk or 'missing'}")
        ok &= bool(unk)
        log(f"  report: {res.report_html}")
        chk = res.pages[0].topo_check
        n_err = chk.total_errors if chk is not None else -1
        log(f"  [{'OK ' if n_err == 0 else 'BAD'}] topology check of the sample map: {n_err} error(s)")
        ok &= n_err == 0
        log("Area-only legend test:")
        try:
            ok &= _area_legend_selftest(tmp, log)
        except Exception as exc:
            import traceback
            log(traceback.format_exc())
            log(f"  [BAD] area-only legend test crashed: {exc}")
            ok = False
        log("Alignment (rubber sheet) test:")
        try:
            if not os.path.exists(os.path.join(tmp, "topology_map.pdf")):
                make_topology_sample(os.path.join(tmp, "topology_map.pdf"))
            ok &= _warp_selftest(tmp, log)
        except Exception as exc:
            import traceback
            log(traceback.format_exc())
            log(f"  [BAD] rubber sheet test crashed: {exc}")
            ok = False
        log("Topology test:")
        try:
            ok &= _topology_selftest(tmp, log)
        except Exception as exc:
            import traceback
            log(traceback.format_exc())
            log(f"  [BAD] topology test crashed: {exc}")
            ok = False
        log("SELF-TEST " + ("PASSED" if ok else "FAILED"))
        return ok
    finally:
        if os.environ.get("PDF2GIS_KEEP_SELFTEST") != "1":
            shutil.rmtree(tmp, ignore_errors=True)
