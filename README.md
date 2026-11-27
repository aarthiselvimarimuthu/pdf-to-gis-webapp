# Legend2GIS — v2.0.0

## Legend2GIS Studio — the website

A GIS-styled web app for the same converter (Flask). Double-click **`4_RUN_WEBSITE.bat`**
(or run `python run_web.py`) and the browser opens at <http://127.0.0.1:5000>.

1. **Upload** a PDF map (drag & drop). Every page is previewed; the best map page is marked *MAP*.
2. **Preview** the page on an interactive viewer (pan, zoom, page coordinates).
3. **Configure** formats, EPSG, GCP / alignment-link file, topology, gaps, smoothing, OCR.
4. **Convert** — a progress overlay and the live log show every step.
5. **Explore** the output layers on the map: legend layers and *Unknown / QA* layers with colours and
   counts, show / hide, opacity, click a feature for its attributes, graticule, scale bar, coordinates,
   optional OpenStreetMap / satellite basemap (georeferenced output, needs internet).
6. **Download** everything as one ZIP, single files, or open the QA report.

Options: `--host 0.0.0.0` (other computers on your network), `--port 8080`, `--keep-hours 48`
(jobs are deleted after this), `--max-mb 300` (largest upload), `--jobs-dir D:\L2G_jobs`.
Uploads and results stay on the computer running the server. For use on the internet put it behind
HTTPS and a login (e.g. a reverse proxy) — the app itself has no user accounts.


Converts PDF maps from any client into GIS layers. It reads the **legend of the PDF itself**,
works out what each legend symbol looks like (colour, line width, dash pattern, fill, hatch,
marker shape, transparency) and whether it is a **point, line or polygon**, finds those symbols on
the map, and writes one layer per legend item. Anything it cannot identify is kept in
`Unknown_Point` / `Unknown_Line` / `Unknown_Polygon` with a confidence score and a reason — nothing
is silently dropped.

Nothing is hard-coded: no feature names, colours, layer names or sheet layouts. The same program
handles CAD exports (AutoCAD / Map 3D with CAD layers), GIS print maps, Ghostscript-flattened
PDFs, maps whose text is drawn as outlines, fonts without a Unicode map, and scanned (image-only)
maps.

Output: **GeoPackage** (all layers in one file, QGIS styles embedded), **Shapefile**, **GeoJSON**,
**KML**, plus an **HTML / Excel / JSON report** and a preview image.

---

## 1. Install (once, no admin rights needed)

1. Install **Python 3.9 – 3.13 (64-bit)** from <https://www.python.org/downloads/windows/>
   — choose *Install for me only* and tick **Add python.exe to PATH** and **tcl/tk**.
2. Unzip `legend2gis.zip`, e.g. to `C:\Tools\legend2gis\`.
3. Double-click **`1_SETUP.bat`**. It creates a private environment in `C:\Tools\legend2gis\.venv\`,
   installs the packages from `requirements.txt` (needs internet once, ~5 min) and runs a self-test
   that must end with `SELF-TEST PASSED`.
   *Behind a company proxy:* open a command prompt in the folder, run
   `set HTTPS_PROXY=http://proxy:port`, then `1_SETUP.bat`.

## 2. Run

| How | What to do |
|---|---|
| **Window (recommended)** | Double-click **`2_RUN_GUI.bat`** |
| **Drag & drop** | Drop one or more PDFs on **`3_CONVERT_DROPPED_PDF.bat`** → GPKG + SHP + GeoJSON next to each PDF |
| **Command line** | `.venv\Scripts\python.exe run_legend2gis.py map.pdf -o out --format GPKG,SHP,GEOJSON,KML` |

### In the window
1. **PDF map** → choose the file. The output folder defaults to `<pdf name>_GIS` next to it.
2. Click **Analyse PDF**. The *Legend* tab shows every legend entry with the geometry it was given
   and a confidence. Correct anything before extracting:
   double-click **Geometry** (Point → Line → Polygon), **Legend label** (rename), **Use** (skip).
   If the sheet prints a CRS or scale (e.g. *NAD83 CSRS Zone 17 North*, *1:1800*), it is shown
   under *Georeferencing*.
3. Tick the output formats. Optional: GCP file + EPSG (see §4).
4. Click **Extract ▶**. When it finishes, the *Results* tab lists every layer; **Open report** shows
   the extraction report.

## 3. What you get (output folder)

| File | Content |
|---|---|
| `<pdf>.gpkg` | All layers in one GeoPackage, symbology embedded (opens styled in QGIS) |
| `<pdf>_SHP\*.shp` | One Shapefile per layer (+ `.prj` when georeferenced, `.cpg` UTF-8, `.qml` style) |
| `<pdf>_GEOJSON\*.geojson` | One GeoJSON per layer (WGS84 lon/lat when georeferenced, RFC 7946) |
| `<pdf>_KML\*.kml` | Only when georeferenced (KML must be lon/lat) |
| `REPORT.html` | The extraction report — open this first |
| `REPORT.xlsx`, `REPORT.json` | Same content as tables / machine-readable |
| `PREVIEW_page1.png` | Extracted features drawn over the faded PDF page |
| `LEGEND_ENTRIES.json` | How the legend was interpreted (editable, see §7) |
| `STYLE_GROUPS.csv` | One row per unknown symbology — name them and re-run (see §7) |
| `Unknown_Polygon` with category *Topology gap fill* | Empty areas enclosed by mapped areas (see §5) |
| `Topology_Errors` layer | Only if the final topology check found something (normally absent) |

### Attribute table (same in every format, Shapefile-safe names)

| Field | Meaning |
|---|---|
| `name`, `legend`, `category` | Feature name / original legend text / legend section heading |
| `geom_type` | Point, Line, Polygon |
| `status` | `KNOWN`, `KNOWN_NAME_UNCERTAIN_GEOM`, `UNKNOWN_NAME_KNOWN_GEOM`, `UNKNOWN`, `KNOWN_AMBIGUOUS` |
| `conf`, `conf_name`, `conf_geom` | Overall confidence, legend-match confidence, geometry confidence (0–1) |
| `review`, `review_why` | 1 = check this feature by hand, and why |
| `best_guess` | For unknowns: closest legend item and its score |
| `stroke`, `fill`, `line_w`, `dashed`, `opacity` | Symbology read from the PDF |
| `sym_shape`, `sym_size`, `sym_color` | Point symbol shape / size (pt) / colour (e.g. nozzle colour) |
| `cad_layer` | CAD layer (PDF optional content group) the object came from |
| `style_id` | Stable id of the symbology — groups unknown features |
| `label` | Nearest map label (e.g. sprinkler number) |
| `length`, `area`, `units` | In output units (metres when scaled/georeferenced) |
| `method`, `src_pdf`, `page`, `n_objects` | Vector / raster-cv, source PDF, page, PDF objects used |

## 4. Coordinates and georeferencing

The tool never invents a CRS. It uses, in this order:

1. **GeoPDF georeferencing** inside the PDF → real-world coordinates directly.
2. **Your control points** (GCP file) → real-world coordinates.
3. **CAD viewport scale** (AutoCAD PDFs) → *local* metres, cross-checked against a printed `1:xxxx`.
4. **Scale printed on the sheet** (`1:2500`, `1" = 175'`) → *local* metres.
5. Nothing → PDF points (1/72 inch), clearly reported as **UNREFERENCED**.

Local output has **no CRS on purpose**. To put it on the map:

1. Run the tool once without GCPs.
2. In QGIS: *Layer ▸ Georeferencer*, open a layer of the output GeoPackage, add ≥ 3 control points
   on features you can see on a basemap (more = better), choose the target CRS, and
   *Save GCP points as…* (`.points`).
3. Run again with **GCP file** = that `.points` file. The CRS is taken from the file header
   (or type an EPSG code). KML/GeoJSON are then written in WGS84.

The report lists every control point's residual. Accepted GCP files: QGIS `.points`
(`mapX,mapY,sourceX,sourceY,enable`), CSV with `local_x,local_y,world_x,world_y` or
`pdf_x,pdf_y,world_x,world_y`, and QGIS GCP GeoPackages. The source space (tool output, PDF
points, raster pixels) is detected automatically — or set *GCP source*.

> **Important fix in v1.7:** in v1.6 (internal 1.0.3) the automatic choice between "PDF points" and
> "local metres" for QGIS `.points` files compared fit errors that are mathematically identical for
> an affine transform, so it could pick the wrong space and shift the whole output by hundreds of
> metres (≈ 400 m on the London Hunt sheet). v1.7 decides from where the control points lie and
> from the scale of the fit. Re-run older jobs that used GCPs.

## 5. Topology (new in v1.8) — 0 topology errors

Every run now cleans the geometry so it follows the usual GIS topology rules, then **re-opens the
written layers and checks them**. The result is shown in `REPORT.html` (*Topology* card, *topology errors*
tile) and in `REPORT.xlsx` (*Topology* sheet). If anything is left, the locations are written to a
`Topology_Errors` point layer — on a normal run there is none.

| Rule | How it is achieved |
|---|---|
| Polygons must be valid | self-intersections / bad holes repaired; parts kept (nothing silently dropped) |
| Polygons must not overlap (within **and** between layers) | one planar overlay of all filled areas; every piece of ground goes to the area **painted on top** in the PDF (CourseVision: bunker over green over fairway over rough) — i.e. the map exactly as it looks |
| Polygons must not have gaps | slivers / gaps narrower than *gap width* (2 pt ≈ 0.7 mm on paper) go to the neighbour sharing the longest edge; larger empty areas completely enclosed by mapped areas go to `Unknown_Polygon` with category *Topology gap fill* (flagged `review` = 1) |
| No sliver fragments | thin remnants of a lower area peeking out from under an upper one are merged into the neighbour |
| Shared boundaries | neighbours are built from the same overlay faces, so common edges have identical vertices (also after georeferencing — the transform is affine) |
| Lines valid / simple | self-crossing lines split at the crossing |
| Lines must not overlap | duplicate / overlapping line work removed |
| Proper intersections | lines of a layer get a shared vertex where they cross or touch; a line ending on another layer's line (lateral → mainline) gets a shared vertex there |
| No undershoots / overshoots | line ends < *snap* (1 pt) short of a line are snapped onto it; ends running < 1 pt past a line are trimmed back |
| Points | duplicates in a layer removed |

**Container layers.** An outline-only area that encloses most of the other areas (property / site
boundary) is not cut into pieces: it stays whole and is only checked for overlaps inside its own
layer. Name such layers yourself with `--container-layers Property_Boundary`.

Options (GUI: *Options* card; command line):

| Option | Default | Meaning |
|---|---|---|
| `--gaps fill\|slivers\|off` | `fill` | enclosed empty areas → `Unknown_Polygon` / only close slivers / keep all gaps |
| `--gap-width PT` | 2.0 | gaps narrower than this are closed |
| `--min-area PT2` | 1.0 | polygon fragments smaller than this are merged into a neighbour |
| `--snap PT` | 1.0 | line under/overshoot tolerance |
| `--container-layers A,B` | – | polygon layers that enclose others (not cut) |
| `--smooth PT` | 0.6 | smoothing tolerance (0 = off); shared edges smoothed once |
| `--smooth-lines` | off | also smooth vector lines (raster-traced lines always) |
| `--warp auto\|affine\|poly2\|tps` | auto | GCP / alignment-link correction |
| `--no-topology` | – | write the geometry exactly as extracted (old behaviour) |

The self-test (`1_SETUP.bat` / `--self-test`) now also draws a map with stacked fills, a narrow gap,
crossing pipes, an undershoot and an overshoot, and must report **0 topology errors**.

**Smooth curves (v2.0.0):** every area is smoothed into natural curves (dense vertices on curves,
about one every 0.15 pt) before the topology overlay, which then removes any overlap or hairline gap
between neighbours — so the result is smooth *and* topologically clean. Corners of rectilinear outlines
(buildings, paved areas, square path ends) stay sharp; edges move by at most ~0.3 pt. `--smooth 0.6`
(PDF points, default; larger = smoother, 0 = off).

**Aligning to an orthophoto (v1.9):** a PDF map is never exactly true to the ground. To fit an
orthophoto, open the first result and the orthophoto in QGIS and note pairs of points: where a sharp
feature (bunker tip, path corner, building corner) is in the result -> where it is on the orthophoto.
Save them as CSV `from_x,from_y,to_x,to_y` (output CRS) — or as a QGIS Georeferencer `.points` file —
and run again with it as *GCP file*. 6+ well spread pairs give a polynomial correction, 10+ a
thin-plate-spline rubber sheet (`--warp`). The report lists, for every pair, the error when that pair is
left out (*check*) — the honest accuracy figure. For PDFs that are not georeferenced, the normal GCP
file (`pdf_x,pdf_y,world_x,world_y` or `.points`) gets the same rubber sheet with 6+ points.

**Output layers mirror the legend (v1.8.2):** the legend of the PDF is read every time; there is one
output layer per legend item (named after the legend text, geometry from the legend symbol) — also
when the item is not found on the map (empty layer) — plus `Unknown_Point` / `Unknown_Line` /
`Unknown_Polygon` for everything that is not in the legend. Each legend row is read with its own
symbol only, so neighbouring rows are never merged into `A_or_B` layers. (`A_or_B` layers appear only
when two legend items really use the identical symbol.)

**Legends with area swatches only (v1.8.1):** when every legend item is an area swatch (CourseVision
property maps), the output contains **polygon layers only** for the legend items: small areas
(bunkers, tees) and thin areas (cart paths) stay polygons, outline strokes around areas are not written
as lines, and lines/symbols hidden under areas painted on top are dropped. Anything that is really not
in the legend goes to `Unknown_Point` / `Unknown_Line` / `Unknown_Polygon`. If a legend item still gets
the wrong geometry, change it in the *Legend* tab (double-click *Geometry*) before *Extract*.

**Scans and phone photos (v1.8):** the paper no longer has to be white. Toned / photographed sheets
(beige blueprints, shadows, uneven light) are compared with the local paper colour, and the sheet's
neat-line frame is detected so tape, neighbouring sheets and the table around a photo are ignored.

## 6. How it works (12 steps)

1. **Input** – PDF, page auto-selected (`--page` / `--all-pages` to override).
2. **PDF analysis** – vector objects, raster images, text layer quality, CAD layers (OCG),
   page rotation. Unreadable fonts and text drawn as outlines are recovered with offline OCR.
3. **Map & legend detection** – legend = title (*Legend/Key/Leyenda/Légende…*) or a column of
   labels with a symbol to their left; map = CAD viewport or the densest drawing area; title boxes,
   callout labels, leader lines, north arrow, scale bar, logos and the sheet frame are excluded.
4. **Legend extraction** – labels (multi-line), section headings, all symbol parts of each row,
   multi-column legends, symbol variants (e.g. "by colour" rows with several colours).
5. **Symbology analysis** – colours (exact from the PDF), opacity, width, dash/dash-dot pattern,
   fill vs outline, hatch, marker shape, size.
6. **Geometry classification** – patch → polygon, stroke sample → line, compact marker → point;
   then checked against the map (closed networks become polygons, outline-only closed boundaries are
   polygons, not lines).
7. **Feature extraction** – strokes, AutoCAD wide-polyline triangle strips (centre-lines),
   exploded dashes re-joined, fills with holes, tessellated (triangulated) areas dissolved,
   point symbols assembled from their parts. Scanned maps: colour segmentation, contour tracing,
   skeletonised lines, template matching.
8. **Feature classification** – tolerant colour matching (CIE ΔE), width, dash pattern, fill,
   and for symbols a rotation-invariant shape comparison; CAD layers used as supporting evidence.
9. **Unknown features** – kept in Unknown_* layers with their symbology (`style_id`), closest
   legend guess, confidence and review reason. Legend items with identical symbols are put in
   one `A_or_B` layer instead of guessing.
10. **GIS layers** – one per legend item and geometry type, clean names, original text kept.
11. **Export** – GPKG / SHP / GeoJSON / KML with QGIS styles.
12. **Topology, validation & report** – overlaps / gaps / slivers removed, lines noded and snapped
    (§5), written layers re-checked against the topology rules, every written file re-opened and
    counted; HTML/XLSX/JSON report.

## 7. Correcting and re-using results

* **Legend corrections without the window:** run with `--analyze-only`, edit `geom` / `label` /
  `skip` in `LEGEND_ENTRIES.json`, run again with `--legend LEGEND_ENTRIES.json`.
* **Sheets without a legend:** fill the `name` column of `STYLE_GROUPS.csv` and run again with
  `--style-names STYLE_GROUPS.csv` (GUI: *Style names*). The ids are stable for the same symbology,
  so one table can be reused for a whole set of sheets from the same client.
* **CAD PDFs:** *Name unknown features after PDF CAD layers* (`--cad-names`) writes unknowns to
  `CAD_<layer>` layers instead of Unknown_*.

## 8. Command line reference

```
python run_legend2gis.py map.pdf [-o OUT] [--format GPKG,SHP,GEOJSON,KML] [--page N | --all-pages]
                     [--gcp file.points] [--epsg 32617] [--gcp-space auto|local|pdf|pdf_user|pixel_neg]
                     [--ocr auto|off|force] [--cad-names] [--style-names STYLE_GROUPS.csv]
                     [--legend LEGEND_ENTRIES.json] [--analyze-only] [--no-preview]
                     [--gaps fill|slivers|off] [--gap-width PT] [--min-area PT2] [--snap PT]
                     [--container-layers A,B] [--no-topology] [--smooth PT] [--smooth-lines]
                     [--warp auto|affine|poly2|tps]
python run_legend2gis.py --self-test
```

## 9. Checking the result (QC)

Open `REPORT.html`. The *topology errors* tile must be **0**. Check, in this order: the preview (do the coloured features sit on the map?),
the legend table (every entry found? geometry right?), the coordinates section (status, scale,
GCP residuals), then the *review* list. In QGIS, filter `"review" = 1` and work through
`review_why`. Typical reasons: weak symbol match, two legend items with identical symbols,
closed line kept as line, symbol larger than usual (two symbols overlapping), colour not in legend.

## 10. Limits (honest)

* Positional accuracy equals the PDF drawing accuracy; scanned maps are limited by resolution.
* Without GeoPDF data or control points the output is local — by design.
* Very similar legend symbols (same shape, close colours) are flagged rather than forced.
* OCR quality depends on print quality; OCR confidence lowers `conf_name`.
* Heavy sheets (500 000+ objects) take 2–3 minutes, mostly OCR of outlined text (`--ocr off` is faster
  but then map labels and the printed scale are not read).

## 11. Project structure

```
legend2gis\
  1_SETUP.bat  2_RUN_GUI.bat  3_CONVERT_DROPPED_PDF.bat  run_legend2gis.py  requirements.txt
  legend2gis\
    document.py   step 1-2  PDF/page analysis, vector objects, text recovery, OCR glue
    ocr.py        offline OCR (RapidOCR / ONNX)
    layout.py     step 3    legend block, map region, layout & annotation elements
    legend.py     step 4-6  legend entries, symbology, geometry type
    symbols.py              symbol rendering + shape/colour descriptors
    vector.py     step 7    vector geometry reconstruction
    raster.py     step 7    computer-vision extraction for scanned maps
    matching.py   step 8-9  legend matching, confidence, unknowns
    georef.py               GeoPDF, scale, CRS text, GCP transform
    export.py     step 10-11 layers, GPKG/SHP/GeoJSON/KML, QGIS styles
    topology.py   step 12   GIS topology cleaning (overlay, gaps, line noding) + rule checker
    report.py     step 12   validation, HTML/XLSX/JSON report, preview
    web/          Legend2GIS Studio website (Flask app, templates, CSS, canvas map viewer)
    pipeline.py   orchestration     gui.py  window     cli.py  command line     selftest.py
```
#   p d f - t o - g i s - w e b a p p  
 