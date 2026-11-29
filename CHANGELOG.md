# Changelog

## 2.0.0 — Legend2GIS Studio (website)

- New Flask website `legend2gis/web` (start: `4_RUN_WEBSITE.bat`, `python run_web.py` or
  `python -m legend2gis.web`), GIS-styled dark cartographic theme.
- Upload by drag & drop -> page thumbnails (best map page marked) -> interactive preview of the input
  page (pan / zoom, page coordinates).
- All converter options in the browser (formats, EPSG, GCP / alignment links + warp, topology, gaps,
  smoothing strength, OCR, CAD names); conversion runs in the background with a progress overlay and
  the live log; cancel button.
- Output preview on a built-in canvas map viewer (no external libraries, works offline): legend layers
  and Unknown / QA layers with colours and counts, show / hide, zoom to layer, opacity, hover and click
  feature info, degree graticule, scale bar, map scale, cursor coordinates, north arrow, optional
  OpenStreetMap / Esri satellite basemap for georeferenced output.
- Downloads: everything as one ZIP, single files, QA report. Jobs are kept for 24 h (configurable).
- Uploads are checked (PDF signature, size limit), file names sanitised, job ids validated.

## 1.9.3 — smoothing that always applies, denser vertices on curves

Feedback: curved areas (bunkers, greens, fairways) still came out with sharp, straight-segment edges.
- Cause: the shared-edge smoothing rebuilt the whole coverage from smoothed edges and gave up for the
  whole page when that rebuild looked wrong anywhere -> output had the raw PDF outlines.
- New order: every area is smoothed into curves FIRST (Taubin filter, corners of rectilinear outlines
  such as buildings stay sharp), THEN the topology overlay runs. Overlaps between neighbours are
  resolved by PDF painting order and hairline gaps are closed - the same proven overlay as before - so
  shared edges are the smoothed edges and there is no step that can silently cancel smoothing.
  (With `--gaps off`, gaps narrower than the smoothing tolerance are still closed.)
- More vertices on curves (as requested): output keeps a vertex about every 0.15 pt on curves
  (s_5: median 134 -> 241 vertices per outline; s_4: 40 -> 93). Straight edges stay simple.
- Tested on s_4 / s_5: max shift from the PDF outline 0.28 pt; square / L-shaped buildings unchanged.

## 1.9.2 — Legend2GIS: smoothing never silently skipped, pointed tips rounded

Feedback (sample_input_01): edges still sharp in places.
- Cause 1: after smoothing, ONE area that changed 'too much' (typically a thin strip such as a cart
  path, whose size changes proportionally more) cancelled smoothing for the WHOLE page. Now only that
  area keeps its original edges; everything else is smoothed (up to 4 passes). Thin strips are judged
  against their outline length, so they are smoothed too.
- Cause 2: any turn > 60 deg between long straight edges was kept as a corner (meant for buildings), so
  pointed ends of grass strips stayed sharp. Now corners stay sharp only on RECTILINEAR outlines
  (>= 70 % of the turning at near-right angles: buildings, paved areas, square path ends). On s_5:
  1 of 792 organic areas keeps a corner (was 209 features with 457 frozen corners); 20 of 30 buildings
  keep theirs.
- The log now says how many edges were smoothed, or why smoothing was skipped.

## 1.9.1 — stronger, curve-like smoothing

Feedback: 1.9.0 smoothing was too weak - outlines still looked like polygons with slightly rounded
corners (corner cutting only acts close to each vertex and was capped at 0.6 pt; small bunkers were
excluded from smoothing).

- New smoothing kernel: densify + Taubin lambda|mu filter (smooths like a Gaussian but does not shrink
  shapes). The smoothing length adapts to how coarsely each outline was digitised (4 x the vertex step,
  between 1.5 and 6 x `--smooth`, at most 12 % of the edge - 20 % for small closed rings).
- Small areas are smoothed too (only areas < 0.5 x tol^2 or thinner than 0.3 x tol keep their edges).
- Unchanged: each shared edge is smoothed once (no overlaps / gaps), corners between long straight edges
  (buildings) stay sharp, line ends and network nodes never move.
- Measured on all 1 301 s_5 outlines: median shift 0.03 pt, max 0.28 pt; rings stay closed.

## 1.9.0 — smooth edges, orthophoto alignment, topology safety net (client feedback 24/11/2026)

### Feedback
1. Smoothness missing - edges must be smooth curves (standard GIS vectorisation).
2. Features must align with the orthophoto.
3. Topology must be clean (QGIS Topology Checker reported 'intersecting geometries' Rough/Fairways).

### Why
- CourseVision draws areas as straight-line polylines (s_5: ~98 000 line segments, 15 curves; median step
  0.27 pt = metres on the ground, 19 % of vertices turn > 20 deg) -> zig-zag edges at orthophoto scale.
- A GeoPDF's georeferencing was used as-is; a GCP file was IGNORED for GeoPDFs, and only an affine
  transform existed - the local distortion of a printed map cannot be removed that way.

### New
- Topology-preserving smoothing (`--smooth PT`, default 0.6; GUI *Smooth edges*): the area coverage is
  cut into edges between junctions, every shared edge is smoothed ONCE (bounded Chaikin corner cutting,
  as QGIS *Smooth*), faces are rebuilt and given back to their areas - neighbours keep identical edges.
  Corners between long straight edges (buildings, square path ends) stay sharp; small / thin areas keep
  their edges; network nodes and line ends never move. Measured on all 1 301 s_5 outlines: median shift
  0.014 pt, max 0.26 pt; vertices turning > 20 deg: 19 % -> 3.6 %. Raster-traced lines are smoothed
  too (vector lines with `--smooth-lines`).
- Orthophoto alignment: rubber sheet on top of the affine fit (`--warp auto|affine|poly2|tps`; auto =
  thin-plate spline with >= 10 points, 2nd-order polynomial with >= 6). For GeoPDFs the GCP file is now
  used as ALIGNMENT LINKS (`from_x,from_y,to_x,to_y` in the output CRS, or a QGIS .points file / PDF
  points). The report shows a leave-one-out check error per point (an honest accuracy figure). The warp is
  evaluated with a fixed summation order, so a shared vertex always gets bit-identical coordinates.
- Topology safety net: the polygon overlay retries on coarser precision grids if GEOS fails; after the
  coordinate transform the written layers are checked again and, if any polygon error is left,
  repaired in output coordinates and re-checked.
- Self-test: smoothing with 0 topology errors and sharp rectangle corners; 12-GCP rubber sheet with 0
  topology errors after the non-linear warp.

## 1.8.2 — legend rows read correctly; output layers = legend items + Unknown_*

### Problem (Casa de Campo - Teeth of the Dog, s_5)
Output layers were named `Approaches_or_Greens_or_Tees`, `Pajon_or_Guinea_Grass_or_Guayiga` ... and were
points. Each legend row had picked up the swatches of the rows above and below it (row band taller
than the row pitch), so every row looked like a 3-colour point symbol and neighbouring rows were
declared 'identical symbols' and merged.

### Fixed
- Legend: every row gets exactly ONE symbol - the one beside its own label; a swatch is never shared
  by two rows (stacked swatches are separated, the closest one to the label is kept).
- Output: one layer per legend item, always - items not found on the map are written as empty layers
  with the right geometry type, so the layer list always mirrors the PDF legend. Everything not in the
  legend is in `Unknown_Point` / `Unknown_Line` / `Unknown_Polygon`.
- Gap-fill polygons (enclosed empty areas) now go to `Unknown_Polygon` (category *Topology gap fill*)
  instead of a separate `Unclassified_Area` layer.
- Self-test: two-column legend with tight rows and items that are not on the map.

## 1.8.1 — area-only legends give polygons only

### Problem (Casa de Campo / CourseVision property maps)
The legend draws every item as a coloured area swatch, but the output contained point layers (coloured
squares) and lines. The swatches were read as square *point* symbols (the size test depends on the label
text height, which is unreliable when labels come from OCR), so small areas (bunkers, tees) became
points and thin areas (cart paths, narrow strips) became centre-lines; outline strokes and lines hidden
under the fills were written as lines too.

### Fixed
- Legend: uniform solid rectangular swatches (>= 3 entries of the same size, at least half of the legend)
  are area items, independent of the text height.
- Legend with areas only: a fill is never written as a point or a centre-line (small and thin fills are
  polygons); outline strokes that run along area boundaries are not written as lines (any colour).
- Any legend: line work and point symbols painted *before* opaque areas that completely cover them are not
  visible on the map and are dropped; fully transparent objects are ignored.
- Things that really are not in the legend still go to `Unknown_Point` / `Unknown_Line` /
  `Unknown_Polygon` (only multi-part symbols can become unknown points when the legend has no point items).
- Self-test: an area-only legend sheet (small bunkers, thin cart path, outline strokes, hidden dashed line)
  must give polygon layers only.

## 1.8.0 — GIS topology (0 topology errors) + scans/phone photos

### Why
1.7 exported every PDF fill as drawn. PDF maps paint areas on top of each other (CourseVision property
maps: rough, then fairway, then green, then bunker), so 23–29 % of the mapped area on the sample sheets
was covered two or more times → overlap errors between and inside layers; neighbouring areas did not
share vertices (gaps / slivers), and line work was not noded (crossings without a vertex,
undershoots, overshoots). The sample photos of paper plans (beige paper, shadows) were read as almost
100 % "ink" because only near-white pixels counted as background.

### New
- `legend2gis/topology.py`: one planar overlay of all filled areas, resolved in PDF painting order (top-most
  area wins = the map as seen); narrow gaps and slivers closed into the neighbour with the longest
  shared edge; enclosed empty areas → `Unknown_Polygon`, category *Topology gap fill* (`--gaps fill|slivers|off`); sliver
  fragments merged; container layers (property/site boundary) kept whole.
- Lines: overshoots trimmed, undershoots snapped, end points joined, every layer noded (shared vertex at
  crossings / touches), overlapping duplicates removed, self-crossings split, shared vertex where a line
  ends on another layer's line. Duplicate points removed.
- Final topology check on the written layers (valid, no overlap, no gaps, no degenerate polygons,
  simple lines, no overlapping lines, noded intersections, no undershoots, no duplicate points);
  result in REPORT.html / .xlsx / .json; `Topology_Errors` layer only when something is left.
- Options: GUI *Clean topology* + *Gaps*; CLI `--no-topology --gaps --gap-width --min-area --snap
  --container-layers`.
- Self-test: second generated map with stacked fills, a 0.8 pt gap, crossing pipes, an undershoot and
  an overshoot — must give 0 topology errors.
- Raster/scans: background measured against the local paper colour on toned / photographed sheets;
  neat-line frame / sheet edge detected so everything outside the drawing is ignored.

### Changed
- Export no longer keeps only the largest part of a repaired geometry (that silently opened gaps);
  all parts are written.
- Features carry their PDF painting order (`z`) through matching so the overlay can use it.

## 1.7.0 — generic legend-driven engine (replaces pdf_legend_to_gpkg v1.6)

### Why
v1.6 worked only for one irrigation sheet: a fixed `RULES` table listed every legend label, CAD layer
name and colour, plus hand-written symbol classifiers (Toro sprinkler heads, valves, smart hubs).
Any other client PDF produced nothing useful. v1.7 learns everything from the PDF being processed.

### New
- **Dynamic legend reading**: title or structure based, multi-line labels, section headings,
  multi-column legends, symbol variants ("by colour" rows), identical-symbol detection.
- **Symbology analysis** from the vector paint operations: exact colours, opacity, stroke width,
  dash / dash-dot pattern, fill vs outline, hatch, marker shape and size.
- **Geometry classification** from the legend symbol, checked against the map (closed networks →
  polygons; closed outlines without fill → polygons, not lines).
- **Map feature extraction for all common PDF writers**: strokes, AutoCAD wide polylines
  (triangle strips), exploded dashes, fills with holes, Ghostscript triangulated areas, point
  symbols assembled from parts; neat lines, title boxes, callouts, leader lines, north arrow, scale
  bar, logos and white knock-out masks excluded.
- **Symbol matching**: rotation-invariant shape comparison (scale-independent rendering, circle
  framing for part-circle heads, radial/angular/symmetry descriptors) + exact vector colours;
  colour-variable legend items compare colour structure instead of hue; CAD layers as evidence.
- **Unknown handling**: `Unknown_Point / Unknown_Line / Unknown_Polygon` with `style_id`,
  closest legend guess, confidence and reason; repeated unknown symbols detected as points;
  `STYLE_GROUPS.csv` + `--style-names` to name them; optional `CAD_<layer>` naming.
- **Four status classes** per feature + `conf`, `conf_name`, `conf_geom`, `review`, `review_why`.
- **Text recovery**: offline OCR (RapidOCR) for fonts without a Unicode map, text drawn as vector
  outlines (glyph detection) and scanned pages; map labels attached to points/polygons.
- **Raster (scanned) maps**: legend from colour patches next to OCR labels, colour segmentation in
  CIE Lab, polygon contours with holes, skeleton line tracing, symbol template matching.
- **Georeferencing**: GeoPDF (`/VP /Measure /GEO`, image measures, legacy `/LGIDict`), CAD viewport
  scale cross-checked with the printed scale, printed scale (`1:1800`, `1" = 175'`), CRS/datum/zone
  read from the sheet (suggestion only), GCP files (QGIS `.points`, CSV, GeoPackage) with per-point
  residuals. Local output never gets a fake CRS. KML only when georeferenced.
- **Page handling**: best map page chosen automatically, `--all-pages`, rotated pages (results are
  identical whatever the /Rotate value).
- **Report**: HTML (preview, legend table, layers, coordinates, validation, review list), XLSX, JSON.
- **Validation**: geometry repair, duplicate removal, every written file re-opened and counted.
- **GUI**: Analyse → review/edit legend (geometry, name, skip) → Extract; results and report links.
- **CLI**: `--analyze-only`, `--legend`, `--style-names`, `--cad-names`, `--gcp-space`, `--self-test`.
- Windows launchers: `1_SETUP.bat` (private `.venv`, no admin), `2_RUN_GUI.bat`,
  `3_CONVERT_DROPPED_PDF.bat` (drag & drop).

### Fixed
- **GCP source-space auto-detection (cause of the remaining position error in 1.0.3).**
  The old test fitted an affine transform for "PDF points" and for "local metres" and kept the
  lower RMS — but both fits are mathematically identical, so the choice was random and could shift
  the whole output by hundreds of metres (≈ 400 m on the London Hunt sheet). The source space is now
  chosen from the position of the control points and the scale of the fit; the report states which
  space was used.
- GCP CRS read from the `.points` header is normalised to its EPSG code.
- GeoJSON written in WGS84 (RFC 7946) when georeferenced; local GeoJSON written without a CRS.
- Malformed GCP rows are skipped and counted instead of stopping the run.

### Tested on
- London Hunt irrigation as-built (AutoCAD Map 3D, 60 CAD layers, 40 legend items, ~80 k objects,
  23-point GCP file) – lines/valves match v1.6 counts; sprinkler families within ~10 %.
- Casa de Campo property map (CourseVision, Type3 fonts without Unicode → OCR, 18 area legend items)
  – 992 of 994 features matched; *Greens* / *Nursery* share one symbol → `Greens_or_Nursery`.
- Jupiter Country Club as-built (Ghostscript, 537 k triangles, text as outlines, no legend) –
  glyphs removed, printed scale 1" = 175' read, all features to Unknown_* with style groups.
- Image-only version of Casa de Campo (raster workflow), rotated page, synthetic GeoPDF,
  multi-page PDF, generated self-test map.
