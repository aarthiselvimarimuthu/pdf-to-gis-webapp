<div align="center">

# 🗺️ PDF_to_GIS

**Turn any PDF map into clean, legend-driven GIS layers — with checked topology and smooth curves.**

Desktop app · command line · web app (**Legend2GIS Studio**)

![Python](https://img.shields.io/badge/python-3.9%E2%80%933.13-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/web-Flask-000000?logo=flask)
![GIS](https://img.shields.io/badge/output-GeoPackage%20%7C%20SHP%20%7C%20GeoJSON%20%7C%20KML-2fd6a8)
![Version](https://img.shields.io/badge/version-2.0.0-ffb547)

</div>

---

Maps often arrive as **PDFs**: CAD exports, GeoPDFs, golf-course property maps, even phone photos of
paper plans. Digitising them by hand takes hours.

**Legend2GIS reads the map's own legend** and writes **one GIS layer per legend item**, named after the
legend text and with the legend's geometry type and colour. Anything that is not in the legend goes to
`Unknown_Point` / `Unknown_Line` / `Unknown_Polygon` for review, so nothing is silently lost.

<!-- Add your own screenshots (use a demo / public map, not client data) -->
<p align="center">
  <img src="docs/screenshots/output_map.png" width="85%" alt="Legend2GIS Studio – output layers on the map">
</p>

## ✨ Features

| | |
|---|---|
| **Legend-driven layers** | Reads the legend (text + symbols, OCR when needed) → one layer per item; unknowns kept separately |
| **Any PDF type** | Vector PDFs, CAD exports, GeoPDFs, scanned maps and phone photos of paper plans |
| **GIS topology** | No overlaps (within and between layers), no gaps, no slivers, noded lines, snapped under/overshoots, re-checked on the written layers |
| **Smooth curves** | Natural curves with dense vertices; building corners stay sharp; neighbours stay matched |
| **Georeferencing** | GeoPDF coordinates, GCP files, scale bars / printed CRS; rubber-sheet alignment (polynomial / thin-plate spline) to an orthophoto with a leave-one-out accuracy check |
| **Outputs** | GeoPackage, Shapefile, GeoJSON, KML + QGIS styles, HTML / Excel / JSON QA report, confidence score per feature |
| **3 ways to use it** | Desktop window, command line, and the **Legend2GIS Studio** web app |

## 🌐 Legend2GIS Studio (web app)

A GIS-styled Flask website for the same converter:

1. **Upload** a PDF by drag & drop. Every page is previewed and the best map page is marked.
2. **Preview** the page in an interactive viewer (pan / zoom).
3. **Configure** formats, EPSG, GCP file, topology, gaps, smoothing and OCR.
4. **Convert** with a live progress overlay and log.
5. **Explore** the output on a built-in map viewer: layer list with colours and counts, show/hide,
   opacity, click a feature for its attributes, graticule, scale bar, coordinates, optional OSM / satellite basemap.
6. **Download** everything as one ZIP, or the QA report.

The map viewer is dependency-free (HTML5 canvas), so the site also works offline.

## 🚀 Quick start

**Windows (no admin rights needed)**

```bat
:: 1. install Python 3.9–3.13 (64-bit), then in the project folder:
1_SETUP.bat          :: creates .venv, installs requirements, runs the self-test
2_RUN_GUI.bat        :: desktop window
4_RUN_WEBSITE.bat    :: web app -> http://127.0.0.1:5000
```

**Any OS**

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_legend2gis.py --self-test                     # check the install
python run_legend2gis.py                                 # desktop window
python run_legend2gis.py map.pdf -o out --format GPKG,SHP,GEOJSON,KML
python run_web.py                                        # web app
```

Useful options: `--smooth 1.0` (rounder curves), `--gaps fill|slivers|off`,
`--gcp points.csv --warp auto|affine|poly2|tps`, `--epsg 32619`, `--ocr off`.
Full list: `python run_legend2gis.py --help` and the [user guide](docs/USER_GUIDE.md).

## 🔧 How it works

```
PDF ─► page analysis ─► legend & map region ─► legend symbols (text + OCR)
    ─► vector / raster feature extraction ─► legend matching + confidence
    ─► smoothing ─► topology (painting-order overlay, gap closing, line noding)
    ─► georeferencing (GeoPDF / GCP / rubber sheet) ─► export + topology re-check ─► QA report
```

- **Overlaps** are resolved in PDF painting order: an area drawn on top keeps the ground it covers, exactly as the map looks.
- **Topology** is verified again on the written layers (valid, no overlap, no gaps, noded lines, no undershoots, no duplicates). Any remaining issue is written to a `Topology_Errors` layer.

## 🧰 Tech stack

Python · PyMuPDF · Shapely / GEOS · GeoPandas · pyogrio · pyproj · NumPy / SciPy · OpenCV ·
RapidOCR (offline OCR) · Tkinter · Flask · HTML5 canvas

## 📁 Project structure

```
legend2gis/
├─ run_legend2gis.py      desktop + command line launcher
├─ run_web.py             web app launcher
├─ requirements.txt
├─ docs/USER_GUIDE.md     full manual (options, outputs, georeferencing, topology, QC)
└─ legend2gis/
   ├─ document.py  layout.py  legend.py  symbols.py   PDF & legend reading
   ├─ vector.py  raster.py  matching.py               feature extraction & matching
   ├─ topology.py                                     smoothing, topology cleaning & checker
   ├─ georef.py  export.py  report.py                 coordinates, outputs, QA report
   ├─ pipeline.py  cli.py  gui.py  selftest.py
   └─ web/                                            Legend2GIS Studio (Flask app, templates, viewer)
```

## ⚠️ Limits

- Positional accuracy equals the accuracy of the PDF drawing; scans are limited by their resolution.
- Without GeoPDF data or control points the output is in local (page) coordinates, by design.
- Very similar legend symbols are flagged for review rather than guessed.
- The web app has no user accounts. For internet use, run it behind HTTPS and a login.

## 📄 License

MIT. See [LICENSE](LICENSE).

---

<sub>Built by <b>YOUR NAME</b> · <a href="https://www.linkedin.com/in/YOUR-PROFILE">LinkedIn</a> · feedback and issues welcome.</sub>
