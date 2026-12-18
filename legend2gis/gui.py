"""Desktop GUI (tkinter - ships with Python on Windows).

Flow:  1 choose PDF  ->  2 Analyse (legend shown, editable)  ->  3 Extract  ->  open report / folder.
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import traceback
from typing import Optional

from . import __app_name__, __version__
from . import ocr as ocrmod
from .common import LINE, POINT, POLYGON
from .pipeline import Cancelled, Options, analyse, run

GEOM_CYCLE = [POINT, LINE, POLYGON]


def _open(path: str):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


class App:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.title(f"{__app_name__}  v{__version__}")
        self.root.geometry("1240x790")
        self.root.minsize(1040, 700)
        self.q: "queue.Queue" = queue.Queue()
        self.cancel_flag = threading.Event()
        self.busy = False
        self.analysed = None           # (doc, summaries, map_pages, page_results) for the current PDF
        self.analysed_pdf = ""
        self.result = None
        self.overrides = {}
        self._style()
        self._build()
        self.root.after(80, self._pump)

    # ------------------------------------------------------------------ look
    def _style(self):
        ttk = self.ttk
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        base = ("Segoe UI", 10) if sys.platform.startswith("win") else ("Helvetica", 10)
        self.font = base
        bg, card, ink, sub, accent = "#f5f5f7", "#ffffff", "#1d1d1f", "#6e6e73", "#0a66d8"
        self.colors = dict(bg=bg, card=card, ink=ink, sub=sub, accent=accent)
        self.root.configure(bg=bg)
        st.configure(".", font=base, background=bg, foreground=ink)
        st.configure("Card.TFrame", background=card)
        st.configure("Card.TLabel", background=card)
        st.configure("Card.TCheckbutton", background=card)
        st.configure("Card.TRadiobutton", background=card)
        st.configure("Sub.TLabel", background=card, foreground=sub, font=(base[0], 9))
        st.configure("H1.TLabel", background=bg, font=(base[0], 17, "bold"))
        st.configure("H1sub.TLabel", background=bg, foreground=sub)
        st.configure("H2.TLabel", background=card, font=(base[0], 11, "bold"))
        st.configure("Accent.TButton", background=accent, foreground="white", padding=(16, 7), borderwidth=0)
        st.map("Accent.TButton", background=[("disabled", "#9bbbe6"), ("pressed", "#0853b0"), ("active", "#0b5cc2")])
        st.configure("TButton", padding=(10, 4))
        st.configure("Small.TButton", padding=(2, 0))
        st.configure("Treeview", rowheight=24, font=base)
        st.configure("Treeview.Heading", font=(base[0], 9, "bold"))
        st.configure("Status.TLabel", background=bg, foreground=sub)
        st.configure("TNotebook", background=bg, borderwidth=0)
        st.configure("TNotebook.Tab", padding=(14, 6))

    def _card(self, parent, title: str):
        ttk = self.ttk
        f = ttk.Frame(parent, style="Card.TFrame", padding=(12, 8))
        ttk.Label(f, text=title, style="H2.TLabel").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 4))
        return f

    # ------------------------------------------------------------------ layout
    def _build(self):
        tk, ttk = self.tk, self.ttk
        r = self.root
        head = ttk.Frame(r, padding=(18, 10, 18, 4))
        head.pack(fill="x")
        ttk.Label(head, text="Legend2GIS", style="H1.TLabel").pack(anchor="w")
        ttk.Label(head, text="Reads the legend of any vector or scanned PDF map and writes GeoPackage, "
                             "Shapefile, GeoJSON and KML layers - with confidence scores and a review report.",
                  style="H1sub.TLabel").pack(anchor="w")
        body = ttk.Frame(r, padding=(18, 6, 18, 6))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 14))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")

        # ---- 1. files
        self.v_pdf, self.v_out = tk.StringVar(), tk.StringVar()
        c1 = self._card(left, "1  Input")
        c1.pack(fill="x")
        self._file_row(c1, 1, "PDF map", self.v_pdf, self._browse_pdf)
        self._file_row(c1, 2, "Output folder", self.v_out, self._browse_out)
        ttk.Label(c1, text="Page", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=3)
        self.v_page = tk.StringVar(value="Auto (best map page)")
        self.cb_page = ttk.Combobox(c1, textvariable=self.v_page, state="readonly", width=26,
                                    values=["Auto (best map page)", "All map pages"])
        self.cb_page.grid(row=3, column=1, sticky="w", pady=3)

        # ---- 2. output
        c2 = self._card(left, "2  Output formats")
        c2.pack(fill="x", pady=(8, 0))
        self.v_fmt = {k: tk.BooleanVar(value=k in ("GPKG", "SHP")) for k in ("GPKG", "SHP", "GEOJSON", "KML")}
        labels = {"GPKG": "GeoPackage (all layers, QGIS styles)", "SHP": "Shapefile (one per layer)",
                  "GEOJSON": "GeoJSON (one per layer)", "KML": "KML (needs georeferencing)"}
        labels = {"GPKG": "GeoPackage", "SHP": "Shapefile", "GEOJSON": "GeoJSON", "KML": "KML (georeferenced only)"}
        for i, k in enumerate(self.v_fmt):
            ttk.Checkbutton(c2, text=labels[k], variable=self.v_fmt[k], style="Card.TCheckbutton").grid(
                row=1 + i // 2, column=i % 2, sticky="w", padx=(0, 18))

        # ---- 3. georeferencing
        c3 = self._card(left, "3  Georeferencing (optional)")
        c3.pack(fill="x", pady=(8, 0))
        self.v_gcp, self.v_epsg = tk.StringVar(), tk.StringVar()
        self._file_row(c3, 1, "GCP file", self.v_gcp, self._browse_gcp)
        ttk.Label(c3, text="EPSG", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=3)
        row2 = ttk.Frame(c3, style="Card.TFrame")
        row2.grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Entry(row2, textvariable=self.v_epsg, width=9).pack(side="left")
        self.v_gcpspace = tk.StringVar(value="auto")
        ttk.Label(row2, text="   GCP source", style="Card.TLabel").pack(side="left")
        ttk.Combobox(row2, textvariable=self.v_gcpspace, state="readonly", width=9,
                     values=["auto", "local", "pdf", "pdf_user", "pixel_neg"]).pack(side="left", padx=(6, 0))
        ttk.Label(c3, text="Warp", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=3)
        row3 = ttk.Frame(c3, style="Card.TFrame")
        row3.grid(row=3, column=1, columnspan=2, sticky="w")
        self.v_warp = tk.StringVar(value="auto")
        ttk.Combobox(row3, textvariable=self.v_warp, state="readonly", width=9,
                     values=["auto", "affine", "poly2", "tps"]).pack(side="left")
        ttk.Label(row3, text="  rubber sheet to the orthophoto (6+ / 10+ points)", style="Sub.TLabel").pack(side="left")
        self.lbl_crs = ttk.Label(c3, text="CRS / scale printed on the sheet appears here after Analyse.",
                                 style="Sub.TLabel", wraplength=340)
        self.lbl_crs.grid(row=4, column=0, columnspan=3, sticky="w")

        # ---- 4. options
        c4 = self._card(left, "4  Options")
        c4.pack(fill="x", pady=(8, 0))
        ttk.Label(c4, text="OCR", style="Card.TLabel").grid(row=1, column=0, sticky="w")
        self.v_ocr = tk.StringVar(value="auto")
        row1 = ttk.Frame(c4, style="Card.TFrame")
        row1.grid(row=1, column=1, columnspan=2, sticky="w")
        ttk.Combobox(row1, textvariable=self.v_ocr, state="readonly", width=9, values=["auto", "off", "force"]).pack(
            side="left", pady=3)
        ok = ocrmod.available()
        ttk.Label(row1, text="  engine ready" if ok else "  engine not installed - run 1_SETUP.bat",
                  style="Sub.TLabel").pack(side="left")
        self.v_cad = tk.BooleanVar(value=False)
        ttk.Checkbutton(c4, text="Name unknown features after PDF CAD layers", variable=self.v_cad,
                        style="Card.TCheckbutton").grid(row=2, column=0, columnspan=3, sticky="w")
        self.v_styles = tk.StringVar()
        self._file_row(c4, 3, "Style names", self.v_styles, self._browse_styles)
        self.v_topo = tk.BooleanVar(value=True)
        ttk.Checkbutton(c4, text="Clean topology (no overlaps, no gaps, noded lines)", variable=self.v_topo,
                        style="Card.TCheckbutton").grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(c4, text="Gaps", style="Card.TLabel").grid(row=5, column=0, sticky="w")
        self.v_gaps = tk.StringVar(value="fill")
        rowg = ttk.Frame(c4, style="Card.TFrame")
        rowg.grid(row=5, column=1, columnspan=2, sticky="w")
        ttk.Combobox(rowg, textvariable=self.v_gaps, state="readonly", width=9,
                     values=["fill", "slivers", "off"]).pack(side="left", pady=3)
        ttk.Label(rowg, text="  enclosed empty areas -> Unknown_Polygon", style="Sub.TLabel").pack(side="left")
        self.v_smooth = tk.BooleanVar(value=True)
        ttk.Checkbutton(c4, text="Smooth edges (topology kept, corners stay sharp)", variable=self.v_smooth,
                        style="Card.TCheckbutton").grid(row=6, column=0, columnspan=3, sticky="w")

        # ---- actions
        act = ttk.Frame(left)
        act.pack(fill="x", pady=(10, 0))
        self.b_an = ttk.Button(act, text="Analyse PDF", command=self.on_analyse)
        self.b_an.pack(side="left")
        self.b_run = ttk.Button(act, text="Extract  ▶", style="Accent.TButton", command=self.on_run)
        self.b_run.pack(side="left", padx=8)
        self.b_cancel = ttk.Button(act, text="Cancel", command=self.on_cancel, state="disabled")
        self.b_cancel.pack(side="left")

        # ---- right: tabs
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        self.t_leg = ttk.Frame(self.nb, style="Card.TFrame", padding=10)
        self.t_res = ttk.Frame(self.nb, style="Card.TFrame", padding=10)
        self.t_log = ttk.Frame(self.nb, style="Card.TFrame", padding=10)
        self.nb.add(self.t_leg, text="Legend")
        self.nb.add(self.t_res, text="Results")
        self.nb.add(self.t_log, text="Log")
        self._build_legend_tab()
        self._build_results_tab()
        from tkinter import scrolledtext
        self.logbox = scrolledtext.ScrolledText(self.t_log, font=("Consolas", 9), relief="flat", borderwidth=0)
        self.logbox.pack(fill="both", expand=True)

        # ---- status bar
        sb = ttk.Frame(r, padding=(18, 4, 18, 12))
        sb.pack(fill="x")
        self.v_stage = tk.StringVar(value="Choose a PDF map to start.")
        ttk.Label(sb, textvariable=self.v_stage, style="Status.TLabel").pack(side="left")
        self.pb = ttk.Progressbar(sb, length=320, mode="determinate", maximum=100)
        self.pb.pack(side="right")

    def _file_row(self, parent, row, label, var, cmd):
        ttk = self.ttk
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=var, width=34).grid(row=row, column=1, sticky="we", pady=3)
        ttk.Button(parent, text="…", width=3, style="Small.TButton", command=cmd).grid(row=row, column=2, padx=(6, 0))

    def _build_legend_tab(self):
        ttk = self.ttk
        self.lbl_leg = ttk.Label(self.t_leg, style="Sub.TLabel", wraplength=760,
                                 text="Analyse the PDF to see how its legend was read. You can then correct it: "
                                      "double-click Geometry to change Point / Line / Polygon, double-click Label to "
                                      "rename, double-click Use to skip an entry.")
        self.lbl_leg.pack(anchor="w", pady=(0, 8))
        cols = ("idx", "use", "label", "geom", "kind", "conf", "notes")
        tv = ttk.Treeview(self.t_leg, columns=cols, show="headings", selectmode="browse")
        for c, w, t in (("idx", 40, "#"), ("use", 46, "Use"), ("label", 300, "Legend label"),
                        ("geom", 86, "Geometry"), ("kind", 120, "Symbol"), ("conf", 60, "Conf."),
                        ("notes", 320, "Notes")):
            tv.heading(c, text=t)
            tv.column(c, width=w, anchor="w", stretch=c in ("label", "notes"))
        sy = ttk.Scrollbar(self.t_leg, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sy.set)
        tv.pack(side="left", fill="both", expand=True)
        sy.pack(side="right", fill="y")
        tv.bind("<Double-1>", self._leg_edit)
        self.tv = tv

    def _build_results_tab(self):
        ttk = self.ttk
        self.lbl_res = ttk.Label(self.t_res, style="Card.TLabel", justify="left", wraplength=780,
                                 text="Results appear here after extraction.")
        self.lbl_res.pack(anchor="w")
        cols = ("layer", "geom", "n", "review", "conf")
        tv = ttk.Treeview(self.t_res, columns=cols, show="headings", height=14)
        for c, w, t in (("layer", 360, "Layer"), ("geom", 90, "Geometry"), ("n", 80, "Features"),
                        ("review", 90, "For review"), ("conf", 80, "Mean conf.")):
            tv.heading(c, text=t)
            tv.column(c, width=w, anchor="w", stretch=c == "layer")
        tv.pack(fill="both", expand=True, pady=8)
        self.tv_res = tv
        bf = ttk.Frame(self.t_res, style="Card.TFrame")
        bf.pack(fill="x")
        self.b_report = ttk.Button(bf, text="Open report", state="disabled",
                                   command=lambda: self.result and _open(self.result.report_html))
        self.b_report.pack(side="left")
        self.b_folder = ttk.Button(bf, text="Open output folder", state="disabled",
                                   command=lambda: self.result and _open(self.result.out_dir))
        self.b_folder.pack(side="left", padx=8)

    # ------------------------------------------------------------------ browse
    def _browse_pdf(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(filetypes=[("PDF", "*.pdf"), ("All files", "*.*")])
        if p:
            self.v_pdf.set(p)
            if not self.v_out.get():
                self.v_out.set(os.path.splitext(p)[0] + "_GIS")
            self.analysed = None
            self.overrides = {}
            self.tv.delete(*self.tv.get_children())
            self._set_pages(p)
            self.v_stage.set("Click Analyse PDF to read the legend, or Extract to run everything.")

    def _set_pages(self, p):
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # type: ignore
        try:
            n = len(fitz.open(p))
        except Exception:
            n = 1
        self.cb_page.configure(values=["Auto (best map page)", "All map pages"] + [f"Page {i}" for i in range(1, n + 1)])
        self.v_page.set("Auto (best map page)")

    def _browse_out(self):
        from tkinter import filedialog
        p = filedialog.askdirectory()
        if p:
            self.v_out.set(p)

    def _browse_gcp(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(filetypes=[("GCP files", "*.points *.csv *.gpkg *.txt"), ("All files", "*.*")])
        if p:
            self.v_gcp.set(p)

    def _browse_styles(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(filetypes=[("Style names CSV", "*.csv"), ("All files", "*.*")])
        if p:
            self.v_styles.set(p)

    # ------------------------------------------------------------------ options
    def _opts(self) -> Options:
        page, all_pages = None, False
        pv = self.v_page.get()
        if pv.startswith("Page "):
            page = int(pv.split()[1])
        elif pv.startswith("All"):
            all_pages = True
        epsg = None
        if self.v_epsg.get().strip():
            try:
                epsg = int(self.v_epsg.get().strip().upper().replace("EPSG:", ""))
            except ValueError:
                raise ValueError("EPSG must be a number, e.g. 32617")
        fmts = [k for k, v in self.v_fmt.items() if v.get()]
        if not fmts:
            raise ValueError("choose at least one output format")
        return Options(page=page, all_pages=all_pages, formats=fmts, gcp=self.v_gcp.get().strip() or None,
                       epsg=epsg, gcp_space=self.v_gcpspace.get(), ocr=self.v_ocr.get(), cad_names=self.v_cad.get(),
                       style_names=self.v_styles.get().strip() or None, legend_overrides=dict(self.overrides),
                       topology=self.v_topo.get(), gaps=self.v_gaps.get(),
                       smooth=0.6 if self.v_smooth.get() else 0.0, warp=self.v_warp.get())

    # ------------------------------------------------------------------ worker plumbing
    def log(self, msg: str):
        self.q.put(("log", msg))

    def progress(self, stage: str, frac: float):
        self.q.put(("progress", (stage, frac)))

    def _pump(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.logbox.insert("end", val + "\n")
                    self.logbox.see("end")
                elif kind == "progress":
                    self.v_stage.set(val[0])
                    self.pb["value"] = int(val[1] * 100)
                elif kind == "call":
                    val()
        except queue.Empty:
            pass
        self.root.after(80, self._pump)

    def _set_busy(self, b: bool):
        self.busy = b
        st = "disabled" if b else "normal"
        self.b_an.configure(state=st)
        self.b_run.configure(state=st)
        self.b_cancel.configure(state="normal" if b else "disabled")
        self.root.configure(cursor="watch" if b else "")

    def _start(self, target):
        if self.busy:
            return
        pdf = self.v_pdf.get().strip()
        if not os.path.isfile(pdf):
            from tkinter import messagebox
            messagebox.showwarning("Input", "Choose a PDF file first.")
            return
        try:
            opts = self._opts()
        except ValueError as e:
            from tkinter import messagebox
            messagebox.showwarning("Options", str(e))
            return
        self.cancel_flag.clear()
        self._set_busy(True)
        self.pb["value"] = 0
        threading.Thread(target=target, args=(pdf, opts), daemon=True).start()

    def on_cancel(self):
        self.cancel_flag.set()
        self.v_stage.set("Cancelling after the current step …")

    # ------------------------------------------------------------------ analyse
    def on_analyse(self):
        self.logbox.delete("1.0", "end")
        self.nb.select(self.t_leg)
        self._start(self._work_analyse)

    def _work_analyse(self, pdf, opts):
        try:
            res = analyse(pdf, opts, self.log, self.progress, self.cancel_flag.is_set)
            self.analysed, self.analysed_pdf = res, pdf
            self.q.put(("call", lambda: self._show_legend(res)))
            self.progress("Legend read - review it, then click Extract.", 0.4)
        except Cancelled:
            self.progress("Cancelled.", 0)
        except Exception as exc:
            self._fail(exc)
        finally:
            self.q.put(("call", lambda: self._set_busy(False)))

    def _show_legend(self, res):
        _, summaries, map_pages, prs = res
        self.tv.delete(*self.tv.get_children())
        pr = prs[0]
        lay = pr.lay
        if lay.legend_found:
            txt = (f"Legend: {len(pr.entries)} entries ({lay.legend_method}, confidence {lay.legend_conf:.2f}). "
                   "Double-click Geometry to change it, Label to rename, Use to include / skip.")
        else:
            txt = ("No legend found on this page. Extraction still runs: features are grouped by their symbology "
                   "into Unknown_Point / Unknown_Line / Unknown_Polygon (see STYLE_GROUPS.csv to name them).")
        self.lbl_leg.configure(text=txt)
        for e in pr.entries:
            tag = f"c{e.idx}"
            self.tv.insert("", "end", iid=str(e.idx), tags=(tag,), values=(
                e.idx, "✓" if not e.skip else "–", e.label, e.geom or "?", e.kind, f"{e.geom_conf:.2f}",
                "; ".join(e.notes)))
            try:
                self.tv.tag_configure(tag, background=_tint(e.display_color))
            except Exception:
                pass
        # CRS hint from the sheet
        try:
            from . import georef
            cands = georef.find_crs_in_text(pr.pd.text)
            scales = georef.find_text_scales(pr.pd.text)
            hint = []
            if cands:
                hint.append(f"Sheet says: {cands[0].name} (EPSG:{cands[0].epsg}). Enter it as EPSG only if your "
                            f"control points use that CRS (a QGIS .points file carries its own CRS).")
            if scales:
                hint.append(f"Scale on sheet: {scales[0].text.strip()}")
            self.lbl_crs.configure(text=" ".join(hint) or "No CRS or scale text found on the sheet.")
        except Exception:
            pass

    def _leg_edit(self, event):
        from tkinter import simpledialog
        iid = self.tv.identify_row(event.y)
        col = self.tv.identify_column(event.x)
        if not iid:
            return
        idx = int(iid)
        vals = list(self.tv.item(iid, "values"))
        ov = self.overrides.setdefault(idx, {})
        if col == "#4":                                   # geometry
            cur = vals[3] if vals[3] in GEOM_CYCLE else POLYGON
            nxt = GEOM_CYCLE[(GEOM_CYCLE.index(cur) + 1) % 3]
            vals[3] = nxt
            ov["geom"] = nxt
        elif col == "#2":                                 # use / skip
            use = vals[1] != "✓"
            vals[1] = "✓" if use else "–"
            ov["skip"] = not use
        elif col == "#3":                                 # label
            new = simpledialog.askstring("Rename legend entry", "Feature / layer name:", initialvalue=vals[2],
                                         parent=self.root)
            if new and new.strip():
                vals[2] = new.strip()
                ov["label"] = new.strip()
        self.tv.item(iid, values=vals)

    # ------------------------------------------------------------------ run
    def on_run(self):
        self.logbox.delete("1.0", "end")
        self.nb.select(self.t_log)
        self._start(self._work_run)

    def _work_run(self, pdf, opts):
        try:
            out = self.v_out.get().strip() or os.path.splitext(pdf)[0] + "_GIS"
            reuse = self.analysed if (self.analysed and self.analysed_pdf == pdf) else None
            res = run(pdf, out, opts, self.log, self.progress, self.cancel_flag.is_set, analysed=reuse)
            self.result = res
            self.analysed = None                       # fresh analysis next time (options may change)
            self.q.put(("call", lambda: self._show_results(res)))
        except Cancelled:
            self.progress("Cancelled.", 0)
        except Exception as exc:
            self._fail(exc)
        finally:
            self.q.put(("call", lambda: self._set_busy(False)))

    def _show_results(self, res):
        import json
        try:
            with open(res.report_json, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            data = None
        self.tv_res.delete(*self.tv_res.get_children())
        lines = []
        if data:
            for pr in data["page_results"]:
                f, g = pr["features"], pr["georef"]
                lines.append(f"Page {pr['page']}: {f['total']:,} features - {f['matched']:,} matched to the legend, "
                             f"{f['unknown']:,} unknown, {f['review']:,} flagged for review.")
                lines.append(f"Coordinates: {g['status'].replace('_', ' ').lower()} - {g['method']}.")
                if g["status"] != "GEOREFERENCED":
                    lines.append("Not georeferenced: load a GCP file (QGIS Georeferencer .points) and run again "
                                 "to get real-world coordinates.")
                for l in pr["layers"]:
                    self.tv_res.insert("", "end", values=(l["layer"], l["geometry"], f"{l['features']:,}",
                                                          f"{l['review']:,}", l["mean_conf"]))
            for s in data.get("formats_skipped", []):
                lines.append("Note: " + s)
        lines.append(f"Output: {res.out_dir}")
        self.lbl_res.configure(text="\n".join(lines))
        self.b_report.configure(state="normal")
        self.b_folder.configure(state="normal")
        self.nb.select(self.t_res)
        self.v_stage.set(f"Done in {res.seconds:.0f} s.")

    def _fail(self, exc):
        tb = traceback.format_exc()
        self.log(tb)
        msg = f"{type(exc).__name__}: {exc}"

        def show():
            from tkinter import messagebox
            messagebox.showerror("Error", msg + "\n\nThe Log tab has the details.")
            self.v_stage.set("Failed - see the Log tab.")
        self.q.put(("call", show))

    def mainloop(self):
        self.root.mainloop()


def _tint(h: str) -> str:
    """Very light version of a colour for the legend row background."""
    try:
        r, g, b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
    except Exception:
        return "#ffffff"
    k = 0.18
    return "#%02x%02x%02x" % (int(255 - (255 - r) * k), int(255 - (255 - g) * k), int(255 - (255 - b) * k))


def launch():
    App().mainloop()
