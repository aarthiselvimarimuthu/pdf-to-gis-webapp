#!/usr/bin/env python3
"""Legend2GIS - PDF map -> GIS layers.
GUI:  python run_legend2gis.py        CLI:  python run_legend2gis.py map.pdf -o out
(or:  python -m legend2gis ...)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if not os.path.isfile(os.path.join(HERE, "legend2gis", "__init__.py")):
    sys.exit("Legend2GIS: the 'legend2gis' package folder must be next to run_legend2gis.py\n"
             f"  looked in: {HERE}")

from legend2gis.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
