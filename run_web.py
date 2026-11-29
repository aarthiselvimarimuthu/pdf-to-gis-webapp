#!/usr/bin/env python3
"""Legend2GIS Studio - the website.
    python run_web.py                         -> http://127.0.0.1:5000 (this computer only)
    python run_web.py --host 0.0.0.0          -> reachable from your network
    python run_web.py --port 8080 --keep-hours 48
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from legend2gis.web import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
