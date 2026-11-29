@echo off
REM Drag one or more PDF files onto this file: each is converted with default settings
REM (GeoPackage + Shapefile + GeoJSON) into a folder next to the PDF named <pdf>_GIS.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call 1_SETUP.bat
if "%~1"=="" (
  echo Drag a PDF file onto 3_CONVERT_DROPPED_PDF.bat, or use 2_RUN_GUI.bat.
  pause
  exit /b 0
)
:next
if "%~1"=="" goto done
echo ==== %~nx1
".venv\Scripts\python.exe" run_legend2gis.py "%~1" --format GPKG,SHP,GEOJSON
shift
goto next
:done
echo.
echo Finished - open REPORT.html in each output folder.
pause
