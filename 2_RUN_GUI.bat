@echo off
cd /d "%~dp0"
title Legend2GIS v2.0.0
if not exist ".venv\Scripts\python.exe" (
  echo Setup has not been run yet - running 1_SETUP.bat first ...
  call 1_SETUP.bat
)
if not exist ".venv\Scripts\python.exe" exit /b 1
echo Starting the converter window - keep this console open, it shows the progress log.
".venv\Scripts\python.exe" run_legend2gis.py
if errorlevel 1 pause
