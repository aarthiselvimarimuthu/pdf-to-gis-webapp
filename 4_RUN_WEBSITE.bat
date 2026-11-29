@echo off
cd /d "%~dp0"
title Legend2GIS Studio (website)
if not exist ".venv\Scripts\python.exe" (
  echo Setup has not been run yet - running 1_SETUP.bat first ...
  call 1_SETUP.bat
)
if not exist ".venv\Scripts\python.exe" exit /b 1
".venv\Scripts\python.exe" -c "import flask" 2>nul || ".venv\Scripts\python.exe" -m pip install flask waitress
echo Starting Legend2GIS Studio - your browser opens at http://127.0.0.1:5000
echo Keep this window open while you use the website. Close it to stop the server.
".venv\Scripts\python.exe" run_web.py %*
if errorlevel 1 pause
