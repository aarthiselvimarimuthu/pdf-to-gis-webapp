@echo off
setlocal
cd /d "%~dp0"
title Legend2GIS - setup
echo ============================================================
echo   Legend2GIS v2.0.0 - one-time setup
echo ============================================================
echo.
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)"
if errorlevel 1 goto oldpython
%PY% -c "import tkinter" 2>nul
if errorlevel 1 echo WARNING: tkinter is missing - re-run the Python installer, choose Modify and tick tcl/tk. The command line still works.
if exist ".venv\Scripts\python.exe" goto install
echo Creating a private Python environment in the .venv folder ...
%PY% -m venv .venv
if errorlevel 1 goto venvfail
:install
echo Installing packages - this takes a few minutes the first time ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto pipfail
echo.
echo Checking the installation on a generated sample map ...
".venv\Scripts\python.exe" run_legend2gis.py --self-test
echo.
echo Setup finished. Start the program with 2_RUN_GUI.bat
pause
exit /b 0
:nopython
echo Python 3.9 or newer was not found.
echo Install it from https://www.python.org/downloads/windows/ and choose "Install for me only" - no admin rights needed.
echo Tick "Add python.exe to PATH", then run 1_SETUP.bat again.
pause
exit /b 1
:oldpython
echo Your Python is older than 3.9 - please install a newer version from python.org.
pause
exit /b 1
:venvfail
echo Could not create the .venv folder - make sure this folder is not read-only.
pause
exit /b 1
:pipfail
echo.
echo Package installation failed. Check the internet connection. Behind a company proxy run:
echo    set HTTPS_PROXY=http://proxy-server:port
echo and start 1_SETUP.bat again from the same window.
pause
exit /b 1
