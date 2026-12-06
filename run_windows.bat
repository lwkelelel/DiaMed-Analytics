@echo off
setlocal
cd /d "%~dp0"
title DiaMed Analytics - launcher
echo ==================================================
echo   DiaMed Analytics - local Flask application
echo ==================================================
echo.
echo Checking installed Python (recommended: 3.12)...
set "PY_CMD="
py -3.12 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.12"
if not defined PY_CMD (py -3.11 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.11")
if not defined PY_CMD (py -3.13 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.13")
if not defined PY_CMD (py -3.14 -c "import sys" >nul 2>&1 && set "PY_CMD=py -3.14")
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" set PY_CMD="%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
if not defined PY_CMD (
 echo ERROR: A compatible Python version was not found.
 echo Install Python 3.12 from https://www.python.org/downloads/
 echo and make sure the Python Launcher "py" is installed.
 pause
 exit /b 1
)
echo Selected: %PY_CMD%
if not exist ".venv\Scripts\python.exe" (
 echo Creating local virtual environment...
 %PY_CMD% -m venv .venv
 if errorlevel 1 goto failed
)
echo Checking installed libraries...
".venv\Scripts\python.exe" -c "import flask,pandas,numpy,sklearn,joblib" >nul 2>&1
if errorlevel 1 (
 echo Installing required packages. Internet is required for first run.
 ".venv\Scripts\python.exe" -m pip install --upgrade pip
 if errorlevel 1 goto failed
 ".venv\Scripts\python.exe" -m pip install -r requirements.txt
 if errorlevel 1 goto failed
)
echo.
echo Launching... Open http://127.0.0.1:5000 in your browser.
echo Keep this window open while working.
".venv\Scripts\python.exe" -X faulthandler app.py
if errorlevel 1 goto failed
goto end
:failed
echo.
echo ERROR. Save a screenshot of this window for troubleshooting.
pause
exit /b 1
:end
pause
