@echo off
rem ======================================================================
rem  Run_LEWS.bat - double-click to start the LEWS app from THIS folder.
rem    1. starts the FastAPI backend   (Python 3.13)  on http://127.0.0.1:8000
rem    2. starts the React frontend    (npm start)    on http://localhost:3000
rem    3. waits until both answer, then opens the app in your browser
rem  Each server runs in its own window. Close those windows to stop LEWS.
rem  Only one LEWS copy can run at a time (both copies use ports 8000/3000).
rem ======================================================================
setlocal
title LEWS launcher
cd /d "%~dp0"
set "ROOT=%~dp0"
set "BACKEND=%ROOT%lews-updated-live-map\backend"
set "FRONTEND=%ROOT%lews-updated-live-map\frontend"

echo.
echo   LEWS - Landslide Early Warning System
echo   Folder: %ROOT%
echo.

rem ---------- sanity checks ------------------------------------------------
if not exist "%BACKEND%\app\main.py" goto :err_layout
if not exist "%FRONTEND%\package.json" goto :err_layout

py -3.13 -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 goto :err_python

where npm >nul 2>&1
if errorlevel 1 goto :err_npm

if not exist "%FRONTEND%\node_modules\.bin\react-scripts.cmd" goto :err_nodemodules

rem ---------- backend ------------------------------------------------------
netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul
if not errorlevel 1 goto :backend_busy
echo   [1/3] Starting backend on port 8000 ...
start "LEWS backend (port 8000)" /D "%BACKEND%" cmd /k py -3.13 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
goto :frontend

:backend_busy
echo   [1/3] Port 8000 is already in use - reusing the backend that is running.
echo         (If it belongs to the other LEWS folder, close its window and run this again.)

rem ---------- frontend -----------------------------------------------------
:frontend
netstat -ano | findstr /R /C:":3000 .*LISTENING" >nul
if not errorlevel 1 goto :frontend_busy
echo   [2/3] Starting frontend on port 3000 ...
rem stop the dev server opening its own tab - this script opens the browser itself
set "BROWSER=none"
start "LEWS frontend (port 3000)" /D "%FRONTEND%" cmd /k npm start
goto :wait

:frontend_busy
echo   [2/3] Port 3000 is already in use - reusing the frontend that is running.

rem ---------- wait, then open the browser ----------------------------------
:wait
echo   [3/3] Waiting for the app to come up (the first start can take 1-2 minutes) ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$end = (Get-Date).AddSeconds(300); $api = $false; $web = $false; while ((Get-Date) -lt $end -and -not ($api -and $web)) { if (-not $api) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 'http://127.0.0.1:8000/health' | Out-Null; $api = $true; Write-Host '        backend is up' } catch {} }; if (-not $web) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 'http://localhost:3000' | Out-Null; $web = $true; Write-Host '        frontend is up' } catch {} }; if (-not ($api -and $web)) { Start-Sleep -Seconds 2 } }; if ($api -and $web) { exit 0 } else { exit 1 }"
if errorlevel 1 goto :err_timeout

start "" "http://localhost:3000"
echo.
echo   LEWS is running at http://localhost:3000
echo   To stop it, close the "LEWS backend" and "LEWS frontend" windows.
echo   (This launcher window closes by itself.)
timeout /t 10 >nul 2>&1
exit /b 0

rem ---------- errors -------------------------------------------------------
:err_layout
echo   ERROR: lews-updated-live-map\backend or \frontend was not found next to this file.
echo          Keep Run_LEWS.bat in the folder that contains lews-updated-live-map.
goto :fail

:err_python
echo   ERROR: Python 3.13 with the backend packages was not found.
echo          Install the packages with:
echo            py -3.13 -m pip install -r "%BACKEND%\requirements.txt"
goto :fail

:err_npm
echo   ERROR: npm was not found. Install Node.js from https://nodejs.org and try again.
goto :fail

:err_nodemodules
echo   ERROR: frontend packages are missing. Open a terminal in
echo            %FRONTEND%
echo          and run:  npm install
goto :fail

:err_timeout
echo.
echo   The app did not answer within 5 minutes.
echo   Check the "LEWS backend" and "LEWS frontend" windows for error messages.
echo   You can still try opening http://localhost:3000 yourself.
goto :fail

:fail
echo.
pause
exit /b 1
