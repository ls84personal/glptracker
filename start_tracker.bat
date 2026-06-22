@echo off
title GLP Tracker

cd /d "%~dp0"

echo.
echo  ============================================================
echo   GLP Tracker
echo   http://127.0.0.1:7861
echo  ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Please run Setup.bat first.
    echo.
    pause
    exit /b 1
)

if not exist "work\child_reference_raw.wav" (
    echo WARNING: Child reference audio not found at work\child_reference_raw.wav
    echo Ingest speaker matching will not work until you add this file.
    echo.
)

echo  Models are loading - this takes 30-60 seconds on first run.
echo  The browser will open automatically when the app is ready.
echo.
echo  Press Ctrl+C to stop the server.
echo.

.venv\Scripts\python.exe -W "ignore::UserWarning:pyannote" -W "ignore::UserWarning:speechbrain" -W "ignore::DeprecationWarning:gradio" glp_tracker.py

echo.
echo  Server stopped.
pause
