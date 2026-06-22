@echo off
:: Setup.bat - GLP Tracker one-click installer
:: Double-click this file. Python is downloaded automatically if not installed.
:: No administrator rights required.

title GLP Tracker - Setup
cd /d "%~dp0"

echo.
echo  ============================================================
echo   GLP Tracker - First-time Setup
echo   This may take 20-40 minutes (downloading PyTorch etc.)
echo   Leave this window open.
echo  ============================================================
echo.

:: Run the PowerShell installer with execution-policy bypass
:: (doesn't change system policy - only affects this session)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup.ps1"

if errorlevel 1 (
    echo.
    echo  ============================================================
    echo   Setup encountered an error. See output above.
    echo  ============================================================
    echo.
    pause
    exit /b 1
)

echo.
echo  ============================================================
echo   Setup complete!
echo   Use the "GLP Tracker" shortcut on your Desktop to launch.
echo  ============================================================
echo.
pause
