#Requires -Version 5.1
<#
.SYNOPSIS
    GLP Tracker - one-click Windows installer.
    Downloads Python 3.13 if needed, creates a virtual environment,
    installs all packages, and puts a shortcut on the Desktop.
    No administrator rights required.

.PARAMETER FromInstaller
    Passed by the Inno Setup installer to suppress interactive prompts
    and skip Desktop-shortcut creation (Inno Setup handles shortcuts itself).
#>
param(
    [switch]$FromInstaller
)

$ErrorActionPreference = "Stop"
$ProgressPreference    = "SilentlyContinue"   # speeds up Invoke-WebRequest

$INSTALL_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$VENV_DIR    = Join-Path $INSTALL_DIR ".venv"
$VENV_PY     = Join-Path $VENV_DIR "Scripts\python.exe"
$APP_PY      = Join-Path $INSTALL_DIR "glp_tracker.py"

# Python 3.13 user-mode installer (no admin rights needed)
$PY_VERSION  = "3.13.1"
$PY_URL      = "https://www.python.org/ftp/python/$PY_VERSION/python-$PY_VERSION-amd64.exe"
$PY_CACHE    = Join-Path $env:TEMP "python-$PY_VERSION-amd64.exe"

# ── Helpers ──────────────────────────────────────────────────────────────────

function Write-Step([string]$msg) {
    Write-Host ""
    Write-Host "  >>> $msg" -ForegroundColor Cyan
}

function Test-PythonOk {
    try {
        $ver = & python --version 2>&1
        if ($ver -match "Python (\d+)\.(\d+)") {
            $major = [int]$Matches[1]
            $minor = [int]$Matches[2]
            return ($major -eq 3 -and $minor -ge 10)
        }
    } catch { }
    return $false
}

function Get-PythonExe {
    # Prefer the venv Python if already built; otherwise find system Python
    if (Test-Path $VENV_PY) { return $VENV_PY }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

# ── Step 1: Ensure Python 3.10+ ──────────────────────────────────────────────

Write-Step "Checking for Python 3.10+"

if (-not (Test-PythonOk)) {
    Write-Host "  Python 3.10+ not found. Downloading Python $PY_VERSION ..."
    Write-Host "  (from python.org - about 25 MB)"

    if (-not (Test-Path $PY_CACHE)) {
        try {
            Invoke-WebRequest -Uri $PY_URL -OutFile $PY_CACHE -UseBasicParsing
        } catch {
            Write-Host ""
            Write-Host "  ERROR: Could not download Python." -ForegroundColor Red
            Write-Host "  Check your internet connection and try again, or install"
            Write-Host "  Python 3.13 manually from https://www.python.org/downloads/"
            Write-Host "  then re-run Setup.bat."
            exit 1
        }
    }

    Write-Host "  Installing Python $PY_VERSION (user install, no admin needed) ..."
    # /quiet              - no UI
    # InstallAllUsers=0  - user install, no admin
    # PrependPath=1      - add to PATH
    # Include_launcher=0 - skip py.exe launcher (not needed)
    $proc = Start-Process -FilePath $PY_CACHE `
        -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=0" `
        -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        Write-Host "  ERROR: Python installer exited with code $($proc.ExitCode)." -ForegroundColor Red
        exit 1
    }

    # Refresh PATH in this session so the new python.exe is visible
    $env:PATH = [System.Environment]::GetEnvironmentVariable("PATH", "User") + ";" +
                [System.Environment]::GetEnvironmentVariable("PATH", "Machine")

    if (-not (Test-PythonOk)) {
        Write-Host "  ERROR: Python installed but 'python' still not found in PATH." -ForegroundColor Red
        Write-Host "  Try restarting Setup.bat."
        exit 1
    }
    Write-Host "  Python $PY_VERSION installed." -ForegroundColor Green
} else {
    $ver = & python --version 2>&1
    Write-Host "  Found: $ver" -ForegroundColor Green
}

# ── Step 2: Create virtual environment ───────────────────────────────────────

Write-Step "Creating virtual environment in .venv\"

if (Test-Path $VENV_PY) {
    Write-Host "  Already exists - skipping." -ForegroundColor Green
} else {
    & python -m venv $VENV_DIR
    if (-not (Test-Path $VENV_PY)) {
        Write-Host "  ERROR: venv creation failed." -ForegroundColor Red
        exit 1
    }
    Write-Host "  Created." -ForegroundColor Green
}

# ── Step 3: Upgrade pip ───────────────────────────────────────────────────────

Write-Step "Upgrading pip"
& $VENV_PY -m pip install --upgrade pip --quiet

# ── Step 4: Install packages ─────────────────────────────────────────────────

Write-Step "Installing packages (PyTorch + ML stack - this takes 20-40 minutes)"
Write-Host "  Progress is shown below. The window will seem stuck on large"
Write-Host "  downloads (PyTorch is ~2 GB) - that is normal."
Write-Host ""

$packages = @(
    "gradio>=5.0,<6.0",
    "pyannote.audio>=3.1",
    "speechbrain>=1.0",
    "whisperx>=3.4",
    "torchcrepe>=0.0.21",
    "torch>=2.0",
    "torchaudio",
    "scipy",
    "numpy",
    "noisereduce>=3.0",
    "silero-vad>=5.1",
    "scikit-learn>=1.3",
    "playwright>=1.40",
    "imageio-ffmpeg"
)

& $VENV_PY -m pip install @packages
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "  ERROR: Package installation failed." -ForegroundColor Red
    Write-Host "  Check the output above, fix any errors, then re-run Setup.bat."
    exit 1
}
Write-Host ""
Write-Host "  All packages installed." -ForegroundColor Green

# ── Step 5: Install Playwright browsers ──────────────────────────────────────

Write-Step "Installing Playwright browser (used for PDF export)"
try {
    & $VENV_PY -m playwright install chromium 2>&1 | Out-Null
    Write-Host "  Chromium installed." -ForegroundColor Green
} catch {
    Write-Host "  Warning: Playwright browser install failed (PDF export will be unavailable)." -ForegroundColor Yellow
}

# ── Step 6: Create Desktop shortcut (skipped when called from Inno Setup) ────

$launcherBat = Join-Path $INSTALL_DIR "Start GLP Tracker.bat"

if (-not $FromInstaller) {
    Write-Step "Creating Desktop shortcut"

    $shortcutPath = Join-Path ([Environment]::GetFolderPath("Desktop")) "GLP Tracker.lnk"

    # Write a launcher batch file with absolute paths
    $launcherContent = @"
@echo off
title GLP Tracker
cd /d "$INSTALL_DIR"
if not exist "work\child_reference_raw.wav" (
    echo WARNING: work\child_reference_raw.wav not found.
    echo Add a 10-30 second clean recording of the child's voice to that path.
    echo See INSTALL.md for details.
    echo.
)
"$VENV_PY" "$APP_PY"
pause
"@
    [System.IO.File]::WriteAllText($launcherBat, $launcherContent, [System.Text.Encoding]::UTF8)

    $shell    = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath       = $launcherBat
    $shortcut.WorkingDirectory = $INSTALL_DIR
    $shortcut.Description      = "GLP Tracker - Child Speech Labeling"
    $shortcut.WindowStyle      = 1
    $shortcut.Save()

    Write-Host "  Shortcut created: $shortcutPath" -ForegroundColor Green
} else {
    Write-Host "  (Shortcut creation skipped - handled by installer)" -ForegroundColor DarkGray
}

# ── Step 7: Reference audio reminder ─────────────────────────────────────────

$workDir = Join-Path $INSTALL_DIR "work"
if (-not (Test-Path $workDir)) {
    New-Item -ItemType Directory -Path $workDir | Out-Null
}

$refPath = Join-Path $INSTALL_DIR "work\child_reference_raw.wav"
if (-not (Test-Path $refPath)) {
    Write-Host ""
    Write-Host "  IMPORTANT: Before using the Ingest tab, add the child's voice" -ForegroundColor Yellow
    Write-Host "  reference audio to:" -ForegroundColor Yellow
    Write-Host "    $refPath" -ForegroundColor Yellow
    Write-Host "  (10-30 seconds of clear child speech, WAV format)" -ForegroundColor Yellow
    Write-Host "  See INSTALL.md for details." -ForegroundColor Yellow
}

# ── Done ─────────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Green
Write-Host "   Setup complete!" -ForegroundColor Green
Write-Host "   Launch the app using the 'GLP Tracker' shortcut on your Desktop." -ForegroundColor Green
Write-Host "  ============================================================" -ForegroundColor Green
Write-Host ""

# Offer to launch now (interactive only - skipped when called from Inno Setup)
if (-not $FromInstaller) {
    $answer = Read-Host "  Launch GLP Tracker now? (y/n)"
    if ($answer -match "^[Yy]") {
        Write-Host "  Starting... (browser will open automatically)"
        Start-Process -FilePath $launcherBat
    }
}
