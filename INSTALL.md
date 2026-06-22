# GLP Tracker — Installation Guide

Track a child's speech development locally, with no cloud services.

---

## Quick Install (one click)

### Step 1 — Copy the project folder

Copy the entire `GLPTracker` folder to the computer, for example:
```
C:\GLPTracker\
```

The folder must contain `glp_tracker.py` and `Setup.bat`.

---

### Step 2 — Run Setup.bat

Double-click **`Setup.bat`**.

It will:
1. Download and install Python 3.13 automatically if not already installed
2. Create a Python virtual environment in `.venv\`
3. Download and install all required packages (PyTorch, Whisper, pyannote, etc.)
4. Create a **"GLP Tracker" shortcut on your Desktop**

**This takes 20–40 minutes** the first time because PyTorch (~2 GB) and several
speech models are downloaded. Leave the window open and let it run.

If the window closes with an error, re-run `Setup.bat` — downloads resume where
they left off.

---

### Step 3 — Add the child's reference audio

The app needs a clean 10–30 second recording of the child's voice to identify
which audio belongs to the child during ingest.

Place it at:
```
GLPTracker\work\child_reference_raw.wav
```

Requirements:
- Format: WAV (16 kHz mono preferred, but any WAV works)
- Content: child speaking alone, no overlapping voices
- Length: 10–30 seconds of continuous speech (not silence)

**How to convert from phone recordings (M4A/MP3):**

If you have ffmpeg installed:
```bat
ffmpeg -i "recording.m4a" -ar 16000 -ac 1 "work\child_reference_raw.wav"
```

Or use any free audio converter (Audacity, VLC, etc.) to export as 16 kHz mono WAV.

---

### Step 4 — Launch the app

Double-click the **"GLP Tracker"** shortcut on your Desktop.

The browser opens automatically when the app is ready (30–60 seconds on first run
while speech models load from cache).

---

## System Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10 or 11 (64-bit) |
| RAM | 8 GB minimum, 16 GB recommended |
| Disk | ~15 GB free (Python + PyTorch + model cache) |
| Internet | Required for first install and first model download |
| GPU | Optional — NVIDIA with CUDA speeds up ingest significantly |

Python is **not** required before running `Setup.bat` — it is downloaded automatically.

---

## Folder Structure (after setup)

```
GLPTracker\
├── glp_tracker.py          Single-file app (all code in one place)
├── Setup.bat               Double-click to install
├── Setup.ps1               PowerShell installer (called by Setup.bat)
├── INSTALL.md              This file
│
├── work\
│   └── child_reference_raw.wav   Child's voice reference (YOU provide this)
│
└── data\
    ├── speech.db        SQLite database (all sessions, utterances, labels)
    ├── clips\           Per-utterance audio clips (.wav)
    ├── backups\         Automatic DB backups (kept last 14)
    └── exports\         CSV exports from the Maintenance tab
```

---

## Using the App

### Ingest tab
1. Drag one or more audio/video files (WAV, MP3, M4A, MP4, etc.) onto the file input.
2. Optionally set the recording date and any notes.
3. Click **Ingest**. The pipeline runs VAD, identifies the child's speech via ECAPA
   speaker matching, transcribes with Whisper, and stores each utterance.
4. When done, you'll see a summary of how many clips were found.

### Label tab
1. Click **Load next utterance** to pull the oldest unlabeled clip.
2. Play the audio, read the auto-transcript (edit it if wrong).
3. Set: sentence type, affect, echolalia source.
4. Click **Save**.

### Longitudinal tab
Browse charts of pitch mean, range, and voiced fraction over time.

### Maintenance tab
Back up the database, vacuum it, or export everything to CSV.

---

## Updating

If you receive an updated `glp_tracker.py`, drop it into the folder and
re-run the app. If new packages were added, re-run `Setup.bat` to pick them up
(it skips steps already completed and only installs what's missing).

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Setup.bat` closes immediately | Right-click → "Run as administrator" (only needed if writing to a protected folder) |
| Download stalls | Re-run `Setup.bat` — it resumes |
| No clips found after ingest | Check `work\child_reference_raw.wav` exists and contains clear child speech |
| Browser doesn't open | Wait longer — check the console window for the URL, open it manually |
| `torchcodec DLL` warning | Harmless — the app falls back gracefully |
| Database corrupted | Use Maintenance tab → "Backup database now", restore from `data\backups\` |
