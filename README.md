# GLP Tracker

A local, private tool for tracking a child's speech development under the **Gestalt Language Processing (GLP)** framework. Runs entirely on Windows with no cloud services, no subscriptions, and no data leaving the machine.

---

## What is GLP?

Gestalt Language Processing (GLP) describes a developmental path in which children acquire language in whole chunks ("gestalts") before breaking them into individual words and grammar. It is common in autistic children and late talkers. Tracking a child's utterances, echolalia sources, sentence types, pitch contours, and word emergence over time requires consistent logging — which this tool automates.

---

## Features

| Tab | What it does |
|-----|-------------|
| **Ingest** | Drag and drop any recording (WAV, MP3, M4A, MP4, etc.). The pipeline isolates the child's voice using speaker matching, runs voice activity detection, and transcribes with WhisperX. Each utterance is stored individually. |
| **Label** | One-at-a-time card UI: play the clip, correct the transcript, set sentence type, affect, and echolalia source. |
| **Browse & Edit** | Filter, search, and edit all stored utterances. Delete false positives. |
| **Manual Entry** | Add typed utterances from sessions you did not record. |
| **Sessions** | View and annotate recording sessions. |
| **Report** | Per-day summary table — utterance count, labeled fraction, pitch stats, sentence-type breakdown. Drill into any day for utterance- and word-level detail. |
| **Maintenance** | Backup the database, vacuum, export all data to CSV. |

### Ingest pipeline

```
Audio/video file (any format)
        │
        ▼
   ffmpeg → 16 kHz mono WAV
        │
        ├── Silero VAD → speech regions
        │
        └── ECAPA-TDNN (SpeechBrain)
                │ cosine similarity vs. child reference recording
                ▼
            child segments kept  ──►  WhisperX → transcript
                │
                └── torchcrepe → pitch features (F0 mean, range, slope)
                        │
                        ▼
                    SQLite DB  (utterances, words, pitch)
```

---

## Privacy

- **No internet after install.** Models download once; all processing is local.
- **No cloud.** Audio, transcripts, and labels never leave the machine.
- **Data survives uninstall.** The `data\` folder (database + clips) is not touched by the uninstaller. Back up or move it before removing the app.
- Intended for use with a single named child. The child's name is stored only in local settings and is never transmitted anywhere.

---

## System Requirements

| | Minimum | Recommended |
|-|---------|-------------|
| OS | Windows 10 64-bit (build 17763+) | Windows 11 |
| RAM | 8 GB | 16 GB |
| Disk | 15 GB free | 20 GB free |
| GPU | Not required | NVIDIA (CUDA) — speeds up ingest 3-5x |
| Internet | Required for first install | — |

Python is **not** required beforehand — `Setup.bat` downloads and installs it automatically.

---

## Quick Install (Windows)

1. Download **`GLPTracker-Setup.exe`** from the [Releases](https://github.com/ls84personal/glptracker/releases) page.
2. Double-click and follow the installer wizard.
3. **Installation takes 20–40 minutes.** PyTorch and several speech models (~3 GB total) are downloaded and installed automatically. The PowerShell window shows live progress. Leave it open and let it finish — do not close it.
4. Launch via the **GLP Tracker** shortcut on your Desktop.
5. **First launch takes 30–60 seconds** while the speech models load into memory. The browser opens automatically when the app is ready. Subsequent launches are faster.
6. The app will guide you through two one-time setup steps on first launch:
   - Enter the child's name
   - Upload a reference audio clip (see below)

---

## Reference Audio — What It Is and Why It Matters

The app identifies the child's voice in a recording by comparing every speech segment against a short sample of the child speaking alone. This sample is called the **reference audio**.

**Without it, ingest cannot tell the child's voice from anyone else's** and will find zero clips.

### What to use

- A recording of the child speaking naturally — play, conversation, or reading aloud
- 10–30 seconds of clear speech, child's voice only (no overlapping adults or background TV)
- Any audio format: WAV, MP3, M4A, etc. (the app converts automatically)
- Quality matters more than length: a clean 10-second clip beats a noisy 60-second one

### How to set it up

The app prompts you for this on first launch. You can also add or replace it any time by uploading in the **Ingest tab → Reference field**, or by placing a file directly at:

```
C:\Users\<you>\AppData\Local\GLP Tracker\work\child_reference_raw.wav
```

### Active learning

Once you've labeled a few utterances in the Label tab, the app can build a richer reference automatically by concatenating all confirmed child clips. Enable **"Auto-rebuild reference before ingest"** in the Ingest tab to activate this — the reference improves with every labeling session.

---

## Manual Install (from source)

```bat
git clone https://github.com/ls84personal/glptracker.git
cd glp-tracker
Setup.bat
```

`Setup.bat` calls `Setup.ps1` which:
- Downloads Python 3.13 if not already installed (user-mode, no admin required)
- Creates `.venv\`
- Installs all packages including PyTorch, WhisperX, pyannote, SpeechBrain

**This takes 20–40 minutes on first run.** Leave the window open.

Then launch with:
```bat
start_tracker.bat
```

The browser opens automatically after 30–60 seconds while models load on first launch.

---

## Folder Structure

```
GLP Tracker\
├── glp_tracker.py          Main app (single file, ~3500 lines)
├── Setup.bat               One-click installer entry point
├── Setup.ps1               PowerShell installer
├── start_tracker.bat       Launch the running app
├── GLPTracker.iss          Inno Setup build script (produces .exe)
│
├── extract_child.py        Utility: extract one child's clips from a recording
├── find_phrase.py          Utility: search clips for a phrase
├── listening_copy.py       Utility: batch copy clips for offline review
│
├── work\
│   └── child_reference_raw.wav    (you provide this)
│
└── data\
    ├── speech.db           SQLite database
    ├── clips\              Per-utterance audio clips (.wav)
    ├── backups\            Automatic DB backups (last 14 kept)
    └── exports\            CSV exports
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| UI | [Gradio 5](https://www.gradio.app/) |
| Speaker matching | [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |
| Voice activity detection | [Silero VAD 5](https://github.com/snakers4/silero-vad) |
| Transcription | [WhisperX](https://github.com/m-bain/whisperX) |
| Pitch analysis | [torchcrepe](https://github.com/maxrmorrison/torchcrepe) |
| Speaker diarization | [pyannote.audio 3](https://github.com/pyannote/pyannote-audio) |
| Storage | SQLite (via Python stdlib) |
| Installer | [Inno Setup 6](https://jrsoftware.org/isinfo.php) |

---

## Building the Installer

Requires [Inno Setup 6](https://jrsoftware.org/isinfo.php) (free).

```bat
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" GLPTracker.iss
```

Output: `dist\GLPTracker-Setup.exe`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Setup window closes immediately | Right-click `Setup.bat` → Run as administrator |
| Download stalls | Re-run `Setup.bat` — pip resumes where it left off |
| No clips found after ingest | Verify `work\child_reference_raw.wav` exists and contains clear child speech (not silence, not background music) |
| Browser does not open | The server takes 30–60 s on first run while models load. Open `http://127.0.0.1:7861` manually |
| `torchcodec DLL` warning | Harmless — the app falls back to torchaudio automatically |
| Wrong child clips included | Lower the similarity threshold in the Ingest tab, or improve the reference audio |

---

## License

Licensed under the [Apache License 2.0](LICENSE).

You may use, modify, and distribute this software under the terms of the Apache 2.0 license. See the `LICENSE` file for the full text.
