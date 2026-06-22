#!/usr/bin/env python3
"""
glp_tracker.py  —  GLP Tracker (single-file, self-installing)
=============================================================
Child speech labeling + longitudinal tracking for Gestalt Language Processing.

FIRST RUN:
    python glp_tracker.py
    (Dependencies install automatically on first launch — allow 10-20 min for PyTorch.)

EVERY RUN:
    python glp_tracker.py
    The browser opens automatically at http://localhost:7861

Place the child's reference audio at:
    work/child_reference_raw.wav
(10-30 seconds of clear child speech, WAV format)
"""

# ── Self-install bootstrap ───────────────────────────────────────────────────
# Runs before any ML imports so missing packages are caught immediately.
import sys
import os
import subprocess
from pathlib import Path as _Path

_ROOT = _Path(__file__).parent
_VENV = _ROOT / ".venv"
_VENV_PY = _VENV / ("Scripts" if sys.platform == "win32" else "bin") / (
    "python.exe" if sys.platform == "win32" else "python"
)

_PACKAGES = [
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
    "imageio-ffmpeg",
]

_INSTALL_CHECKS = [
    ("gradio", "gradio"),
    ("pyannote.audio", "pyannote.audio"),
    ("speechbrain", "speechbrain"),
    ("whisperx", "whisperx"),
    ("torchcrepe", "torchcrepe"),
    ("torch", "torch"),
    ("torchaudio", "torchaudio"),
    ("scipy", "scipy"),
    ("numpy", "numpy"),
    ("noisereduce", "noisereduce"),
    ("silero_vad", "silero_vad"),
    ("sklearn", "sklearn"),
    ("playwright", "playwright"),
    ("imageio_ffmpeg", "imageio_ffmpeg"),
]


def _check_installed():
    import importlib
    missing = []
    for pkg, mod in _INSTALL_CHECKS:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    return missing


def _relaunch(python_exe: str) -> None:
    """Relaunch this script under a different Python interpreter and exit."""
    subprocess.Popen([python_exe] + sys.argv)
    sys.exit(0)


def _bootstrap():
    # If we're already inside the venv, just check
    in_venv = (sys.prefix != sys.base_prefix) or ("venv" in sys.prefix.lower())

    if not in_venv and _VENV_PY.exists():
        # Re-launch inside the venv
        _relaunch(str(_VENV_PY))

    missing = _check_installed()
    if not missing:
        return  # all good

    if not in_venv and not _VENV_PY.exists():
        print("\nCreating virtual environment in .venv/ ...")
        subprocess.check_call([sys.executable, "-m", "venv", str(_VENV)])
        print("Installing dependencies (this takes 10-20 min first time) ...")
        subprocess.check_call([str(_VENV_PY), "-m", "pip", "install", "--upgrade", "pip"])
        subprocess.check_call([str(_VENV_PY), "-m", "pip", "install"] + _PACKAGES)
        print("\nDone! Restarting inside the virtual environment ...")
        _relaunch(str(_VENV_PY))
    else:
        print(f"\nInstalling missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + _PACKAGES)
        print("Done. Restarting ...")
        _relaunch(sys.executable)


_bootstrap()

# ── Windows + speechbrain compatibility shims ────────────────────────────────
# Must run before any pyannote/speechbrain imports.
import os as _os
import shutil as _shutil
import types as _types

_orig_symlink = _os.symlink


def _symlink_with_copy_fallback(src, dst, target_is_directory=False, *, dir_fd=None):
    """Windows symlink → copy fallback for WinError 1314 (privilege not held)."""
    try:
        return _orig_symlink(src, dst, target_is_directory, dir_fd=dir_fd)
    except OSError as e:
        if getattr(e, "winerror", None) != 1314:
            raise
        src_resolved = src if _os.path.isabs(src) else _os.path.normpath(
            _os.path.join(_os.path.dirname(dst), src)
        )
        if _os.path.isdir(src_resolved):
            _shutil.copytree(src_resolved, dst)
        else:
            _shutil.copy2(src_resolved, dst)
        return None


if not getattr(_os, "_glp_symlink_patched", False):
    _os.symlink = _symlink_with_copy_fallback
    _os._glp_symlink_patched = True


def _patch_speechbrain_lazy_modules():
    try:
        import speechbrain.utils.importutils as _sb_iu
    except ImportError:
        return
    if getattr(_sb_iu.LazyModule, "_glp_patched", False):
        return
    _orig = _sb_iu.LazyModule.ensure_module

    def _safe_ensure(self, stacklevel=1):
        try:
            return _orig(self, stacklevel)
        except ImportError:
            stub = _types.ModuleType(getattr(self, "target", "sb_optional_stub"))
            self.lazy_module = stub
            return stub

    _sb_iu.LazyModule.ensure_module = _safe_ensure
    _sb_iu.LazyModule._glp_patched = True


_patch_speechbrain_lazy_modules()

try:
    import pyannote.audio  # noqa: F401
except ImportError:
    pass

# ── Standard library imports ─────────────────────────────────────────────────
import json
import re
import sqlite3
import subprocess
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

# Suppress known harmless third-party warnings.
# Use module= matching (not message=) because pyannote prepends \n to its messages,
# which breaks Python's re.match-based message filter.
warnings.filterwarnings("ignore", category=UserWarning, module=r"pyannote")
warnings.filterwarnings("ignore", category=UserWarning, module=r"speechbrain")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"gradio")

import gradio as gr
import numpy as np
import torch
from playwright.sync_api import sync_playwright
from scipy.io import wavfile

# ── Audio pipeline helpers ────────────────────────────────────────────────────
# Formerly in child_monitor.py — inlined here for single-file distribution.

_MODELS: dict = {}


def read_wav_f32(path: str):
    """Read WAV file as float32 numpy array, return (data, sample_rate)."""
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    return data, sr


def write_wav_i16(path: str, audio: np.ndarray, sr: int) -> None:
    """Write float32 audio array as int16 WAV file."""
    wavfile.write(path, sr, (np.clip(audio, -1.0, 1.0) * 32768).astype(np.int16))


def extract_pitch(wav_path: str):
    """
    Extract per-utterance pitch features via torchcrepe (neural F0 tracker).
    Returns dict with summary stats + full 10ms-hop contour, or None if too
    short / unvoiced.
    """
    import torchcrepe
    audio, sr = read_wav_f32(wav_path)
    if len(audio) < int(0.25 * sr):
        return None
    audio_t = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    hop = int(0.01 * sr)
    pitch, periodicity = torchcrepe.predict(
        audio_t, sample_rate=sr,
        hop_length=hop,
        fmin=80.0, fmax=1200.0,
        model="tiny",
        return_periodicity=True,
        device="cpu",
        batch_size=512,
    )
    pitch = pitch.squeeze().detach().numpy()
    periodicity = periodicity.squeeze().detach().numpy()
    if pitch.ndim == 0:
        return None
    voiced = periodicity > 0.5
    voiced_frac = float(voiced.mean())
    if int(voiced.sum()) < 3:
        return {"voiced_frac": round(voiced_frac, 3),
                "mean": None, "min": None, "max": None, "range": None,
                "slope_hz_per_s": None, "contour": [], "voicing": []}
    vp = pitch[voiced]
    vi = np.where(voiced)[0]
    slope = float(np.polyfit(vi, vp, 1)[0]) * 100.0
    return {
        "voiced_frac": round(voiced_frac, 3),
        "mean": round(float(vp.mean()), 1),
        "min": round(float(vp.min()), 1),
        "max": round(float(vp.max()), 1),
        "range": round(float(vp.max() - vp.min()), 1),
        "slope_hz_per_s": round(slope, 1),
        "contour": [round(float(p), 1) for p in pitch.tolist()],
        "voicing": [round(float(v), 2) for v in periodicity.tolist()],
    }


def _apply_speechbrain_patches() -> None:
    """
    Compatibility patches for speechbrain 1.1.0 against pyannote.audio 4.x:
      1) Force COPY strategy — default SYMLINK trips WinError 1314 on Windows.
      2) Strip kwargs pyannote forwards that speechbrain 1.1.0 rejects.
    Idempotent.
    """
    import speechbrain.utils.fetching as _sb_fetch
    import speechbrain.inference.interfaces as _sb_if
    import speechbrain.inference.classifiers as _sb_cls
    if getattr(_sb_fetch, "_patched_flag", False):
        return

    _COPY = _sb_fetch.LocalStrategy.COPY
    _orig_fetch = _sb_fetch.fetch
    _orig_link = _sb_fetch.link_with_strategy

    def _fetch_copy(*a, **kw):
        kw["local_strategy"] = _COPY
        return _orig_fetch(*a, **kw)

    def _link_copy(src, dst, local_strategy=_COPY):
        return _orig_link(src, dst, _COPY)

    _sb_fetch.fetch = _fetch_copy
    _sb_fetch.link_with_strategy = _link_copy
    _sb_if.fetch = _fetch_copy
    _sb_cls.fetch = _fetch_copy

    _orig_pretrained_init = _sb_if.Pretrained.__init__
    _DROP_KW = ("token", "huggingface_cache_dir", "revision")

    def _patched_pretrained_init(self, *args, **kwargs):
        for k in _DROP_KW:
            kwargs.pop(k, None)
        ro = kwargs.get("run_opts")
        if isinstance(ro, dict) and isinstance(ro.get("device"), torch.device):
            ro = {**ro, "device": str(ro["device"])}
            kwargs["run_opts"] = ro
        return _orig_pretrained_init(self, *args, **kwargs)

    _sb_if.Pretrained.__init__ = _patched_pretrained_init
    _sb_fetch._patched_flag = True


def _default_cache_dir() -> Path:
    p = Path.home() / ".cache" / "glp_tracker"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_ecapa_model(device: torch.device = None, cache_dir: Path = None):
    """Load and cache the ECAPA speaker-embedding model."""
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
    _apply_speechbrain_patches()
    if "emb" not in _MODELS:
        _MODELS["emb"] = PretrainedSpeakerEmbedding(
            "speechbrain/spkrec-ecapa-voxceleb",
            device=device or _default_device(),
            cache_dir=cache_dir or _default_cache_dir(),
        )
    return _MODELS["emb"]


def get_speaker_embedding(model, wav_path: str, start: float = 0.0, end: float = None):
    """Extract speaker embedding from an audio segment."""
    audio, sr = read_wav_f32(wav_path)
    if end is None:
        end = len(audio) / sr
    segment = audio[int(start * sr):int(end * sr)]
    if len(segment) < sr:
        return None
    waveform = torch.tensor(segment, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    emb = model(waveform)
    return np.asarray(emb).squeeze()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.flatten(), b.flatten()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

# ── App body ──────────────────────────────────────────────────────────────────

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CLIPS = DATA / "clips"
DB_PATH = DATA / "speech.db"
DEFAULT_REF = ROOT / "work" / "child_reference_raw.wav"
SR = 16000

DATA.mkdir(parents=True, exist_ok=True)
CLIPS.mkdir(parents=True, exist_ok=True)
(ROOT / "work").mkdir(exist_ok=True)

# ── Settings ─────────────────────────────────────────────────────────────────

SETTINGS_PATH = DATA / "settings.json"


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_settings(d: dict):
    SETTINGS_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")


_settings = load_settings()
CHILD_NAME = (_settings.get("child_name") or "").strip() or "Child"
_IS_FIRST_RUN = not bool(_settings.get("child_name", "").strip())

# ── Database schema ─────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    time TEXT,
    source_filename TEXT NOT NULL,
    source_path TEXT,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS utterances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    clip_index INTEGER NOT NULL,
    clip_path TEXT NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    dur_sec REAL NOT NULL,
    speaker_sim REAL,
    pitch_mean REAL,
    pitch_min REAL,
    pitch_max REAL,
    pitch_range REAL,
    pitch_slope_hz_per_s REAL,
    voiced_frac REAL,
    transcript TEXT,
    sentence_type TEXT,
    affect TEXT,
    echolalia_source TEXT,
    notes TEXT,
    labeled_at TEXT
);

CREATE TABLE IF NOT EXISTS words (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utterance_id INTEGER NOT NULL REFERENCES utterances(id) ON DELETE CASCADE,
    word_index INTEGER NOT NULL,
    word TEXT NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    pitch_mean REAL,
    pitch_slope_hz_per_s REAL,
    direction TEXT
);

CREATE TABLE IF NOT EXISTS excluded_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    embedding BLOB NOT NULL,
    source_uid INTEGER,
    source_session_id INTEGER,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_utterances_session ON utterances(session_id);
CREATE INDEX IF NOT EXISTS idx_words_utterance ON words(utterance_id);
"""

SENTENCE_TYPES = ["", "statement", "question", "exclamation", "request", "command"]
AFFECT_OPTIONS  = ["", "happy", "neutral", "frustrated", "tired", "playful"]


UNCLEAR_MARK = "XXX"


def is_unclear(text: str) -> bool:
    """Treat 'XXX' (case-insensitive, with optional whitespace) as 'I couldn't understand'."""
    return bool(text) and text.strip().upper() == UNCLEAR_MARK


def echolalia_choices():
    """Distinct echolalia sources used so far, alphabetical, empty option first."""
    with db() as c:
        rows = c.execute("""SELECT DISTINCT echolalia_source FROM utterances
                            WHERE echolalia_source IS NOT NULL
                              AND TRIM(echolalia_source) != ''
                            ORDER BY echolalia_source COLLATE NOCASE""").fetchall()
    return [""] + [r[0] for r in rows]


# ── Reporting ───────────────────────────────────────────────────────────────

def day_summary_rows():
    """One row per day with aggregate stats. Recent first."""
    with db() as c:
        rows = c.execute(f"""
            SELECT
              s.date AS day,
              COUNT(DISTINCT s.id) AS sessions,
              COUNT(u.id) AS utterances,
              SUM(CASE WHEN u.transcript IS NOT NULL
                        AND u.transcript NOT IN ('[skipped]', '{UNCLEAR_MARK}')
                       THEN 1 ELSE 0 END) AS labeled,
              SUM(CASE WHEN u.transcript IS NULL THEN 1 ELSE 0 END) AS pending,
              SUM(CASE WHEN u.transcript = '{UNCLEAR_MARK}' THEN 1 ELSE 0 END) AS unclear,
              ROUND(SUM(u.dur_sec), 1) AS speech_sec,
              ROUND(AVG(u.pitch_mean), 0) AS avg_pitch_hz,
              ROUND(AVG(u.pitch_range), 0) AS avg_pitch_range,
              ROUND(AVG(u.voiced_frac), 2) AS avg_voiced,
              SUM(CASE WHEN u.sentence_type = 'question'    THEN 1 ELSE 0 END) AS questions,
              SUM(CASE WHEN u.sentence_type = 'statement'   THEN 1 ELSE 0 END) AS statements,
              SUM(CASE WHEN u.sentence_type = 'exclamation' THEN 1 ELSE 0 END) AS exclaims,
              SUM(CASE WHEN u.sentence_type = 'request'     THEN 1 ELSE 0 END) AS requests,
              SUM(CASE WHEN u.echolalia_source IS NOT NULL  THEN 1 ELSE 0 END) AS echolalia
            FROM sessions s
            LEFT JOIN utterances u ON u.session_id = s.id
            GROUP BY s.date
            ORDER BY s.date DESC
        """).fetchall()
    return [list(r) for r in rows]


def day_detail_rows(day: str):
    """All utterances for one day, with their transcript and prosody."""
    if not day:
        return []
    with db() as c:
        rows = c.execute("""
            SELECT u.id, s.time, s.source_filename,
                   ROUND(u.start_sec, 1) AS start,
                   ROUND(u.dur_sec, 2)   AS dur,
                   ROUND(u.speaker_sim, 2) AS sim,
                   COALESCE(u.transcript, '(pending)') AS transcript,
                   COALESCE(u.sentence_type, '') AS s_type,
                   COALESCE(u.affect, '')        AS affect,
                   COALESCE(u.echolalia_source, '') AS echo_src,
                   ROUND(u.pitch_mean, 0)  AS pitch_mean,
                   ROUND(u.pitch_range, 0) AS pitch_range,
                   ROUND(u.pitch_slope_hz_per_s, 0) AS pitch_slope
            FROM utterances u
            JOIN sessions s ON s.id = u.session_id
            WHERE s.date = ?
            ORDER BY s.time NULLS LAST, u.start_sec
        """, (day,)).fetchall()
    return [list(r) for r in rows]


def list_days():
    """Distinct session dates, recent first, for the detail dropdown."""
    with db() as c:
        return [r[0] for r in c.execute(
            "SELECT DISTINCT date FROM sessions ORDER BY date DESC").fetchall()]


# ── Session management ─────────────────────────────────────────────────────

def list_sessions_rows():
    with db() as c:
        rows = c.execute("""
            SELECT s.id, s.date, COALESCE(s.time, '') AS time,
                   s.source_filename,
                   COUNT(u.id) AS utts,
                   SUM(CASE WHEN u.transcript IS NOT NULL AND u.transcript != '[skipped]'
                            THEN 1 ELSE 0 END) AS labeled,
                   SUM(CASE WHEN u.transcript IS NULL THEN 1 ELSE 0 END) AS pending,
                   COALESCE(s.notes, '') AS notes,
                   s.created_at
            FROM sessions s LEFT JOIN utterances u ON u.session_id = s.id
            GROUP BY s.id ORDER BY s.date DESC, s.time DESC
        """).fetchall()
    return [list(r) for r in rows]


def update_session_notes(sid: int, notes: str):
    with db() as c:
        c.execute("UPDATE sessions SET notes = ? WHERE id = ?", (notes or None, int(sid)))
    return list_sessions_rows()


def delete_session(sid: int):
    """Delete a session, all its utterances, and all clip files on disk."""
    sid = int(sid)
    with db() as c:
        clips = c.execute("SELECT clip_path FROM utterances WHERE session_id = ?",
                          (sid,)).fetchall()
        for row in clips:
            try:
                Path(row["clip_path"]).unlink(missing_ok=True)
            except Exception:
                pass
        # Remove the session's clips directory if empty
        sdir = CLIPS / str(sid)
        if sdir.exists():
            try:
                for p in sdir.iterdir():
                    p.unlink(missing_ok=True)
                sdir.rmdir()
            except Exception:
                pass
        # Foreign key with cascade handles utterances + words
        c.execute("DELETE FROM utterances WHERE session_id = ?", (sid,))
        c.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    return list_sessions_rows(), _refresh_pending_count()


# ── Browse + edit any utterance ─────────────────────────────────────────────

def search_utterances(session_id_str: str, status: str, text_query: str):
    """Return rows for the browse table. Filters are optional."""
    sql = """SELECT u.id, s.date, COALESCE(s.time, '') AS time,
                    s.source_filename AS source,
                    ROUND(u.dur_sec, 2) AS dur,
                    ROUND(u.speaker_sim, 2) AS sim,
                    COALESCE(u.transcript, '(pending)') AS transcript,
                    COALESCE(u.sentence_type, '') AS s_type,
                    COALESCE(u.affect, '') AS affect,
                    COALESCE(u.echolalia_source, '') AS echo_src
             FROM utterances u JOIN sessions s ON s.id = u.session_id
             WHERE 1=1"""
    params = []
    if session_id_str and session_id_str != "(all)":
        try:
            sql += " AND u.session_id = ?"
            params.append(int(session_id_str.split(":")[0].strip()))
        except (ValueError, IndexError):
            pass
    if status == "labeled":
        sql += " AND u.transcript IS NOT NULL AND u.transcript != '[skipped]'"
    elif status == "pending":
        sql += " AND u.transcript IS NULL"
    elif status == "skipped":
        sql += " AND u.transcript = '[skipped]'"
    if text_query and text_query.strip():
        sql += " AND u.transcript LIKE ?"
        params.append(f"%{text_query.strip()}%")
    sql += " ORDER BY s.date DESC, s.time DESC, u.start_sec ASC LIMIT 500"
    with db() as c:
        rows = c.execute(sql, params).fetchall()
    return [list(r) for r in rows]


def get_utterance(uid: int):
    with db() as c:
        row = c.execute("""SELECT u.*, s.date AS session_date, s.time AS session_time,
                                  s.source_filename AS source_filename
                           FROM utterances u JOIN sessions s ON s.id = u.session_id
                           WHERE u.id = ?""", (int(uid),)).fetchone()
    return dict(row) if row else None


def update_utterance(uid: int, transcript: str, sentence_type: str, affect: str,
                     echo_source: str, notes: str):
    """Update utterance fields. If transcript changed, re-run forced alignment."""
    uid = int(uid)
    transcript_raw = (transcript or "").strip()
    # Normalize XXX to canonical form
    if is_unclear(transcript_raw):
        transcript = UNCLEAR_MARK
    else:
        transcript = transcript_raw or None
    with db() as c:
        prior = c.execute("SELECT transcript, clip_path FROM utterances WHERE id = ?",
                          (uid,)).fetchone()
        if not prior:
            return "Not found.", search_utterances("(all)", "all", "")
        c.execute("""UPDATE utterances
                     SET transcript = ?, sentence_type = ?, affect = ?,
                         echolalia_source = ?, notes = ?, labeled_at = datetime('now')
                     WHERE id = ?""",
                  (transcript, sentence_type or None, affect or None,
                   (echo_source or "").strip() or None,
                   (notes or "").strip() or None, uid))
        # XXX or [skipped]: no alignment, clear stale words.
        if transcript in (UNCLEAR_MARK, "[skipped]"):
            c.execute("DELETE FROM words WHERE utterance_id = ?", (uid,))
            return f"Saved utterance {uid} as {transcript}.", search_utterances("(all)", "all", "")

    # Re-align if transcript actually changed and is non-empty/non-skipped/non-unclear
    if (transcript and transcript not in ("[skipped]", UNCLEAR_MARK)
            and transcript != prior["transcript"]):
        try:
            import whisperx
            aligner, meta, device_str = get_aligner()
            wx_audio = whisperx.load_audio(prior["clip_path"])
            clip_dur = len(wx_audio) / 16000
            aligned = whisperx.align(
                [{"text": transcript, "start": 0.0, "end": clip_dur}],
                aligner, meta, wx_audio, device_str, return_char_alignments=False,
            )
            words = [{"word": w.get("word", ""),
                      "start": w.get("start"), "end": w.get("end")}
                     for seg in aligned.get("segments", [])
                     for w in seg.get("words", [])]
            word_rows = _per_word_pitch(prior["clip_path"], words)
            with db() as c:
                c.execute("DELETE FROM words WHERE utterance_id = ?", (uid,))
                for i, w in enumerate(word_rows):
                    c.execute("""INSERT INTO words
                        (utterance_id, word_index, word, start_sec, end_sec,
                         pitch_mean, pitch_slope_hz_per_s, direction)
                        VALUES (?,?,?,?,?,?,?,?)""",
                        (uid, i, w["word"], w["start"] or 0.0, w["end"] or 0.0,
                         w["pitch_mean"], w["pitch_slope_hz_per_s"], w["direction"]))
        except Exception as e:
            return (f"Saved, but alignment failed: {e}",
                    search_utterances("(all)", "all", ""))

    return f"Saved utterance {uid}.", search_utterances("(all)", "all", "")


BACKUP_DIR = CLIPS / ".backup"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = DATA / "_preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def _backup_path(uid: int) -> Path:
    return BACKUP_DIR / f"{int(uid)}.wav"


def _refresh_pitch_and_clear_words(uid: int, clip_path: str, orig_start: float):
    """Recompute pitch features for the (now-modified) clip and clear stale words."""
    audio, sr = read_wav_f32(clip_path)
    new_dur = len(audio) / sr
    try:
        p = extract_pitch(clip_path)
    except Exception:
        p = None
    with db() as c:
        c.execute("""UPDATE utterances
                     SET dur_sec = ?, end_sec = ? + ?,
                         pitch_mean = ?, pitch_min = ?, pitch_max = ?,
                         pitch_range = ?, pitch_slope_hz_per_s = ?, voiced_frac = ?
                     WHERE id = ?""",
                  (new_dur, orig_start, new_dur,
                   p["mean"] if p else None,
                   p["min"] if p else None,
                   p["max"] if p else None,
                   p["range"] if p else None,
                   p["slope_hz_per_s"] if p else None,
                   p["voiced_frac"] if p else None,
                   int(uid)))
        c.execute("DELETE FROM words WHERE utterance_id = ?", (int(uid),))
    return new_dur


def modify_clip(uid: int, start_sec: float, end_sec: float, mode: str):
    """
    Modify the clip on disk according to mode:
      mode='keep'   : keep audio[start:end], discard the rest (classic trim)
      mode='delete' : remove audio[start:end], concatenate the surrounding parts
    Backs up the previous state to BACKUP_DIR so undo_clip() can restore.
    Returns (status_message, clip_path).
    """
    uid = int(uid)
    with db() as c:
        row = c.execute("SELECT clip_path, start_sec FROM utterances WHERE id = ?",
                        (uid,)).fetchone()
    if not row:
        return "Utterance not found.", None
    clip_path = row["clip_path"]
    orig_start_in_source = row["start_sec"]

    audio, sr = read_wav_f32(clip_path)
    total_dur = len(audio) / sr
    start_sec = max(0.0, float(start_sec or 0.0))
    end_sec = float(end_sec or 0.0)
    if end_sec <= 0:
        end_sec = total_dur
    end_sec = min(end_sec, total_dur)
    if end_sec - start_sec < 0.05:
        return "Selection too small (< 0.05 s).", clip_path

    if mode == "keep":
        if abs(start_sec) < 0.005 and abs(end_sec - total_dur) < 0.005:
            return "No change — selection already covers the entire clip.", clip_path
        new_audio = audio[int(start_sec * sr) : int(end_sec * sr)]
        verb = "Trimmed (kept)"
    elif mode == "delete":
        if start_sec <= 0.005 and end_sec >= total_dur - 0.005:
            return "Refusing to delete entire clip — use the Delete utterance button.", clip_path
        new_audio = np.concatenate([audio[: int(start_sec * sr)],
                                     audio[int(end_sec * sr):]])
        verb = "Deleted middle, kept rest of"
    else:
        return f"Unknown mode {mode!r}.", clip_path

    if len(new_audio) < int(0.1 * sr):
        return "Resulting clip would be < 0.1 s; refused.", clip_path

    # Backup current state, then overwrite
    import shutil
    shutil.copy2(clip_path, _backup_path(uid))
    write_wav_i16(clip_path, new_audio, sr)
    new_dur = _refresh_pitch_and_clear_words(uid, clip_path, orig_start_in_source)
    return (f"{verb} utterance {uid}: {total_dur:.2f}s → {new_dur:.2f}s. "
            "Words cleared; re-save transcript to re-align."), clip_path


def undo_clip(uid: int):
    """Restore clip from the backup written by the last modify_clip() call."""
    uid = int(uid)
    bk = _backup_path(uid)
    if not bk.exists():
        return "No backup to restore for this utterance.", None
    with db() as c:
        row = c.execute("SELECT clip_path, start_sec FROM utterances WHERE id = ?",
                        (uid,)).fetchone()
    if not row:
        return "Utterance not found.", None
    import shutil
    shutil.copy2(bk, row["clip_path"])
    new_dur = _refresh_pitch_and_clear_words(uid, row["clip_path"], row["start_sec"])
    bk.unlink(missing_ok=True)  # one-level undo only
    return (f"Restored utterance {uid} from backup ({new_dur:.2f}s). "
            "Words cleared; re-save transcript to re-align."), row["clip_path"]


def preview_range(uid: int, start_sec: float, end_sec: float, mode: str):
    """Write a temp WAV showing what the clip would sound like after modify_clip()."""
    if not uid:
        return None
    uid = int(uid)
    with db() as c:
        row = c.execute("SELECT clip_path FROM utterances WHERE id = ?", (uid,)).fetchone()
    if not row:
        return None
    audio, sr = read_wav_f32(row["clip_path"])
    total = len(audio) / sr
    s = max(0.0, float(start_sec or 0.0))
    e = float(end_sec or 0.0) or total
    e = min(e, total)
    if e - s < 0.05:
        return None
    if mode == "keep":
        preview = audio[int(s * sr) : int(e * sr)]
    else:  # delete
        preview = np.concatenate([audio[: int(s * sr)], audio[int(e * sr):]])
    if len(preview) < int(0.05 * sr):
        return None
    out = PREVIEW_DIR / f"{uid}.wav"
    write_wav_i16(str(out), preview, sr)
    return str(out)


# Backwards-compatible wrapper so existing callers (if any) still work
def trim_clip(uid, start_sec, end_sec):
    return modify_clip(uid, start_sec, end_sec, "keep")


# ── Self-improving reference: rebuild from labeled clips ────────────────────

def rebuild_reference_from_labels(min_dur: float = 1.0, max_clips: int = 50):
    """
    Build a richer child reference by concatenating confirmed-child utterance clips
    (labeled, not skipped/XXX, with real audio, dur >= min_dur), preferring the
    highest similarity ones up to max_clips total.

    Returns (status_msg, out_path, suggested_ingest_threshold).
    The suggested threshold is the 25th percentile of confirmed-child similarity
    scores — slightly stricter than what previously passed during ingest, so
    next ingest gets cleaner positives.
    """
    out_path = DATA / "child_reference_from_labels.wav"
    with db() as c:
        rows = c.execute(f"""
            SELECT clip_path, dur_sec, COALESCE(speaker_sim, 0) AS sim
            FROM utterances
            WHERE transcript IS NOT NULL
              AND transcript NOT IN ('[skipped]', '{UNCLEAR_MARK}')
              AND clip_path != '(manual)'
              AND dur_sec >= ?
            ORDER BY sim DESC, dur_sec DESC
            LIMIT ?
        """, (float(min_dur), int(max_clips))).fetchall()
    if not rows:
        return (f"No labeled {CHILD_NAME} utterances available. Label some clips first, "
                "then come back."), None, None

    pieces = []
    silence = np.zeros(int(0.5 * SR), dtype=np.float32)
    total = 0.0
    used = 0
    sims = []
    for r in rows:
        try:
            audio, sr = read_wav_f32(r["clip_path"])
            if sr != SR or len(audio) < int(0.3 * sr):
                continue
            pieces.append(audio)
            pieces.append(silence)
            total += float(r["dur_sec"])
            used += 1
            sims.append(float(r["sim"]))
        except Exception:
            continue
    if not pieces:
        return "Could not read any of the labeled clips on disk.", None, None

    out = np.concatenate(pieces)
    write_wav_i16(str(out_path), out, SR)

    sims_arr = np.array(sims) if sims else np.array([0.30])
    p25 = round(float(np.percentile(sims_arr, 25)), 2)
    p10 = round(float(np.percentile(sims_arr, 10)), 2)
    med = round(float(np.median(sims_arr)), 2)
    status = (
        f"Built reference from {used} confirmed-{CHILD_NAME} clips ({total:.1f}s of speech) "
        f"-> {out_path.name}\n"
        f"{CHILD_NAME}-similarity of confirmed clips: p10={p10}, p25={p25}, median={med}\n"
        f"Suggested ingest threshold: {p25} (25th percentile of confirmed clips)"
    )
    return status, str(out_path), p25


# ── Split clip into smaller chunks ──────────────────────────────────────────

def split_clip(uid: int, method: str, n_parts: int = 2, min_gap: float = 0.4):
    """
    Replace an utterance's clip with multiple sub-utterances.
      method='vad'  : silero-vad with the given min_gap; finds natural sub-utterances.
      method='time' : split into n_parts equal time slices.
    The original utterance row + clip + backup are deleted.
    Returns (status, [new_uids]).
    """
    uid = int(uid)
    with db() as c:
        row = c.execute("""SELECT u.*, s.id AS session_id FROM utterances u
                           JOIN sessions s ON s.id = u.session_id
                           WHERE u.id = ?""", (uid,)).fetchone()
    if not row:
        return "Utterance not found.", []
    if row["clip_path"] == "(manual)":
        return "Cannot split manual entries (no audio).", []

    clip_path = row["clip_path"]
    sid = int(row["session_id"])
    orig_start_in_source = float(row["start_sec"])
    audio, sr = read_wav_f32(clip_path)
    total_dur = len(audio) / sr

    if method == "vad":
        ranges = vad_chunks(audio, min_gap=float(min_gap), threshold=0.3)
        if len(ranges) < 2:
            return (f"VAD found only {len(ranges)} region(s) — try a smaller "
                    f"min-gap (currently {min_gap}s) or use 'into N parts' mode."), []
    elif method == "time":
        n = max(2, int(n_parts))
        step = total_dur / n
        ranges = [(i * step, (i + 1) * step) for i in range(n)]
    else:
        return f"Unknown split method {method!r}.", []

    session_clips_dir = CLIPS / str(sid)
    session_clips_dir.mkdir(parents=True, exist_ok=True)
    with db() as c:
        next_idx = c.execute(
            "SELECT COALESCE(MAX(clip_index), -1) + 1 FROM utterances WHERE session_id = ?",
            (sid,)).fetchone()[0]

    new_uids = []
    for i, (s, e) in enumerate(ranges):
        sub_audio = audio[int(s * sr) : int(e * sr)]
        if len(sub_audio) < int(0.2 * sr):
            continue
        new_clip_idx = next_idx + i
        new_path = session_clips_dir / f"{new_clip_idx:04d}.wav"
        write_wav_i16(str(new_path), sub_audio, sr)
        try:
            p = extract_pitch(str(new_path))
        except Exception:
            p = None
        with db() as c:
            cur = c.execute("""INSERT INTO utterances
                (session_id, clip_index, clip_path, start_sec, end_sec, dur_sec,
                 speaker_sim, pitch_mean, pitch_min, pitch_max, pitch_range,
                 pitch_slope_hz_per_s, voiced_frac, notes)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sid, new_clip_idx, str(new_path),
                 orig_start_in_source + s, orig_start_in_source + e, e - s,
                 row["speaker_sim"],
                 p["mean"] if p else None,
                 p["min"] if p else None,
                 p["max"] if p else None,
                 p["range"] if p else None,
                 p["slope_hz_per_s"] if p else None,
                 p["voiced_frac"] if p else None,
                 f"split from utterance {uid}"))
            new_uids.append(int(cur.lastrowid))

    if not new_uids:
        return "All sub-chunks were too short (< 0.2s); nothing inserted.", []

    # Remove the original utterance + clip + any backup
    with db() as c:
        c.execute("DELETE FROM utterances WHERE id = ?", (uid,))
    try:
        Path(clip_path).unlink(missing_ok=True)
        _backup_path(uid).unlink(missing_ok=True)
    except Exception:
        pass
    return (f"Split utterance {uid} into {len(new_uids)} chunks ({method}). "
            f"New IDs: {new_uids}."), new_uids


def get_utterance_card_by_uid(uid: int):
    """Like get_next_pending() but for a specific utterance id."""
    if not uid:
        return None
    with db() as c:
        row = c.execute("""SELECT u.*, s.date AS session_date,
                                  s.time AS session_time,
                                  s.source_filename AS source_filename
                           FROM utterances u JOIN sessions s ON s.id = u.session_id
                           WHERE u.id = ?""", (int(uid),)).fetchone()
    return dict(row) if row else None


# ── Manual entry (text + per-word intonation, no audio) ─────────────────────

def manual_session_for_date(date_str: str, time_str: str = None) -> int:
    """Return session id for the '(manual)' session on this date, creating one if needed."""
    with db() as c:
        row = c.execute(
            "SELECT id FROM sessions WHERE source_filename = '(manual)' AND date = ?",
            (date_str,)).fetchone()
        if row:
            return int(row["id"])
        cur = c.execute(
            "INSERT INTO sessions (date, time, source_filename, source_path, notes) "
            "VALUES (?, ?, '(manual)', NULL, 'Manual entries — no audio')",
            (date_str, time_str or None))
        return int(cur.lastrowid)


def save_manual_entry(date_str: str, time_str: str, transcript: str,
                      sentence_type: str, affect: str, echo_source: str,
                      notes: str, words_df):
    """Insert a manual (no-audio) utterance with optional per-word direction overrides."""
    transcript = (transcript or "").strip()
    if not transcript:
        return f"Enter what {CHILD_NAME} said before saving.", _refresh_pending_count()
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")
    sid = manual_session_for_date(date_str.strip(), (time_str or "").strip() or None)

    with db() as c:
        n = c.execute(
            "SELECT COALESCE(MAX(clip_index), -1) + 1 FROM utterances WHERE session_id = ?",
            (sid,)).fetchone()[0]
        cur = c.execute("""INSERT INTO utterances
            (session_id, clip_index, clip_path, start_sec, end_sec, dur_sec,
             transcript, sentence_type, affect, echolalia_source, notes, labeled_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,datetime('now'))""",
            (sid, n, "(manual)", 0.0, 0.0, 0.0,
             transcript, sentence_type or None, affect or None,
             (echo_source or "").strip() or None,
             (notes or "").strip() or None))
        uid = cur.lastrowid

        # Words table — only insert if the user filled in directions
        if words_df is not None:
            try:
                # gr.Dataframe returns a pandas DataFrame (or list of lists in some versions)
                rows = (words_df.values.tolist() if hasattr(words_df, "values")
                        else list(words_df))
            except Exception:
                rows = []
            for i, r in enumerate(rows):
                word = str(r[0]).strip() if len(r) > 0 and r[0] else ""
                direction = str(r[1]).strip().lower() if len(r) > 1 and r[1] else ""
                if not word:
                    continue
                if direction not in ("rising", "flat", "falling", ""):
                    direction = ""
                c.execute("""INSERT INTO words
                    (utterance_id, word_index, word, start_sec, end_sec, direction)
                    VALUES (?,?,?,?,?,?)""",
                    (uid, i, word, 0.0, 0.0, direction or None))
    return f"Saved manual utterance {uid} in session {sid}.", _refresh_pending_count()


def words_from_transcript(transcript: str):
    """Tokenize transcript into [[word, ''], ...] for the editable per-word table."""
    return [[w, ""] for w in re.findall(r"[A-Za-z']+", (transcript or "").strip())]


def delete_utterance_by_id(uid: int):
    """Delete utterance + clip. Also stores its embedding as a 'not-child' negative
    sample so future ingests can reject similar audio more confidently."""
    uid = int(uid)
    add_excluded_embedding(uid, note="deleted from Browse & Edit")
    with db() as c:
        row = c.execute("SELECT clip_path FROM utterances WHERE id = ?", (uid,)).fetchone()
        if row:
            try:
                Path(row["clip_path"]).unlink(missing_ok=True)
            except Exception:
                pass
        c.execute("DELETE FROM utterances WHERE id = ?", (uid,))
    return f"Deleted utterance {uid} (added to not-{CHILD_NAME} set; total now {count_excluded()}).", search_utterances("(all)", "all", ""), _refresh_pending_count()


def session_choices():
    """Dropdown choices for the session filter: '<id>: <date> <source>'."""
    with db() as c:
        rows = c.execute("""SELECT id, date, COALESCE(time, '') AS time, source_filename
                            FROM sessions ORDER BY date DESC, time DESC""").fetchall()
    return ["(all)"] + [f"{r['id']}: {r['date']} {r['time']} {r['source_filename']}"
                        for r in rows]


# ── MLU + vocabulary curves ─────────────────────────────────────────────────

def mlu_and_vocab_by_day():
    """Return a pandas DataFrame with columns day, mlu, cumulative_vocab, utterances."""
    import pandas as pd
    with db() as c:
        rows = c.execute("""SELECT s.date AS day, u.transcript
                            FROM utterances u JOIN sessions s ON s.id = u.session_id
                            WHERE u.transcript IS NOT NULL
                              AND u.transcript != '[skipped]'
                            ORDER BY s.date""").fetchall()
    by_day = {}
    for r in rows:
        by_day.setdefault(r["day"], []).append(r["transcript"])

    seen_vocab = set()
    out = []
    for day in sorted(by_day.keys()):
        utts = by_day[day]
        word_lists = [re.findall(r"[A-Za-z']+", t.lower()) for t in utts]
        word_counts = [len(w) for w in word_lists]
        mlu = round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0
        for words in word_lists:
            seen_vocab.update(words)
        out.append({"day": day, "mlu": mlu,
                    "cumulative_vocab": len(seen_vocab),
                    "utterances": len(utts)})
    if not out:
        return pd.DataFrame(columns=["day", "mlu", "cumulative_vocab", "utterances"])
    return pd.DataFrame(out)


# ── HTML session report (SLP-shareable) ─────────────────────────────────────

def build_html_report(day: str) -> str:
    """Generate a standalone HTML report for one day. Audio clips are linked
    via file:// URIs (clinical/parent-use only — not designed for the web).
    Returns the on-disk path of the written HTML."""
    if not day:
        return None
    with db() as c:
        sessions = c.execute(
            "SELECT * FROM sessions WHERE date = ? ORDER BY time", (day,)).fetchall()
        utts = c.execute("""
            SELECT u.*, s.time AS session_time, s.source_filename
            FROM utterances u JOIN sessions s ON s.id = u.session_id
            WHERE s.date = ?
              AND u.transcript IS NOT NULL
              AND u.transcript NOT IN ('[skipped]', ?)
            ORDER BY s.time NULLS LAST, u.start_sec
        """, (day, UNCLEAR_MARK)).fetchall()
        unclear_count = c.execute("""
            SELECT COUNT(*) FROM utterances u JOIN sessions s ON s.id = u.session_id
            WHERE s.date = ? AND u.transcript = ?
        """, (day, UNCLEAR_MARK)).fetchone()[0]

    if not utts:
        return None

    # Aggregate
    n = len(utts)
    total_speech = sum(u["dur_sec"] for u in utts)
    word_counts = [len(re.findall(r"[A-Za-z']+", u["transcript"].lower())) for u in utts]
    mlu = sum(word_counts) / max(n, 1)
    unique_words = set()
    for u in utts:
        unique_words.update(re.findall(r"[A-Za-z']+", u["transcript"].lower()))
    pitches = [u["pitch_mean"] for u in utts if u["pitch_mean"] is not None]
    pitch_ranges = [u["pitch_range"] for u in utts if u["pitch_range"] is not None]
    avg_pitch = sum(pitches) / len(pitches) if pitches else 0
    avg_range = sum(pitch_ranges) / len(pitch_ranges) if pitch_ranges else 0
    echolalia = [u for u in utts if u["echolalia_source"]]

    # Source attributions table
    src_counts = {}
    for u in echolalia:
        src_counts[u["echolalia_source"]] = src_counts.get(u["echolalia_source"], 0) + 1
    src_rows = "".join(
        f"<tr><td>{src}</td><td>{cnt}</td></tr>"
        for src, cnt in sorted(src_counts.items(), key=lambda x: -x[1])
    ) or "<tr><td colspan=2><em>none flagged</em></td></tr>"

    # Utterance rows with embedded audio
    utt_rows = []
    for u in utts:
        clip_uri = Path(u["clip_path"]).resolve().as_uri() if u["clip_path"] != "(manual)" else ""
        audio_tag = (f'<audio controls preload="none" src="{clip_uri}"></audio>'
                     if clip_uri else "<em>(manual entry)</em>")
        pitch_cell = ""
        if u["pitch_mean"] is not None:
            slope = u["pitch_slope_hz_per_s"] or 0
            arrow = "↗" if slope > 15 else "↘" if slope < -15 else "→"
            pitch_cell = f"{arrow} {u['pitch_mean']:.0f} Hz<br>range {u['pitch_range']:.0f}"
        tag_cell = " · ".join(filter(None, [u["sentence_type"], u["affect"]])) or ""
        echo = u["echolalia_source"] or ""
        utt_rows.append(f"""
        <tr>
          <td class="t">{(u['session_time'] or '')}<br><small>{u['source_filename']}</small></td>
          <td class="t">{u['start_sec']:.1f}s<br><small>({u['dur_sec']:.2f}s)</small></td>
          <td>{u['transcript']}</td>
          <td>{tag_cell}</td>
          <td>{echo}</td>
          <td>{pitch_cell}</td>
          <td>{audio_tag}</td>
        </tr>
        """)

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{CHILD_NAME} Speech Report — {day}</title>
<style>
  body {{ font-family: -apple-system, system-ui, Segoe UI, sans-serif; margin: 24px; max-width: 1200px; }}
  h1 {{ border-bottom: 2px solid #333; padding-bottom: 8px; }}
  .summary {{ background: #f3f4f6; border-radius: 8px; padding: 16px 20px; margin: 16px 0; }}
  .summary span {{ display: inline-block; margin-right: 24px; font-size: 1.1em; }}
  .summary b {{ font-size: 1.3em; color: #1f2937; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th {{ background: #1f2937; color: white; padding: 8px; text-align: left; }}
  td {{ padding: 8px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }}
  tr:hover {{ background: #f9fafb; }}
  td.t {{ white-space: nowrap; color: #6b7280; font-size: 0.9em; }}
  audio {{ width: 240px; height: 32px; }}
  h2 {{ margin-top: 32px; }}
  footer {{ margin-top: 40px; color: #9ca3af; font-size: 0.85em; }}
</style></head><body>

<h1>{CHILD_NAME} Speech Report — {day}</h1>

<div class="summary">
  <span><b>{n}</b> utterances</span>
  <span><b>{sum(word_counts)}</b> words</span>
  <span><b>{mlu:.2f}</b> MLU</span>
  <span><b>{len(unique_words)}</b> unique words</span>
  <span><b>{total_speech:.1f}s</b> speech</span>
  <span><b>{avg_pitch:.0f} Hz</b> avg pitch</span>
  <span><b>{avg_range:.0f} Hz</b> avg range</span>
  <span><b>{unclear_count}</b> unclear (XXX)</span>
</div>

<h2>Echolalia source frequency</h2>
<table><thead><tr><th>Source</th><th>Count</th></tr></thead><tbody>{src_rows}</tbody></table>

<h2>All utterances</h2>
<table><thead><tr>
<th>Time / source</th><th>Start (dur)</th><th>Transcript</th>
<th>Type · affect</th><th>Echo source</th><th>Pitch</th><th>Audio</th>
</tr></thead><tbody>
{''.join(utt_rows)}
</tbody></table>

<footer>
Generated by GLPTracker on {datetime.now().strftime('%Y-%m-%d %H:%M')}.
Audio is linked from local disk — this report is for parent/SLP use, not web hosting.
</footer>
</body></html>
"""
    out = EXPORTS_DIR / f"report-{day}.html"
    out.write_text(html, encoding="utf-8")
    return str(out)


def build_master_report() -> str:
    """Generate a comprehensive HTML report across ALL sessions for SLP review.
    Covers: executive summary, MLU/vocab trend, sentence-type analysis,
    echolalia sources, per-session utterance tables, and vocabulary frequency.
    Returns the path of the written HTML file."""
    with db() as c:
        sessions = c.execute(
            "SELECT * FROM sessions ORDER BY date, time"
        ).fetchall()
        all_utts = c.execute("""
            SELECT u.*, s.date AS session_date, s.time AS session_time,
                   s.source_filename, s.notes AS session_notes
            FROM utterances u JOIN sessions s ON s.id = u.session_id
            WHERE u.transcript IS NOT NULL
              AND u.transcript NOT IN ('[skipped]', ?)
            ORDER BY s.date, s.time NULLS LAST, u.clip_index
        """, (UNCLEAR_MARK,)).fetchall()
        session_utt_counts = {
            r["session_id"]: r["n"]
            for r in c.execute(
                "SELECT session_id, COUNT(*) AS n FROM utterances GROUP BY session_id"
            ).fetchall()
        }

    if not all_utts:
        return None

    # ── Aggregate stats ──────────────────────────────────────────────────────
    def word_list(text):
        return re.findall(r"[A-Za-z']+", text.lower())

    total_utts = len(all_utts)
    all_words = [word_list(u["transcript"]) for u in all_utts]
    flat_words = [w for wl in all_words for w in wl]
    mlu_overall = round(sum(len(wl) for wl in all_words) / max(total_utts, 1), 2)
    unique_vocab = sorted(set(flat_words))
    dates = sorted({u["session_date"] for u in all_utts})
    date_range = f"{dates[0]} – {dates[-1]}" if dates else "—"
    manual_count = sum(1 for u in all_utts if u["clip_path"] == "(manual)")
    audio_count  = total_utts - manual_count
    total_speech = sum(u["dur_sec"] for u in all_utts if u["dur_sec"] > 0)

    # Utterance length distribution (word count buckets)
    len_buckets = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}  # 5 = 5+
    for wl in all_words:
        n = len(wl)
        bucket = min(n, 5) if n >= 1 else 0
        if bucket >= 1:
            len_buckets[bucket] = len_buckets.get(bucket, 0) + 1

    # Most-repeated utterances — flag scripts/gestalts
    transcript_freq = {}
    for u in all_utts:
        t = u["transcript"].strip().lower()
        transcript_freq[t] = transcript_freq.get(t, 0) + 1
    repeated_scripts = sorted(
        [(t, n) for t, n in transcript_freq.items() if n >= 2],
        key=lambda x: -x[1]
    )[:25]
    novel_count = sum(1 for n in transcript_freq.values() if n == 1)

    # Sentence type counts
    type_counts = {}
    for u in all_utts:
        t = u["sentence_type"] or "(unlabeled)"
        type_counts[t] = type_counts.get(t, 0) + 1

    # Affect counts
    affect_counts = {}
    for u in all_utts:
        a = u["affect"] or "(unlabeled)"
        affect_counts[a] = affect_counts.get(a, 0) + 1

    # Echolalia sources
    echo_utts = [u for u in all_utts if u["echolalia_source"]]
    echo_counts = {}
    for u in echo_utts:
        echo_counts[u["echolalia_source"]] = echo_counts.get(u["echolalia_source"], 0) + 1

    # Word frequency
    word_freq = {}
    for w in flat_words:
        word_freq[w] = word_freq.get(w, 0) + 1
    top_words = sorted(word_freq.items(), key=lambda x: -x[1])

    # MLU by day
    by_day = {}
    for u in all_utts:
        by_day.setdefault(u["session_date"], []).append(u["transcript"])
    seen_vocab_running = set()
    mlu_rows = []
    for day in sorted(by_day):
        wlists = [word_list(t) for t in by_day[day]]
        day_mlu = round(sum(len(wl) for wl in wlists) / max(len(wlists), 1), 2)
        day_words = {w for wl in wlists for w in wl}
        new_words = day_words - seen_vocab_running
        seen_vocab_running.update(day_words)
        mlu_rows.append((day, len(by_day[day]), day_mlu,
                          len(seen_vocab_running), len(new_words)))

    # ── HTML helpers ─────────────────────────────────────────────────────────
    def stat(label, value):
        return f"<div class='stat'><div class='stat-val'>{value}</div><div class='stat-lbl'>{label}</div></div>"

    def pct(n, total):
        return f"{n} ({100*n//max(total,1)}%)"

    def table(headers, rows_html):
        ths = "".join(f"<th>{h}</th>" for h in headers)
        return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"

    def tr(*cells, cls=""):
        tds = "".join(f"<td>{c}</td>" for c in cells)
        return f"<tr class='{cls}'>{tds}</tr>"

    # ── Per-session detail sections ──────────────────────────────────────────
    session_sections = []
    for s in sessions:
        sid = s["id"]
        s_utts = [u for u in all_utts if u["session_id"] == sid]
        total_in_session = session_utt_counts.get(sid, 0)
        if not s_utts:
            continue
        s_words = [word_list(u["transcript"]) for u in s_utts]
        s_mlu = round(sum(len(wl) for wl in s_words) / max(len(s_words), 1), 2)
        context = s["notes"] or s["source_filename"]
        utt_rows_html = []
        for u in s_utts:
            pitch_cell = ""
            if u["pitch_mean"] is not None:
                slope = u["pitch_slope_hz_per_s"] or 0
                arrow = "↗" if slope > 15 else "↘" if slope < -15 else "→"
                pitch_cell = f"{arrow} {u['pitch_mean']:.0f} Hz"
            tags = " · ".join(filter(None, [u["sentence_type"], u["affect"]])) or ""
            utt_notes = u["notes"] or ""
            utt_rows_html.append(tr(
                u["transcript"],
                tags,
                u["echolalia_source"] or "",
                utt_notes,
                pitch_cell,
            ))
        source_label = s["source_filename"]
        time_label = s["time"] or ""
        section = f"""
<div class='session-block'>
  <h3>{s['date']} {time_label}
    <span class='session-meta'>— {context}</span>
  </h3>
  <p class='session-stats'>
    {len(s_utts)} utterances shown (of {total_in_session} total) &nbsp;·&nbsp; MLU: {s_mlu}
  </p>
  {table(
    ["Transcript", "Type · Affect", "Echolalia source", "Notes", "Pitch"],
    utt_rows_html
  )}
</div>"""
        session_sections.append(section)

    # ── Sentence type table ──────────────────────────────────────────────────
    type_rows = [tr(t, pct(n, total_utts))
                 for t, n in sorted(type_counts.items(), key=lambda x: -x[1])]
    affect_rows = [tr(a, pct(n, total_utts))
                   for a, n in sorted(affect_counts.items(), key=lambda x: -x[1])]
    echo_rows = ([tr(src, str(cnt))
                  for src, cnt in sorted(echo_counts.items(), key=lambda x: -x[1])]
                 or [tr("<em>none flagged</em>", "0")])
    mlu_trend_rows = [tr(day, utts, mlu, cum_v, f"+{new_v}")
                      for day, utts, mlu, cum_v, new_v in mlu_rows]
    top_word_rows = [tr(w, cnt) for w, cnt in top_words[:100]]

    # ── Assemble HTML ────────────────────────────────────────────────────────
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{CHILD_NAME} — Language Sample Master Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, "Segoe UI", Arial, sans-serif;
         margin: 0; padding: 24px 32px; max-width: 1100px; color: #1f2937; }}
  h1 {{ font-size: 1.6em; border-bottom: 3px solid #1f2937; padding-bottom: 8px; margin-bottom: 4px; }}
  h2 {{ font-size: 1.2em; color: #1f2937; border-bottom: 1px solid #d1d5db;
        padding-bottom: 4px; margin-top: 36px; }}
  h3 {{ font-size: 1.05em; margin: 20px 0 4px; color: #374151; }}
  .session-meta {{ font-weight: normal; font-size: 0.9em; color: #6b7280; }}
  .session-stats {{ margin: 2px 0 8px; font-size: 0.88em; color: #6b7280; }}
  .subtitle {{ color: #6b7280; font-size: 0.9em; margin-bottom: 24px; }}
  .stat-grid {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
  .stat {{ background: #f3f4f6; border-radius: 8px; padding: 12px 18px; min-width: 130px; text-align: center; }}
  .stat-val {{ font-size: 1.7em; font-weight: 700; color: #111827; }}
  .stat-lbl {{ font-size: 0.8em; color: #6b7280; margin-top: 2px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0 16px; font-size: 0.88em; }}
  th {{ background: #1f2937; color: white; padding: 7px 10px; text-align: left; font-weight: 600; }}
  td {{ padding: 6px 10px; border-bottom: 1px solid #e5e7eb; vertical-align: top; }}
  tr:hover td {{ background: #f9fafb; }}
  .session-block {{ margin: 8px 0 24px; padding: 16px; border: 1px solid #e5e7eb;
                    border-radius: 8px; background: #fafafa; }}
  .session-block:hover {{ background: #f3f4f6; }}
  footer {{ margin-top: 48px; padding-top: 12px; border-top: 1px solid #e5e7eb;
            color: #9ca3af; font-size: 0.82em; }}
  @media print {{
    .session-block {{ page-break-inside: avoid; }}
    h2 {{ page-break-before: always; }}
    h2:first-of-type {{ page-break-before: avoid; }}
  }}
</style>
</head><body>

<h1>🎙 {CHILD_NAME} — Language Sample Report</h1>
<p class="subtitle">
  Generated {datetime.now().strftime('%B %d, %Y at %H:%M')} &nbsp;·&nbsp;
  {date_range} &nbsp;·&nbsp; {len(sessions)} sessions
</p>

<h2>Executive Summary</h2>
<div class="stat-grid">
  {stat("Labeled utterances", total_utts)}
  {stat("Overall MLU", mlu_overall)}
  {stat("Unique words", len(unique_vocab))}
  {stat("Total words used", len(flat_words))}
  {stat("Echolalia tagged", f"{len(echo_utts)} ({100*len(echo_utts)//max(total_utts,1)}%)")}
  {stat("Novel utterances", f"{novel_count} ({100*novel_count//max(total_utts,1)}%)")}
  {stat("Sessions", len(sessions))}
  {stat("Date range", date_range)}
</div>

<h2>Utterance Length Distribution</h2>
<p style="font-size:0.88em;color:#6b7280;margin:0 0 8px">
  Word counts per utterance — proxy for GLP stage progression.
  MLU rising toward 4–5+ signals Stage 4/5 novel language.
</p>
{table(
    ["Length", "Count", "%", "Bar"],
    [tr(
        (f"{k} word" if k == 1 else f"{k} words") if k < 5 else "5+ words",
        len_buckets.get(k, 0),
        f"{100*len_buckets.get(k,0)//max(total_utts,1)}%",
        "<div style='background:#3b82f6;height:10px;border-radius:3px;width:" +
        str(min(100*len_buckets.get(k,0)//max(total_utts,1), 100)) + "%'></div>",
    ) for k in [1, 2, 3, 4, 5]]
)}

<h2>Utterance Type & Affect</h2>
<div class="two-col">
  <div>
    <h3>Sentence types</h3>
    {table(["Type", "Count (%)"], type_rows)}
  </div>
  <div>
    <h3>Affect</h3>
    {table(["Affect", "Count (%)"], affect_rows)}
  </div>
</div>

<h2>Echolalia Sources</h2>
{table(["Source", "Utterances"], echo_rows)}

<h2>Repeated Scripts & Gestalts</h2>
<p style="font-size:0.88em;color:#6b7280;margin:0 0 8px">
  Utterances produced 2+ times across all sessions.
  Recurring multi-word chunks are candidate gestalts for GLP stage analysis.
  {novel_count} utterances ({100*novel_count//max(total_utts,1)}%) were produced only once (novel).
</p>
{table(
    ["Utterance", "Times used"],
    [tr(t.capitalize(), n) for t, n in repeated_scripts]
) if repeated_scripts else "<p><em>No utterances repeated 2+ times yet.</em></p>"}

<h2>MLU & Vocabulary by Day</h2>
{table(
    ["Date", "Utterances", "MLU", "Cumulative vocab", "New words"],
    mlu_trend_rows
)}

<h2>Session-by-Session Detail</h2>
{''.join(session_sections)}

<h2>Vocabulary (top 100 words)</h2>
<div class="two-col">
  <div>
    {table(["Word", "Times used"], top_word_rows[:50])}
  </div>
  <div>
    {table(["Word", "Times used"], top_word_rows[50:100])}
  </div>
</div>

<footer>
  Generated by GLPTracker · {datetime.now().strftime('%Y-%m-%d %H:%M')} ·
  {CHILD_NAME} speech data · {total_utts} utterances across {len(sessions)} sessions
</footer>
</body></html>"""

    out = EXPORTS_DIR / f"master-report-{datetime.now().strftime('%Y%m%d-%H%M%S')}.html"
    out.write_text(html, encoding="utf-8")
    return str(out)


def day_words_summary(day: str):
    """Per-word frequency for a day, counted from all transcripts (including
    manual entries). Pitch direction data is overlaid where forced alignment
    ran (audio clips only). Results are case-folded and sorted by frequency."""
    if not day:
        return []
    with db() as c:
        transcripts = c.execute(f"""
            SELECT u.transcript FROM utterances u
            JOIN sessions s ON s.id = u.session_id
            WHERE s.date = ? AND u.transcript IS NOT NULL
              AND u.transcript NOT IN ('[skipped]', '{UNCLEAR_MARK}')
        """, (day,)).fetchall()
        pitch_rows = c.execute("""
            SELECT LOWER(w.word) AS word,
                   ROUND(AVG(w.pitch_mean), 0) AS avg_pitch,
                   SUM(CASE WHEN w.direction = 'rising'  THEN 1 ELSE 0 END) AS rising,
                   SUM(CASE WHEN w.direction = 'flat'    THEN 1 ELSE 0 END) AS flat,
                   SUM(CASE WHEN w.direction = 'falling' THEN 1 ELSE 0 END) AS falling
            FROM words w
            JOIN utterances u ON u.id = w.utterance_id
            JOIN sessions s ON s.id = u.session_id
            WHERE s.date = ?
            GROUP BY LOWER(w.word)
        """, (day,)).fetchall()

    _SKIP = {UNCLEAR_MARK.lower()}
    word_counts: dict[str, int] = {}
    for row in transcripts:
        for w in re.findall(r"[A-Za-z']+", row["transcript"].lower()):
            if w not in _SKIP:
                word_counts[w] = word_counts.get(w, 0) + 1

    pitch_by_word = {r["word"]: r for r in pitch_rows}

    result = []
    for word, count in sorted(word_counts.items(), key=lambda x: (-x[1], x[0])):
        p = pitch_by_word.get(word)
        result.append([
            word, count,
            p["avg_pitch"] if p else None,
            p["rising"]    if p else 0,
            p["flat"]      if p else 0,
            p["falling"]   if p else 0,
        ])
    return result


def global_word_frequency(limit: int = 100):
    """Word frequency across ALL labeled utterances, case-folded, XXX excluded."""
    with db() as c:
        transcripts = c.execute(f"""
            SELECT u.transcript FROM utterances u
            WHERE u.transcript IS NOT NULL
              AND u.transcript NOT IN ('[skipped]', '{UNCLEAR_MARK}')
        """).fetchall()
    skip = {UNCLEAR_MARK.lower()}
    counts: dict[str, int] = {}
    for row in transcripts:
        for w in re.findall(r"[A-Za-z']+", row["transcript"].lower()):
            if w not in skip:
                counts[w] = counts.get(w, 0) + 1
    return [[w, n] for w, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:limit]]


# ── PDF generation via Playwright (headless Chromium, pixel-perfect) ──────────

def _html_to_pdf(html_path: str, pdf_path: str, landscape: bool = False) -> str:
    url = Path(html_path).resolve().as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until='networkidle')
        page.evaluate(
            'function() {'
            '  var s = document.createElement("style");'
            '  s.textContent = "audio { display: none !important; }'
            '    thead { display: table-header-group; }'
            '    tr { page-break-inside: avoid; }'
            '    body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }";'
            '  document.head.appendChild(s);'
            '}'
        )
        page.pdf(
            path=pdf_path,
            format='A4',
            landscape=landscape,
            print_background=True,
            margin={'top': '12mm', 'right': '10mm', 'bottom': '14mm', 'left': '10mm'},
        )
        browser.close()
    return pdf_path


def build_pdf_report(day: str) -> str | None:
    html_path = build_html_report(day)
    if not html_path:
        return None
    pdf_path = str(EXPORTS_DIR / f'report-{day}.pdf')
    _html_to_pdf(html_path, pdf_path, landscape=True)
    return pdf_path


def build_master_pdf() -> str | None:
    html_path = build_master_report()
    if not html_path:
        return None
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    pdf_path = str(EXPORTS_DIR / f'master-report-{stamp}.pdf')
    _html_to_pdf(html_path, pdf_path, landscape=False)
    return pdf_path


def refresh_report():
    days = list_days()
    return (day_summary_rows(),
            gr.Dropdown(choices=days, value=days[0] if days else None))


def load_day_detail(day: str):
    return day_detail_rows(day), day_words_summary(day)


def db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with db() as c:
        c.executescript(SCHEMA)


init_db()


# ── Data safety: backup, vacuum, export ─────────────────────────────────────

BACKUPS_DIR = DATA / "backups"
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = DATA / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def auto_backup_db(keep_last: int = 14):
    """Daily backup of data/speech.db → data/backups/speech-YYYY-MM-DD.db.
    Keeps the most recent `keep_last`; older ones are pruned."""
    if not DB_PATH.exists():
        return None
    today = datetime.now().strftime("%Y-%m-%d")
    out = BACKUPS_DIR / f"speech-{today}.db"
    if not out.exists():
        import sqlite3 as _sq
        src = _sq.connect(str(DB_PATH))
        dst = _sq.connect(str(out))
        with dst:
            src.backup(dst)
        src.close()
        dst.close()
    for old in sorted(BACKUPS_DIR.glob("speech-*.db"))[:-keep_last]:
        try:
            old.unlink()
        except Exception:
            pass
    return out


def vacuum_db():
    with db() as c:
        c.execute("VACUUM")
    return f"VACUUM complete. DB now {DB_PATH.stat().st_size / 1024:.0f} KB."


def export_csv():
    import csv
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    paths = []
    with db() as c:
        for table in ("sessions", "utterances", "words", "excluded_embeddings"):
            cur = c.execute(f"SELECT * FROM {table}")
            cols = [d[0] for d in cur.description]
            out = EXPORTS_DIR / f"{table}-{stamp}.csv"
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for row in cur.fetchall():
                    w.writerow([f"<{len(v)} bytes>" if isinstance(v, bytes) else v
                                for v in row])
            paths.append(str(out))
    return "Exported:\n" + "\n".join(f"  {p}" for p in paths)


# Run startup hygiene
auto_backup_db()


# ── Negative discriminator: learn "not-child" from deletions ────────────────

def add_excluded_embedding(uid: int, note: str = None):
    """Compute and store the ECAPA embedding of an utterance before deletion."""
    uid = int(uid)
    try:
        with db() as c:
            row = c.execute("SELECT clip_path, session_id FROM utterances WHERE id = ?",
                            (uid,)).fetchone()
        if (not row or row["clip_path"] == "(manual)"
                or not Path(row["clip_path"]).exists()):
            return
        emb_model = load_ecapa_model()
        emb = get_speaker_embedding(emb_model, row["clip_path"])
        if emb is None:
            return
        emb = np.asarray(emb).astype(np.float32).flatten()
        with db() as c:
            c.execute("INSERT INTO excluded_embeddings "
                      "(embedding, source_uid, source_session_id, notes) "
                      "VALUES (?, ?, ?, ?)",
                      (emb.tobytes(), uid, int(row["session_id"]), note))
    except Exception:
        pass


def get_excluded_centroid():
    """Mean unit-normalized embedding across all excluded samples, or None."""
    with db() as c:
        rows = c.execute("SELECT embedding FROM excluded_embeddings").fetchall()
    if not rows:
        return None
    embs = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_n = embs / (norms + 1e-9)
    cen = embs_n.mean(axis=0)
    return cen / (np.linalg.norm(cen) + 1e-9)


def count_excluded():
    with db() as c:
        return c.execute("SELECT COUNT(*) FROM excluded_embeddings").fetchone()[0]


def clear_excluded():
    with db() as c:
        c.execute("DELETE FROM excluded_embeddings")
    return "Cleared all excluded entries."


# ── Filename → (date, time) extractor ───────────────────────────────────────

_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
           "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def parse_date_from_filename(fn: str):
    """Best-effort date/time from filename. Returns (date_iso, time_iso) or (None, None)."""
    base = Path(fn).stem

    # PXL_YYYYMMDD_HHMMSSnnn (Pixel default)
    mt = re.search(r'(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})', base)
    if mt:
        return (f"{mt.group(1)}-{mt.group(2)}-{mt.group(3)}",
                f"{mt.group(4)}:{mt.group(5)}:{mt.group(6)}")

    # e.g. "Jan 05 at 3-15 PM" / "Jan 05 at 15-15"
    mt = re.search(r'(\w+)\s+(\d{1,2})\s+at\s+(\d{1,2})-(\d{2})\s*(AM|PM)?',
                   base, re.IGNORECASE)
    if mt:
        mname, day, hour, minute, ampm = mt.groups()
        month = _MONTHS.get(mname.lower()[:3])
        if month:
            year = datetime.now().year
            hour = int(hour)
            if ampm:
                if ampm.upper() == "PM" and hour < 12:
                    hour += 12
                elif ampm.upper() == "AM" and hour == 12:
                    hour = 0
            return (f"{year:04d}-{month:02d}-{int(day):02d}",
                    f"{hour:02d}:{minute}:00")

    return None, None


# ── VAD helpers ──────────────────────────────────────────────────────────────

_FFMPEG_EXE: str | None = None


def _get_ffmpeg() -> str:
    """Return ffmpeg path: system install if available, else imageio_ffmpeg bundle."""
    global _FFMPEG_EXE
    if _FFMPEG_EXE:
        return _FFMPEG_EXE
    import shutil as _shutil
    ff = _shutil.which("ffmpeg")
    if ff:
        _FFMPEG_EXE = ff
        return ff
    try:
        import imageio_ffmpeg as _iff
        _FFMPEG_EXE = _iff.get_ffmpeg_exe()
        return _FFMPEG_EXE
    except Exception:
        _FFMPEG_EXE = "ffmpeg"
        return _FFMPEG_EXE


def to_wav(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    r = subprocess.run(
        [_get_ffmpeg(), "-i", src, "-ar", str(SR), "-ac", "1", "-y", dst],
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='ignore')}")


def ensure_ref_wav(ref_path: str) -> str:
    """Convert reference audio to 16 kHz mono WAV if it isn't already."""
    if Path(ref_path).suffix.lower() == ".wav":
        return ref_path
    out = ROOT / "work" / "ref_converted.wav"
    r = subprocess.run(
        [_get_ffmpeg(), "-i", ref_path, "-ar", str(SR), "-ac", "1", "-y", str(out)],
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"Could not convert reference audio: {r.stderr.decode(errors='ignore')[:300]}"
        )
    return str(out)


def vad_chunks(wav: np.ndarray, min_gap: float = 0.8, threshold: float = 0.3):
    from silero_vad import load_silero_vad, get_speech_timestamps
    model = load_silero_vad()
    ts = get_speech_timestamps(
        torch.tensor(wav, dtype=torch.float32), model,
        sampling_rate=SR, threshold=threshold,
        min_speech_duration_ms=300,
        min_silence_duration_ms=int(min_gap * 1000),
        return_seconds=True,
    )
    return [(float(t["start"]), float(t["end"])) for t in ts]


# ── Ingest ──────────────────────────────────────────────────────────────────

def ingest_file(source_path: str, ref_path: str, date_str: str, time_str: str,
                notes: str, sim_threshold: float = 0.10, progress=gr.Progress(),
                pitch_fallback_hz: float = 250.0,
                discriminator_margin: float = 0.05):
    """
    Process one source file:
      1. ffmpeg -> 16k mono WAV
      2. silero-vad -> speech regions
      3. ECAPA filter vs child reference (sim >= sim_threshold)
      4. Per kept region: save clip, compute pitch features, insert DB row
    """
    progress(0, desc=f"Loading {Path(source_path).name}")
    src = str(Path(source_path).resolve())
    if not date_str:
        date_auto, time_auto = parse_date_from_filename(src)
        date_str = date_auto or datetime.now().strftime("%Y-%m-%d")
        time_str = time_str or time_auto

    # Convert to working WAV in a temp area inside data/
    wavdir = DATA / "_wav_tmp"
    wavdir.mkdir(exist_ok=True)
    wav_path = wavdir / (Path(src).stem + ".wav")
    progress(0.05, desc="Converting audio")
    to_wav(src, str(wav_path))
    audio, sr = read_wav_f32(str(wav_path))  # returns (data, sr)

    # Reference embedding
    progress(0.10, desc="Loading ECAPA model")
    emb_model = load_ecapa_model()
    try:
        ref_emb = get_speaker_embedding(emb_model, ref_path)
    except (FileNotFoundError, OSError) as e:
        raise gr.Error(f"Reference audio not accessible: {ref_path}  ({e})")
    if ref_emb is None:
        raise gr.Error("Reference audio too short - need at least 1 second.")

    # Negative-discriminator centroid (learned from previously-deleted clips)
    excluded_cen = get_excluded_centroid()

    # VAD
    progress(0.20, desc="Running VAD")
    chunks = vad_chunks(audio)

    # Insert session row
    with db() as c:
        cur = c.execute(
            "INSERT INTO sessions (date, time, source_filename, source_path, notes) "
            "VALUES (?, ?, ?, ?, ?)",
            (date_str, time_str or None, Path(src).name, src, notes or None),
        )
        sid = cur.lastrowid

    session_clips_dir = CLIPS / str(sid)
    session_clips_dir.mkdir(parents=True, exist_ok=True)

    inserted = 0
    rejected = 0
    pitch_rescued = 0
    discrim_rejected = 0
    total = max(len(chunks), 1)
    for i, (start, end) in enumerate(chunks):
        progress(0.25 + 0.7 * i / total, desc=f"Chunk {i+1}/{len(chunks)}")
        dur = end - start
        if dur < 0.4:
            continue
        # ECAPA check
        seg_emb = get_speaker_embedding(emb_model, str(wav_path), start, end)
        if seg_emb is None:
            rejected += 1
            continue
        sim = cosine_similarity(ref_emb, seg_emb)

        # Write clip first (we need pitch features regardless)
        seg_audio = audio[int(start * SR) : int(end * SR)]
        clip_path = session_clips_dir / f"{inserted:04d}.wav"
        write_wav_i16(str(clip_path), seg_audio, SR)
        try:
            p = extract_pitch(str(clip_path))
        except Exception:
            p = None

        # Decision logic:
        #   include if sim >= threshold, OR
        #   include if mean pitch >= pitch_fallback_hz (child voice characteristic)
        #     even when ECAPA is uncertain (>= 0.05)
        #   reject if closer to known excluded centroid by `discriminator_margin`
        passes_ecapa = sim >= sim_threshold
        pitch_ok = (p and p.get("mean") is not None
                    and p["mean"] >= pitch_fallback_hz
                    and sim >= 0.05)
        include = passes_ecapa or pitch_ok

        if excluded_cen is not None and include:
            not_sim = cosine_similarity(excluded_cen, seg_emb)
            if not_sim > sim + discriminator_margin:
                discrim_rejected += 1
                include = False

        if not include:
            rejected += 1
            try:
                Path(clip_path).unlink()  # don't leave the unused clip on disk
            except Exception:
                pass
            continue

        if pitch_ok and not passes_ecapa:
            pitch_rescued += 1

        with db() as c:
            c.execute("""INSERT INTO utterances
                (session_id, clip_index, clip_path, start_sec, end_sec, dur_sec,
                 speaker_sim, pitch_mean, pitch_min, pitch_max, pitch_range,
                 pitch_slope_hz_per_s, voiced_frac)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (sid, inserted, str(clip_path), start, end, dur,
                 round(sim, 3),
                 p["mean"] if p else None,
                 p["min"] if p else None,
                 p["max"] if p else None,
                 p["range"] if p else None,
                 p["slope_hz_per_s"] if p else None,
                 p["voiced_frac"] if p else None))
        inserted += 1

    return sid, inserted, rejected, date_str, pitch_rescued, discrim_rejected


def ingest_files_handler(files, ref_path, date_str, time_str, notes,
                         sim_threshold, auto_rebuild_ref,
                         progress=gr.Progress()):
    if not files:
        return ("Upload at least one file.", _refresh_pending_count(),
                ref_path, sim_threshold)

    rebuild_msg = ""
    if auto_rebuild_ref:
        # Active learning: rebuild reference from labels BEFORE ingest so the new
        # files get matched against the latest, richest child reference centroid.
        status, new_path, suggested = rebuild_reference_from_labels(
            min_dur=1.0, max_clips=200)
        if new_path:
            ref_path = new_path
            if suggested is not None:
                sim_threshold = suggested
            rebuild_msg = "[auto-rebuild] " + status + "\n\n"
        else:
            rebuild_msg = f"[auto-rebuild] {status}\n\n"

    if not ref_path:
        ref_path = str(DEFAULT_REF)
    if not Path(ref_path).exists():
        return (rebuild_msg + f"No reference audio found at: {ref_path}\n"
                "Add a 10-30 second WAV of the child's voice to work\\child_reference_raw.wav",
                _refresh_pending_count(), None, sim_threshold)

    try:
        ref_path = ensure_ref_wav(ref_path)
    except RuntimeError as e:
        return (f"Reference audio conversion failed: {e}",
                _refresh_pending_count(), None, sim_threshold)

    summary = [rebuild_msg] if rebuild_msg else []
    summary.append(f"Using reference: {Path(ref_path).name}  ·  threshold: {sim_threshold}  ·  "
                   f"not-{CHILD_NAME} centroid: {count_excluded()} samples")
    for f in files:
        sid, kept, rej, used_date, pitch_rescued, discrim_rejected = ingest_file(
            f, ref_path, date_str.strip(), time_str.strip(),
            notes.strip(), sim_threshold, progress,
        )
        extra = []
        if pitch_rescued:
            extra.append(f"+{pitch_rescued} via pitch fallback")
        if discrim_rejected:
            extra.append(f"-{discrim_rejected} via not-{CHILD_NAME} discriminator")
        extra_str = (" (" + ", ".join(extra) + ")") if extra else ""
        summary.append(f"[{used_date}] {Path(f).name} -> session {sid}: kept {kept}, "
                       f"rejected {rej}{extra_str}")
    return ("\n".join(summary), _refresh_pending_count(),
            ref_path, sim_threshold)


# ── Labeling ────────────────────────────────────────────────────────────────

_ALIGN_BUNDLE = [None]  # lazy-loaded


def get_aligner():
    if _ALIGN_BUNDLE[0] is None:
        import whisperx
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        aligner, meta = whisperx.load_align_model(language_code="en", device=device_str)
        _ALIGN_BUNDLE[0] = (aligner, meta, device_str)
    return _ALIGN_BUNDLE[0]


def get_next_pending():
    with db() as c:
        row = c.execute("""
            SELECT u.*, s.date AS session_date, s.time AS session_time,
                   s.source_filename AS source_filename
            FROM utterances u JOIN sessions s ON s.id = u.session_id
            WHERE u.transcript IS NULL
            ORDER BY s.date DESC, s.time DESC, u.session_id DESC, u.clip_index ASC
            LIMIT 1
        """).fetchone()
    return dict(row) if row else None


def _refresh_pending_count():
    with db() as c:
        n = c.execute("SELECT COUNT(*) FROM utterances WHERE transcript IS NULL").fetchone()[0]
        total = c.execute("SELECT COUNT(*) FROM utterances").fetchone()[0]
    return f"**{n} pending** / {total} total utterances"


def _format_card(row):
    echo_dd = gr.Dropdown(choices=echolalia_choices(), value="",
                          allow_custom_value=True)
    if not row:
        # lbl_audio must be None (not "") — Gradio resolves "" to cwd and crashes
        return ("", None, "*All labeled — nothing pending.*",
                "", "", "", echo_dd, "", _refresh_pending_count())
    pitch_str = ""
    if row["pitch_mean"] is not None:
        slope = row["pitch_slope_hz_per_s"] or 0
        arrow = "↗" if slope > 15 else "↘" if slope < -15 else "→"
        pitch_str = (f"{arrow}  mean **{row['pitch_mean']:.0f} Hz**  |  "
                     f"range {row['pitch_min']:.0f}–{row['pitch_max']:.0f} Hz  |  "
                     f"slope {slope:+.0f} Hz/s  |  voiced {int((row['voiced_frac'] or 0)*100)}%")
    sim = row["speaker_sim"] or 0.0
    # Color-band the speaker similarity so triage is at-a-glance
    if sim >= 0.40:
        sim_badge = f"<span style='background:#16a34a;color:white;padding:2px 8px;border-radius:4px'>{CHILD_NAME} sim {sim:.2f} ✓ high</span>"
    elif sim >= 0.25:
        sim_badge = f"<span style='background:#ca8a04;color:white;padding:2px 8px;border-radius:4px'>{CHILD_NAME} sim {sim:.2f} ⚠ medium</span>"
    else:
        sim_badge = f"<span style='background:#dc2626;color:white;padding:2px 8px;border-radius:4px'>{CHILD_NAME} sim {sim:.2f} ✗ low</span>"
    header = (
        f"**Session:** {row['session_date']} {row['session_time'] or ''}  "
        f"·  **Source:** {row['source_filename']}  \n"
        f"**Utterance #{row['clip_index']}**  ·  **Duration:** {row['dur_sec']:.2f}s  "
        f"·  {sim_badge}  ·  ID `{row['id']}`  \n"
        f"{pitch_str}"
    )
    return (str(row["id"]), row["clip_path"], header,
            "", "", "", echo_dd, "", _refresh_pending_count())


def load_next_card_with_trim():
    """Like load_next_card but also returns trim_start=0, trim_end=dur_sec for the loaded card."""
    row = get_next_pending()
    base = _format_card(row)
    end_default = float(row["dur_sec"]) if row else 0.0
    return base + (0.0, end_default)


def get_most_recently_labeled():
    with db() as c:
        row = c.execute("""
            SELECT u.*, s.date AS session_date, s.time AS session_time,
                   s.source_filename AS source_filename
            FROM utterances u JOIN sessions s ON s.id = u.session_id
            WHERE u.transcript IS NOT NULL AND u.labeled_at IS NOT NULL
            ORDER BY u.labeled_at DESC LIMIT 1
        """).fetchone()
    return dict(row) if row else None


def _format_card_with_existing(row):
    """Like _format_card but pre-fills existing transcript/tags so user can re-edit."""
    base = list(_format_card(row))
    if row:
        base[3] = row.get("transcript") or ""          # lbl_transcript
        base[4] = row.get("sentence_type") or ""       # lbl_sent
        base[5] = row.get("affect") or ""              # lbl_affect
        base[6] = gr.Dropdown(choices=echolalia_choices(),
                               allow_custom_value=True,
                               value=row.get("echolalia_source") or "")
        base[7] = row.get("notes") or ""               # lbl_notes
    return tuple(base)


def load_previous_card_with_trim():
    """Load the most recently labeled utterance into the Label form for re-editing."""
    row = get_most_recently_labeled()
    if not row:
        return _format_card(None) + (0.0, 0.0)
    base = _format_card_with_existing(row)
    end_default = float(row["dur_sec"])
    return base + (0.0, end_default)


def load_next_card():
    return _format_card(get_next_pending())


def _clean_word(raw: str) -> str:
    """Strip leading/trailing punctuation from whisperX word tokens ('today,' → 'today')."""
    return re.sub(r"[^A-Za-z']+", "", raw).strip()


def _per_word_pitch(clip_path: str, words: list):
    """For each aligned word (start/end in clip-local seconds), slice the pitch
    contour and compute mean + slope direction."""
    # Normalize word text — whisperX includes punctuation like "today,"
    words = [{"word": _clean_word(w.get("word", "")),
               "start": w.get("start"), "end": w.get("end")}
              for w in words if _clean_word(w.get("word", ""))]
    p = extract_pitch(clip_path)
    if not p or not p.get("contour"):
        return [{"word": w["word"], "start": w["start"], "end": w["end"],
                 "pitch_mean": None, "pitch_slope_hz_per_s": None, "direction": None}
                for w in words]

    contour = np.asarray(p["contour"])         # 10 ms hop
    voicing = np.asarray(p["voicing"])
    hop_s = 0.01
    result = []
    for w in words:
        s = w.get("start")
        e = w.get("end")
        if s is None or e is None or e <= s:
            result.append({"word": w["word"], "start": s, "end": e,
                           "pitch_mean": None, "pitch_slope_hz_per_s": None, "direction": None})
            continue
        i0 = max(int(s / hop_s), 0)
        i1 = min(int(e / hop_s), len(contour) - 1)
        if i1 <= i0:
            result.append({"word": w["word"], "start": s, "end": e,
                           "pitch_mean": None, "pitch_slope_hz_per_s": None, "direction": None})
            continue
        seg_pitch = contour[i0:i1+1]
        seg_voiced = voicing[i0:i1+1] > 0.5
        if seg_voiced.sum() < 3:
            result.append({"word": w["word"], "start": s, "end": e,
                           "pitch_mean": None, "pitch_slope_hz_per_s": None, "direction": None})
            continue
        vp = seg_pitch[seg_voiced]
        vi = np.where(seg_voiced)[0]
        slope = float(np.polyfit(vi, vp, 1)[0]) * (1 / hop_s)  # Hz/s
        direction = "rising" if slope > 15 else "falling" if slope < -15 else "flat"
        result.append({"word": w["word"], "start": s, "end": e,
                       "pitch_mean": round(float(vp.mean()), 1),
                       "pitch_slope_hz_per_s": round(slope, 1),
                       "direction": direction})
    return result


def save_label(utt_id_text, transcript, sentence_type, affect, echo_source, notes):
    if not utt_id_text or not utt_id_text.strip():
        return ("No utterance loaded.", *load_next_card())
    try:
        utt_id = int(utt_id_text.strip())
    except ValueError:
        return ("Could not parse utterance ID.", *load_next_card())

    transcript = (transcript or "").strip()
    if not transcript:
        return ("Transcript empty — use Skip if you can't tell.", *load_next_card())

    # Look up clip path
    with db() as c:
        row = c.execute("SELECT clip_path FROM utterances WHERE id = ?", (utt_id,)).fetchone()
    if not row:
        return (f"Utterance {utt_id} not found.", *load_next_card())
    clip_path = row["clip_path"]

    # XXX means "couldn't understand" — save as labeled but skip alignment.
    if is_unclear(transcript):
        with db() as c:
            c.execute("""UPDATE utterances
                         SET transcript = ?, sentence_type = ?, affect = ?,
                             echolalia_source = ?, notes = ?,
                             labeled_at = datetime('now')
                         WHERE id = ?""",
                      (UNCLEAR_MARK, sentence_type or None, affect or None,
                       echo_source.strip() or None, notes.strip() or None, utt_id))
            c.execute("DELETE FROM words WHERE utterance_id = ?", (utt_id,))
        return (f"Saved utterance {utt_id} as {UNCLEAR_MARK} (unclear).",
                *load_next_card())

    # Forced alignment of user's text against the audio clip
    word_rows = []
    try:
        import whisperx
        aligner, meta, device_str = get_aligner()
        wx_audio = whisperx.load_audio(clip_path)
        clip_dur = len(wx_audio) / 16000
        fake_segs = [{"text": transcript, "start": 0.0, "end": clip_dur}]
        aligned = whisperx.align(fake_segs, aligner, meta, wx_audio, device_str,
                                 return_char_alignments=False)
        words = []
        for seg in aligned.get("segments", []):
            for w in seg.get("words", []):
                words.append({"word": w.get("word", ""),
                              "start": w.get("start"),
                              "end": w.get("end")})
        word_rows = _per_word_pitch(clip_path, words)
    except Exception as e:
        word_rows = []
        align_err = str(e)
    else:
        align_err = None

    with db() as c:
        c.execute("""UPDATE utterances
                     SET transcript = ?, sentence_type = ?, affect = ?,
                         echolalia_source = ?, notes = ?, labeled_at = datetime('now')
                     WHERE id = ?""",
                  (transcript, sentence_type or None, affect or None,
                   echo_source.strip() or None, notes.strip() or None, utt_id))
        # Clear and re-insert words
        c.execute("DELETE FROM words WHERE utterance_id = ?", (utt_id,))
        for i, w in enumerate(word_rows):
            c.execute("""INSERT INTO words
                (utterance_id, word_index, word, start_sec, end_sec,
                 pitch_mean, pitch_slope_hz_per_s, direction)
                VALUES (?,?,?,?,?,?,?,?)""",
                (utt_id, i, w["word"], w["start"] or 0.0, w["end"] or 0.0,
                 w["pitch_mean"], w["pitch_slope_hz_per_s"], w["direction"]))

    word_summary = "\n".join(
        f"  • {w['word']}: {w['direction'] or '?'}"
        + (f" ({w['pitch_mean']:.0f} Hz, {w['pitch_slope_hz_per_s']:+.0f} Hz/s)"
           if w.get('pitch_mean') is not None else "")
        for w in word_rows
    )
    status = f"Saved utterance {utt_id}.\nPer-word intonation:\n{word_summary or '  (no aligned words)'}"
    if align_err:
        status += f"\n(alignment warning: {align_err})"
    return (status, *load_next_card())


def skip_label(utt_id_text):
    """Skip = mark transcript as '[skipped]' so it doesn't reappear."""
    if not utt_id_text or not utt_id_text.strip():
        return ("Nothing to skip.", *load_next_card())
    try:
        utt_id = int(utt_id_text.strip())
    except ValueError:
        return ("Could not parse utterance ID.", *load_next_card())
    with db() as c:
        c.execute("""UPDATE utterances
                     SET transcript = '[skipped]', labeled_at = datetime('now')
                     WHERE id = ?""", (utt_id,))
    return (f"Skipped utterance {utt_id}.", *load_next_card())


def delete_utterance(utt_id_text):
    if not utt_id_text or not utt_id_text.strip():
        return ("Nothing to delete.", *load_next_card())
    try:
        utt_id = int(utt_id_text.strip())
    except ValueError:
        return ("Could not parse utterance ID.", *load_next_card())
    # Record as not-child so future ingests learn from this
    add_excluded_embedding(utt_id, note="deleted from Label tab")
    with db() as c:
        row = c.execute("SELECT clip_path FROM utterances WHERE id = ?", (utt_id,)).fetchone()
        if row:
            try:
                Path(row["clip_path"]).unlink(missing_ok=True)
            except Exception:
                pass
        c.execute("DELETE FROM utterances WHERE id = ?", (utt_id,))
    return (f"Deleted utterance {utt_id} (added to not-{CHILD_NAME} set: {count_excluded()} total).",
            *load_next_card())


# ── UI ──────────────────────────────────────────────────────────────────────

# Global keyboard shortcuts. Active on the Label tab; ignored when typing in
# text fields. Mapped to elem_id'd buttons via document.getElementById.
#   space        : play/pause the audio
#   ctrl/cmd+enter : Save & Next
#   ctrl/cmd+. (period) : Skip
#   audio rate / loop are reapplied automatically when a new clip loads.
WS_HEAD = """
<link rel="stylesheet" href="https://unpkg.com/wavesurfer.js@6.6.4/dist/wavesurfer.min.css">
<script src="https://unpkg.com/wavesurfer.js@6.6.4/dist/wavesurfer.min.js"></script>
<script src="https://unpkg.com/wavesurfer.js@6.6.4/dist/plugin/wavesurfer.regions.min.js"></script>
<style>
.glp-waveform-wrap { background: #f9fafb; border: 1px solid #e5e7eb;
                     border-radius: 6px; padding: 8px; margin: 8px 0; }
.glp-waveform-help { font-size: 0.82em; color: #6b7280; margin-top: 4px; }
</style>
"""

WAVEFORM_HELP = ('<div class="glp-waveform-help">Click and drag on the '
                 'waveform to select a region — the Start/End inputs below '
                 'update automatically. Drag the region edges to fine-tune. '
                 'Re-drag anywhere to create a fresh selection.</div>')


KEYBOARD_JS = """
() => {
  if (window._glpInstalled) return;
  window._glpInstalled = true;
  window._glpRate = 1.0;
  window._glpLoop = false;
  window._glpAutoplay = false;
  window._glpLastAudioSrc = null;

  // ── WaveSurfer click-drag region selection ─────────────────────────────
  const setupWS = (waveformId, audioCompId, startInputId, endInputId) => {
    const tryInit = () => {
      const container = document.getElementById(waveformId);
      if (!container) return false;
      if (container._wsInst) return true;
      if (typeof WaveSurfer === 'undefined' || !WaveSurfer.regions) return false;

      const ws = WaveSurfer.create({
        container: '#' + waveformId,
        waveColor: '#94a3b8',
        progressColor: '#2563eb',
        cursorColor: '#dc2626',
        height: 80, barWidth: 2, barRadius: 1, responsive: true,
        plugins: [
          WaveSurfer.regions.create({
            dragSelection: { slop: 5, color: 'rgba(34, 197, 94, 0.25)' }
          })
        ]
      });
      container._wsInst = ws;

      let currentSrc = null;
      setInterval(() => {
        const audio = document.querySelector('#' + audioCompId + ' audio');
        const src = audio && audio.src;
        if (src && src !== currentSrc && !src.endsWith('/')) {
          currentSrc = src;
          try {
            ws.load(src);
            ws.once('ready', () => {
              Object.values(ws.regions.list || {}).forEach(r => r.remove());
            });
          } catch (e) {}
        } else if (!src && currentSrc) {
          currentSrc = null;
          try { ws.empty(); } catch(e) {}
        }
      }, 500);

      const updateInputs = (region) => {
        const startEl = document.querySelector('#' + startInputId + ' input[type=number]');
        const endEl   = document.querySelector('#' + endInputId   + ' input[type=number]');
        if (startEl) {
          startEl.value = region.start.toFixed(2);
          startEl.dispatchEvent(new Event('input', { bubbles: true }));
          startEl.dispatchEvent(new Event('change', { bubbles: true }));
        }
        if (endEl) {
          endEl.value = region.end.toFixed(2);
          endEl.dispatchEvent(new Event('input', { bubbles: true }));
          endEl.dispatchEvent(new Event('change', { bubbles: true }));
        }
      };
      ws.on('region-created', (region) => {
        Object.values(ws.regions.list).forEach(r => {
          if (r.id !== region.id) r.remove();
        });
        updateInputs(region);
      });
      ws.on('region-update-end', updateInputs);
      ws.on('region-updated', updateInputs);
      return true;
    };
    // Retry until WaveSurfer and the container are both present
    const tick = () => { if (!tryInit()) setTimeout(tick, 300); };
    tick();
  };
  setupWS('lbl-waveform', 'lbl-audio', 'lbl-trim-start', 'lbl-trim-end');
  setupWS('br-waveform',  'br-audio',  'br-trim-start',  'br-trim-end');

  const click = (id) => { const b = document.getElementById(id); if (b) b.click(); };
  const reapplyAudio = () => {
    document.querySelectorAll('audio').forEach(a => {
      try {
        a.playbackRate = window._glpRate;
        a.loop = window._glpLoop;
        if (window._glpAutoplay && a.src && a.src !== window._glpLastAudioSrc) {
          window._glpLastAudioSrc = a.src;
          a.play().catch(() => {});
        }
      } catch (e) {}
    });
  };
  const obs = new MutationObserver(reapplyAudio);
  obs.observe(document.body, {childList: true, subtree: true, attributes: true,
                              attributeFilter: ['src']});

  document.addEventListener('keydown', (e) => {
    const t = e.target;
    const inField = t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA'
                          || (t.isContentEditable && t.isContentEditable !== 'false'));
    if (e.code === 'Space' && !inField) {
      const a = document.querySelector('audio');
      if (a) { e.preventDefault(); a.paused ? a.play() : a.pause(); }
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.code === 'Enter') {
      e.preventDefault(); click('glp-save-btn'); return;
    }
    if ((e.ctrlKey || e.metaKey) && (e.code === 'Period' || e.key === '.')) {
      e.preventDefault(); click('glp-skip-btn'); return;
    }
    if ((e.ctrlKey || e.metaKey) && (e.code === 'KeyP' || e.key === 'p')) {
      e.preventDefault(); click('glp-prev-btn'); return;
    }
    if ((e.ctrlKey || e.metaKey) && (e.code === 'KeyR' || e.key === 'r')) {
      e.preventDefault(); click('glp-reload-btn'); return;
    }
  });
}
"""

JS_SET_RATE = "(v) => { window._glpRate = v; document.querySelectorAll('audio').forEach(a => a.playbackRate = v); }"
JS_SET_LOOP = "(v) => { window._glpLoop = v; document.querySelectorAll('audio').forEach(a => a.loop = v); }"
JS_SET_AUTOPLAY = "(v) => { window._glpAutoplay = !!v; }"


with gr.Blocks(title="GLP Tracker", js=KEYBOARD_JS, head=WS_HEAD) as app:

    # ── First-run setup panel ─────────────────────────────────────────────────
    with gr.Column(visible=_IS_FIRST_RUN, elem_id="glp-setup-panel") as setup_panel:
        gr.Markdown("## 👋 Welcome to GLP Tracker!")
        gr.Markdown(
            "Enter the child's name before you begin. "
            "It will appear as a label throughout the app and can be changed "
            "any time in the **Maintenance → Settings** section."
        )
        setup_name_in = gr.Textbox(
            label="Child's name",
            placeholder="e.g. Alex, Emma, Sam…",
            max_lines=1,
        )
        setup_btn = gr.Button("▶ Get Started", variant="primary", size="lg")
        setup_status = gr.Markdown("")
        gr.Markdown("---")

    _NO_REF = not DEFAULT_REF.exists()
    with gr.Column(visible=_NO_REF, elem_id="glp-ref-panel") as ref_setup_panel:
        gr.Markdown("## Step 2 — Add Reference Audio")
        gr.Markdown(
            f"GLP Tracker needs a short recording of **{CHILD_NAME}'s voice alone** to "
            "recognize the child during ingest. This is the most important setup step.\n\n"
            "**Requirements:**\n"
            "- 10–30 seconds of the child speaking clearly\n"
            "- No other voices or music in the background\n"
            "- Any audio format: WAV, MP3, M4A, etc.\n\n"
            "Upload your reference clip below. It will be saved automatically to "
            f"`work\\{DEFAULT_REF.name}` and used as the default for all future ingests."
        )
        ref_wiz_upload = gr.File(
            label="Child's voice reference (any audio format)",
            file_count="single", type="filepath",
            file_types=["audio", ".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg"],
        )
        with gr.Row():
            ref_wiz_save_btn = gr.Button("Save reference & continue", variant="primary")
            ref_wiz_skip_btn = gr.Button("Skip for now")
        ref_wiz_status = gr.Markdown("")
        gr.Markdown("---")

    main_header = gr.Markdown(f"# 🎙 GLP Tracker — {CHILD_NAME} Speech Labeling")
    pending_md = gr.Markdown(_refresh_pending_count())

    with gr.Tab("Ingest"):
        ing_intro_md = gr.Markdown(
            f"**Drop one or more audio/video files.** Each is split into "
            f"{CHILD_NAME}-only utterance chunks via VAD + ECAPA matching, then saved "
            "to the database. Date is auto-extracted from the filename when "
            "possible; override below if needed."
        )
        ing_files = gr.File(
            label="Source files (audio/video)",
            file_count="multiple", type="filepath",
            file_types=["audio", "video", ".m4a", ".mp3", ".mp4", ".mov",
                        ".wav", ".aac", ".flac", ".ogg", ".webm", ".mkv"],
        )
        with gr.Row():
            ing_ref = gr.File(
                label=f"{CHILD_NAME} reference (default: {DEFAULT_REF.name})",
                file_count="single", type="filepath",
                value=str(DEFAULT_REF) if DEFAULT_REF.exists() else None,
            )
            ing_thresh = gr.Slider(
                0.0, 1.0, value=0.10, step=0.05,
                label=f"{CHILD_NAME} similarity threshold (low = recall everything plausible)",
                info="0.10 = aggressive recall (delete false positives in Browse & Edit). "
                     "Auto-set from your confirmed-clip distribution if auto-rebuild is on.",
            )
        with gr.Row():
            ing_date = gr.Textbox(label="Date override (YYYY-MM-DD)",
                                  placeholder="leave blank to auto-detect")
            ing_time = gr.Textbox(label="Time override (HH:MM:SS)",
                                  placeholder="optional")
        ing_notes = gr.Textbox(label="Session notes (optional)", lines=2,
                               placeholder="context — where, mood, who was there")
        ing_auto_rebuild = gr.Checkbox(
            value=True,
            label=f"🔄 Auto-rebuild {CHILD_NAME} reference from labels before ingest (active learning)",
            info=f"Before ingesting, concatenates your confirmed-{CHILD_NAME} clips into a "
                 "fresh reference and sets the threshold from their actual "
                 "similarity distribution. Every ingest benefits from every label.",
        )
        ing_btn = gr.Button("▶ Process files", variant="primary")
        ing_out = gr.Textbox(label="Ingest log", lines=12, interactive=False)

        gr.Markdown("---")
        gr.Markdown("### 🎯 Self-improving reference")
        ref_intro_md = gr.Markdown(
            f"Once you've labeled some utterances, rebuild the {CHILD_NAME} reference "
            f"by concatenating your confirmed-{CHILD_NAME} clips. The more labels you "
            "accumulate, the more comprehensive the reference embedding "
            f"becomes — fewer false positives, fewer missed-{CHILD_NAME} chunks on "
            "future ingests. The suggested similarity threshold comes from "
            "the actual distribution of your confirmed clips."
        )
        with gr.Row():
            ref_min_dur = gr.Slider(0.4, 3.0, value=1.0, step=0.1,
                                     label="Min clip duration to include (sec)")
            ref_max_clips = gr.Slider(10, 300, value=50, step=10,
                                       label="Max clips to include")
            ref_build_btn = gr.Button("🎯 Build reference from labels",
                                       variant="primary")
        ref_build_status = gr.Textbox(label="Build status",
                                       lines=4, interactive=False)

        def _build_ref(min_dur, max_clips):
            status, path, suggested = rebuild_reference_from_labels(
                float(min_dur), int(max_clips))
            if path:
                # Update the reference picker and the similarity threshold
                return (status, path, suggested if suggested is not None else 0.30)
            return (status, None, 0.30)
        ref_build_btn.click(
            _build_ref,
            inputs=[ref_min_dur, ref_max_clips],
            outputs=[ref_build_status, ing_ref, ing_thresh],
        )
        ing_btn.click(
            ingest_files_handler,
            inputs=[ing_files, ing_ref, ing_date, ing_time, ing_notes, ing_thresh,
                    ing_auto_rebuild],
            outputs=[ing_out, pending_md, ing_ref, ing_thresh],
        )

    with gr.Tab("Label"):
        lbl_intro_md = gr.Markdown(
            f"**One utterance at a time.** Play the clip, type what {CHILD_NAME} said, "
            "pick sentence type/affect, hit Save. Per-word intonation is "
            "computed automatically from your text via wav2vec2 forced alignment."
        )

        lbl_utt_id = gr.Textbox(visible=False, value="")
        lbl_audio = gr.Audio(label="Audio", type="filepath", interactive=False,
                              elem_id="lbl-audio")
        gr.HTML('<div class="glp-waveform-wrap"><div id="lbl-waveform"></div>'
                + WAVEFORM_HELP + '</div>')
        with gr.Row():
            lbl_speed = gr.Slider(0.25, 2.0, value=1.0, step=0.25,
                                   label="Playback speed")
            lbl_loop = gr.Checkbox(value=False, label="Loop clip")
            lbl_autoplay = gr.Checkbox(value=False, label="🔊 Auto-play next clip")
        with gr.Row():
            lbl_trim_mode = gr.Radio(
                choices=["keep", "delete"], value="keep",
                label="Action on selection",
                info="keep = trim out everything outside the range; delete = cut the range out, keep the rest",
            )
        with gr.Row():
            lbl_trim_start = gr.Number(value=0.0, label="Start (sec)",
                                        precision=2, minimum=0,
                                        elem_id="lbl-trim-start")
            lbl_trim_end = gr.Number(value=0.0, label="End (sec)",
                                      precision=2, minimum=0,
                                      elem_id="lbl-trim-end")
        with gr.Row():
            lbl_preview_btn = gr.Button("▶ Preview selection", size="sm")
            lbl_apply_btn = gr.Button("✂ Apply", variant="primary", size="sm")
            lbl_undo_btn = gr.Button("↶ Undo last change", size="sm")
        lbl_preview_audio = gr.Audio(label="Preview (what the clip will sound like)",
                                      type="filepath", interactive=False)

        with gr.Accordion("✂✂ Split this clip into smaller chunks", open=False):
            gr.Markdown("Replaces this utterance with multiple new ones, one per "
                        "detected sub-region. After split, the Label tab jumps to "
                        "the first new chunk.")
            with gr.Row():
                lbl_split_method = gr.Radio(
                    choices=["vad", "time"], value="vad",
                    label="Split method",
                    info="vad = re-detect speech regions with silero-vad; time = N equal-time parts",
                )
            with gr.Row():
                lbl_split_n = gr.Number(value=2, label="N parts (time mode only)",
                                         precision=0, minimum=2)
                lbl_split_gap = gr.Slider(0.1, 2.0, value=0.4, step=0.05,
                                           label="VAD min-gap (sec)")
                lbl_split_btn = gr.Button("✂✂ Split now", variant="primary")

        lbl_header = gr.Markdown("*Loading...*")

        with gr.Row():
            lbl_transcript = gr.Textbox(label=f"What did {CHILD_NAME} say?", lines=2,
                                        placeholder="type the actual words — phonetic if needed")
        with gr.Row():
            lbl_sent = gr.Dropdown(SENTENCE_TYPES, label="Sentence type", value="")
            lbl_affect = gr.Dropdown(AFFECT_OPTIONS, label="Affect", value="")
        lbl_echo = gr.Dropdown(
            choices=echolalia_choices(), value="",
            allow_custom_value=True,
            label="Echolalia source (optional)",
            info='Pick from previously-used sources or type a new one (e.g. "Daniel Tiger - sharing")',
        )
        lbl_notes = gr.Textbox(label="Notes (optional)", lines=1)

        with gr.Row():
            save_btn   = gr.Button("💾 Save & Next  [Ctrl+Enter]",
                                    variant="primary", elem_id="glp-save-btn")
            prev_btn   = gr.Button("◀ Previous  [Ctrl+P]", elem_id="glp-prev-btn")
            skip_btn   = gr.Button("⏭ Skip  [Ctrl+.]", elem_id="glp-skip-btn")
            delete_btn = gr.Button(f"🗑 Delete (not {CHILD_NAME})", variant="stop")
            reload_btn = gr.Button("🔄 Reload  [Ctrl+R]", elem_id="glp-reload-btn")
        gr.Markdown(
            "*Shortcuts: `space` play/pause · `Ctrl+Enter` save & next · "
            "`Ctrl+P` previous · `Ctrl+.` skip · `Ctrl+R` reload · type `XXX` for unclear.*"
        )

        with gr.Accordion(f"🎯 Rebuild {CHILD_NAME} reference from current labels", open=False):
            lbl_rebuild_md = gr.Markdown(
                f"Pulls every confirmed-{CHILD_NAME} clip from the DB, concatenates "
                "them into a richer reference, and reports the suggested "
                "ingest threshold. The Ingest tab's reference picker and "
                "threshold slider are auto-updated."
            )
            lbl_rebuild_btn = gr.Button("🎯 Rebuild now", variant="primary", size="sm")
            lbl_rebuild_status = gr.Textbox(label="Rebuild status",
                                              lines=4, interactive=False)
        lbl_status = gr.Textbox(label="Status / per-word intonation",
                                lines=8, interactive=False)

        OUTPUTS_CARD = [lbl_utt_id, lbl_audio, lbl_header,
                        lbl_transcript, lbl_sent, lbl_affect, lbl_echo, lbl_notes, pending_md]
        OUTPUTS_CARD_WITH_TRIM = [*OUTPUTS_CARD, lbl_trim_start, lbl_trim_end]
        OUTPUTS_SAVE = [lbl_status, *OUTPUTS_CARD_WITH_TRIM]

        def _save_label_with_trim(uid, t, s, a, e, n):
            status, *card = save_label(uid, t, s, a, e, n)
            # find new dur to populate trim_end
            new_row = get_next_pending()
            end = float(new_row["dur_sec"]) if new_row else 0.0
            return (status, *card, 0.0, end)

        def _skip_label_with_trim(uid):
            status, *card = skip_label(uid)
            new_row = get_next_pending()
            end = float(new_row["dur_sec"]) if new_row else 0.0
            return (status, *card, 0.0, end)

        def _delete_label_with_trim(uid):
            status, *card = delete_utterance(uid)
            new_row = get_next_pending()
            end = float(new_row["dur_sec"]) if new_row else 0.0
            return (status, *card, 0.0, end)

        def _reload_same_uid(uid_str):
            """Re-fetch the currently-loaded utterance (no advancement)."""
            try:
                uid = int(uid_str)
            except (TypeError, ValueError):
                return None
            with db() as c:
                row = c.execute("""SELECT u.*, s.date AS session_date,
                                          s.time AS session_time,
                                          s.source_filename AS source_filename
                                   FROM utterances u JOIN sessions s ON s.id = u.session_id
                                   WHERE u.id = ?""", (uid,)).fetchone()
            return dict(row) if row else None

        def _apply_modify(uid, start, end, mode):
            if not uid or not uid.strip():
                row = get_next_pending()
                end_default = float(row["dur_sec"]) if row else 0.0
                return ("No utterance loaded.", *_format_card(row), 0.0, end_default)
            status, _path = modify_clip(int(uid), float(start or 0),
                                         float(end or 0), mode)
            row = _reload_same_uid(uid)
            card = _format_card(row)
            end_default = float(row["dur_sec"]) if row else 0.0
            return (status, *card, 0.0, end_default)

        def _apply_undo(uid):
            if not uid or not uid.strip():
                row = get_next_pending()
                end_default = float(row["dur_sec"]) if row else 0.0
                return ("Nothing loaded.", *_format_card(row), 0.0, end_default)
            status, _path = undo_clip(int(uid))
            row = _reload_same_uid(uid)
            card = _format_card(row)
            end_default = float(row["dur_sec"]) if row else 0.0
            return (status, *card, 0.0, end_default)

        def _do_preview(uid, start, end, mode):
            return preview_range(uid, start, end, mode)

        save_btn.click(
            _save_label_with_trim,
            inputs=[lbl_utt_id, lbl_transcript, lbl_sent, lbl_affect, lbl_echo, lbl_notes],
            outputs=OUTPUTS_SAVE,
        )
        skip_btn.click(_skip_label_with_trim, inputs=[lbl_utt_id], outputs=OUTPUTS_SAVE)
        delete_btn.click(_delete_label_with_trim, inputs=[lbl_utt_id], outputs=OUTPUTS_SAVE)
        lbl_apply_btn.click(
            _apply_modify,
            inputs=[lbl_utt_id, lbl_trim_start, lbl_trim_end, lbl_trim_mode],
            outputs=OUTPUTS_SAVE,
        )
        lbl_undo_btn.click(_apply_undo, inputs=[lbl_utt_id], outputs=OUTPUTS_SAVE)
        lbl_preview_btn.click(
            _do_preview,
            inputs=[lbl_utt_id, lbl_trim_start, lbl_trim_end, lbl_trim_mode],
            outputs=[lbl_preview_audio],
        )

        def _do_split(uid, method, n_parts, min_gap):
            if not uid or not uid.strip():
                return ("No utterance loaded.", *load_next_card_with_trim())
            status, new_uids = split_clip(int(uid), method, int(n_parts), float(min_gap))
            if not new_uids:
                # Reload the same utterance — split failed
                row = _reload_same_uid(uid)
                card = _format_card(row)
                end_default = float(row["dur_sec"]) if row else 0.0
                return (status, *card, 0.0, end_default)
            # Jump to first new sub-chunk
            row = get_utterance_card_by_uid(new_uids[0])
            card = _format_card(row)
            end_default = float(row["dur_sec"]) if row else 0.0
            return (status, *card, 0.0, end_default)
        lbl_split_btn.click(
            _do_split,
            inputs=[lbl_utt_id, lbl_split_method, lbl_split_n, lbl_split_gap],
            outputs=OUTPUTS_SAVE,
        )

        def _rebuild_from_label_tab():
            status, path, suggested = rebuild_reference_from_labels(
                min_dur=1.0, max_clips=200)
            # Update the Ingest tab's reference picker + threshold so next ingest uses them
            if path:
                return (status, path, suggested if suggested is not None else 0.10)
            return (status, None, 0.10)
        lbl_rebuild_btn.click(
            _rebuild_from_label_tab,
            outputs=[lbl_rebuild_status, ing_ref, ing_thresh],
        )

        reload_btn.click(load_next_card_with_trim, outputs=OUTPUTS_CARD_WITH_TRIM)

        prev_btn.click(load_previous_card_with_trim, outputs=OUTPUTS_CARD_WITH_TRIM)

        # Audio speed + loop + autoplay reapply via JS (no Python round-trip)
        lbl_speed.change(None, [lbl_speed], None, js=JS_SET_RATE)
        lbl_loop.change(None, [lbl_loop], None, js=JS_SET_LOOP)
        lbl_autoplay.change(None, [lbl_autoplay], None, js=JS_SET_AUTOPLAY)

        # Auto-load first card on app start with trim defaults
        app.load(load_next_card_with_trim, outputs=OUTPUTS_CARD_WITH_TRIM)

    with gr.Tab("Browse & Edit"):
        gr.Markdown("**Edit any utterance.** Audio is locked; everything else is "
                    "editable. Changing the transcript re-runs forced alignment "
                    "and recomputes per-word pitch.")
        with gr.Row():
            br_session = gr.Dropdown(choices=session_choices(), value="(all)",
                                      label="Session filter")
            br_status = gr.Dropdown(choices=["all", "labeled", "pending", "skipped"],
                                     value="all", label="Status")
            br_search = gr.Textbox(label="Transcript contains", placeholder="optional")
            br_refresh = gr.Button("🔄 Refresh", size="sm")
        br_table = gr.Dataframe(
            value=search_utterances("(all)", "all", ""),
            headers=["id", "date", "time", "source", "dur", "sim",
                     "transcript", "type", "affect", "echo_src"],
            datatype=["number", "str", "str", "str", "number", "number",
                      "str", "str", "str", "str"],
            interactive=False, wrap=True, label="Click a row to edit",
        )

        gr.Markdown("### Editing")
        br_utt_id = gr.Textbox(visible=False)
        br_audio = gr.Audio(label="Audio (read-only)", type="filepath",
                             interactive=False, elem_id="br-audio")
        gr.HTML('<div class="glp-waveform-wrap"><div id="br-waveform"></div>'
                + WAVEFORM_HELP + '</div>')
        with gr.Row():
            br_speed = gr.Slider(0.25, 2.0, value=1.0, step=0.25, label="Playback speed")
            br_loop = gr.Checkbox(value=False, label="Loop clip")
        with gr.Row():
            br_trim_mode = gr.Radio(
                choices=["keep", "delete"], value="keep",
                label="Action on selection",
                info="keep = trim everything outside the range; delete = cut the range, keep the rest",
            )
        with gr.Row():
            br_trim_start = gr.Number(value=0.0, label="Start (sec)",
                                       precision=2, minimum=0,
                                       elem_id="br-trim-start")
            br_trim_end = gr.Number(value=0.0, label="End (sec)",
                                     precision=2, minimum=0,
                                     elem_id="br-trim-end")
        with gr.Row():
            br_preview_btn = gr.Button("▶ Preview selection", size="sm")
            br_apply_btn = gr.Button("✂ Apply", variant="primary", size="sm")
            br_undo_btn = gr.Button("↶ Undo last change", size="sm")
        br_preview_audio = gr.Audio(label="Preview", type="filepath", interactive=False)
        br_meta = gr.Markdown("*Select a row above to load it.*")
        br_transcript = gr.Textbox(label="Transcript", lines=2)
        with gr.Row():
            br_sent = gr.Dropdown(SENTENCE_TYPES, label="Sentence type", value="")
            br_affect = gr.Dropdown(AFFECT_OPTIONS, label="Affect", value="")
        br_echo = gr.Dropdown(
            choices=echolalia_choices(), value="",
            allow_custom_value=True,
            label="Echolalia source",
            info="Pick from existing or type a new one",
        )
        br_notes = gr.Textbox(label="Notes", lines=1)
        with gr.Row():
            br_save_btn = gr.Button("💾 Save changes", variant="primary")
            br_delete_btn = gr.Button("🗑 Delete utterance", variant="stop")
        br_status_out = gr.Textbox(label="Status", interactive=False)

        gr.Markdown("---\n### Bulk delete (all currently-visible rows)")
        gr.Markdown("Filters above narrow the table; this button deletes **every row "
                    "shown** plus their clip files. Type `DELETE` to enable.")
        with gr.Row():
            br_bulk_confirm = gr.Textbox(label="Type DELETE to confirm", scale=2)
            br_bulk_btn = gr.Button("🗑 Delete all filtered", variant="stop", scale=1)
        br_bulk_status = gr.Textbox(label="Bulk delete status", interactive=False)

        def _bulk_delete(df, confirm, sess, status, q):
            if (confirm or "").strip() != "DELETE":
                return ("Confirmation phrase incorrect — type DELETE exactly to enable.",
                        df, "")
            try:
                ids = [int(x) for x in df["id"].tolist()]
            except Exception:
                return "No rows in current view.", df, ""
            for uid in ids:
                add_excluded_embedding(uid, note="bulk-deleted from Browse & Edit")
                with db() as c:
                    row = c.execute("SELECT clip_path FROM utterances WHERE id = ?",
                                    (uid,)).fetchone()
                    if row:
                        try:
                            Path(row["clip_path"]).unlink(missing_ok=True)
                        except Exception:
                            pass
                    c.execute("DELETE FROM utterances WHERE id = ?", (uid,))
            return (f"Deleted {len(ids)} utterance(s); not-{CHILD_NAME} set now {count_excluded()}.",
                    search_utterances(sess, status, q), "")
        br_bulk_btn.click(
            _bulk_delete,
            inputs=[br_table, br_bulk_confirm, br_session, br_status, br_search],
            outputs=[br_bulk_status, br_table, br_bulk_confirm],
        )

        br_speed.change(None, [br_speed], None, js=JS_SET_RATE)
        br_loop.change(None, [br_loop], None, js=JS_SET_LOOP)

        def _load_for_edit(evt: gr.SelectData, df):
            echo_dd = gr.Dropdown(choices=echolalia_choices(),
                                  allow_custom_value=True, value="")
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                uid = int(df.iloc[row_idx, 0])
            except Exception:
                return ("", None, "*Could not load row.*",
                        "", "", "", echo_dd, "")
            row = get_utterance(uid)
            if not row:
                return ("", None, "*Utterance not found.*",
                        "", "", "", echo_dd, "")
            meta_md = (
                f"**ID {row['id']}** · session {row['session_date']} "
                f"{row['session_time'] or ''} · "
                f"start {row['start_sec']:.1f}s · dur {row['dur_sec']:.2f}s · "
                f"{CHILD_NAME} sim {row['speaker_sim']:.2f}"
            )
            if row.get("pitch_mean") is not None:
                slope = row.get("pitch_slope_hz_per_s") or 0
                arrow = "↗" if slope > 15 else "↘" if slope < -15 else "→"
                meta_md += (f"  \n{arrow} {row['pitch_mean']:.0f} Hz · "
                            f"range {row['pitch_range']:.0f} · "
                            f"voiced {int((row['voiced_frac'] or 0)*100)}%")
            echo_val = row.get("echolalia_source") or ""
            echo_dd = gr.Dropdown(choices=echolalia_choices(),
                                  allow_custom_value=True, value=echo_val)
            return (str(uid), row["clip_path"], meta_md,
                    row.get("transcript") or "",
                    row.get("sentence_type") or "",
                    row.get("affect") or "",
                    echo_dd,
                    row.get("notes") or "")

        BR_EDIT_OUT = [br_utt_id, br_audio, br_meta,
                        br_transcript, br_sent, br_affect, br_echo, br_notes]
        BR_EDIT_OUT_WITH_TRIM = [*BR_EDIT_OUT, br_trim_start, br_trim_end]

        def _load_for_edit_with_trim(evt: gr.SelectData, df):
            out = _load_for_edit(evt, df)
            uid_str = out[0]
            end = 0.0
            if uid_str:
                row = get_utterance(int(uid_str))
                if row:
                    end = float(row["dur_sec"])
            return (*out, 0.0, end)
        br_table.select(_load_for_edit_with_trim, inputs=[br_table],
                        outputs=BR_EDIT_OUT_WITH_TRIM)

        def _apply_modify_browse(uid, start, end, mode):
            if not uid or not uid.strip():
                return "No utterance loaded.", None, 0.0, 0.0
            status, path = modify_clip(int(uid), float(start or 0), float(end or 0), mode)
            row = get_utterance(int(uid))
            new_end = float(row["dur_sec"]) if row else 0.0
            return status, path, 0.0, new_end

        def _apply_undo_browse(uid):
            if not uid or not uid.strip():
                return "No utterance loaded.", None, 0.0, 0.0
            status, path = undo_clip(int(uid))
            row = get_utterance(int(uid))
            new_end = float(row["dur_sec"]) if row else 0.0
            return status, path, 0.0, new_end

        br_apply_btn.click(
            _apply_modify_browse,
            inputs=[br_utt_id, br_trim_start, br_trim_end, br_trim_mode],
            outputs=[br_status_out, br_audio, br_trim_start, br_trim_end],
        )
        br_undo_btn.click(
            _apply_undo_browse, inputs=[br_utt_id],
            outputs=[br_status_out, br_audio, br_trim_start, br_trim_end],
        )
        br_preview_btn.click(
            preview_range,
            inputs=[br_utt_id, br_trim_start, br_trim_end, br_trim_mode],
            outputs=[br_preview_audio],
        )

        with gr.Accordion("✂✂ Split this clip into smaller chunks", open=False):
            with gr.Row():
                br_split_method = gr.Radio(
                    choices=["vad", "time"], value="vad",
                    label="Split method",
                )
            with gr.Row():
                br_split_n = gr.Number(value=2, label="N parts (time mode)",
                                        precision=0, minimum=2)
                br_split_gap = gr.Slider(0.1, 2.0, value=0.4, step=0.05,
                                          label="VAD min-gap (sec)")
                br_split_btn = gr.Button("✂✂ Split now", variant="primary")

        def _do_split_browse(uid, method, n_parts, min_gap, sess, status_filter, q):
            if not uid or not uid.strip():
                return ("No utterance loaded.", search_utterances(sess, status_filter, q))
            status, _ = split_clip(int(uid), method, int(n_parts), float(min_gap))
            return status, search_utterances(sess, status_filter, q)
        br_split_btn.click(
            _do_split_browse,
            inputs=[br_utt_id, br_split_method, br_split_n, br_split_gap,
                    br_session, br_status, br_search],
            outputs=[br_status_out, br_table],
        )

        def _refresh_table(sess, status, q):
            return search_utterances(sess, status, q), gr.Dropdown(choices=session_choices())
        br_refresh.click(_refresh_table,
                          inputs=[br_session, br_status, br_search],
                          outputs=[br_table, br_session])
        br_session.change(search_utterances,
                          inputs=[br_session, br_status, br_search],
                          outputs=[br_table])
        br_status.change(search_utterances,
                         inputs=[br_session, br_status, br_search],
                         outputs=[br_table])
        br_search.submit(search_utterances,
                         inputs=[br_session, br_status, br_search],
                         outputs=[br_table])

        br_save_btn.click(update_utterance,
                          inputs=[br_utt_id, br_transcript, br_sent, br_affect,
                                  br_echo, br_notes],
                          outputs=[br_status_out, br_table])
        br_delete_btn.click(delete_utterance_by_id, inputs=[br_utt_id],
                            outputs=[br_status_out, br_table, pending_md])

    with gr.Tab("Manual Entry"):
        me_intro_md = gr.Markdown(
            f"**Log an utterance manually** (no audio). Use this when {CHILD_NAME} "
            "said something memorable but the recording missed it, or to "
            "add notes to the corpus without going through ingest."
        )
        with gr.Row():
            me_date = gr.Textbox(label="Date (YYYY-MM-DD)",
                                  value=datetime.now().strftime("%Y-%m-%d"))
            me_time = gr.Textbox(label="Time (HH:MM, optional)",
                                  placeholder="14:30")
        me_transcript = gr.Textbox(label=f"What did {CHILD_NAME} say?", lines=2,
                                    placeholder="type the actual words")
        with gr.Row():
            me_sent = gr.Dropdown(SENTENCE_TYPES, value="", label="Sentence type")
            me_affect = gr.Dropdown(AFFECT_OPTIONS, value="", label="Affect")
        me_echo = gr.Dropdown(choices=echolalia_choices(), value="",
                               allow_custom_value=True,
                               label="Echolalia source")
        me_notes = gr.Textbox(label="Notes", lines=1)

        gr.Markdown("### Per-word intonation (optional)")
        gr.Markdown("After typing the transcript, click **Load words from transcript** "
                    "to fill the table, then set each word's direction "
                    "(`rising` / `flat` / `falling`). Leave blank for unknown.")
        me_load_btn = gr.Button("📝 Load words from transcript", size="sm")
        me_words = gr.Dataframe(
            headers=["word", "direction"],
            datatype=["str", "str"],
            interactive=True, wrap=True,
            col_count=(2, "fixed"), row_count=(0, "dynamic"),
            label="Word | Direction (rising / flat / falling)",
        )
        me_save_btn = gr.Button("💾 Save manual entry", variant="primary")
        me_status = gr.Textbox(label="Status", interactive=False)

        me_load_btn.click(words_from_transcript, inputs=[me_transcript],
                          outputs=[me_words])
        me_save_btn.click(
            save_manual_entry,
            inputs=[me_date, me_time, me_transcript, me_sent, me_affect,
                    me_echo, me_notes, me_words],
            outputs=[me_status, pending_md],
        )

    with gr.Tab("Sessions"):
        gr.Markdown("**Manage ingested sessions.** Click a row to select it for "
                    "deletion. Edit the notes cell directly, then 'Save notes'. "
                    "Delete removes the session, all its utterances, and the clip files on disk.")
        sess_table = gr.Dataframe(
            value=list_sessions_rows(),
            headers=["id", "date", "time", "source_filename", "utts", "labeled",
                     "pending", "notes", "created_at"],
            datatype=["number", "str", "str", "str", "number", "number", "number",
                      "str", "str"],
            interactive=True, wrap=True,
            label="Sessions",
        )
        sess_selected = gr.Markdown("*No session selected.*")
        sess_selected_id = gr.Textbox(visible=False, value="")
        with gr.Row():
            sess_refresh = gr.Button("🔄 Refresh")
            sess_save_notes = gr.Button("💾 Save notes from table")
            sess_delete_btn = gr.Button("🗑 Delete selected session", variant="stop")
            sess_delete_empty_btn = gr.Button("🧹 Delete all empty sessions (0 utts)")
        sess_status = gr.Textbox(label="Status", interactive=False)

        def _select_session(evt: gr.SelectData, df):
            try:
                row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
                sid = int(df.iloc[row_idx, 0])
                src = df.iloc[row_idx]["source_filename"]
                date = df.iloc[row_idx]["date"]
                return str(sid), f"**Selected:** session `{sid}` — {date} · {src}"
            except Exception as e:
                return "", f"*Could not select: {e}*"
        sess_table.select(_select_session, inputs=[sess_table],
                          outputs=[sess_selected_id, sess_selected])

        sess_refresh.click(list_sessions_rows, outputs=[sess_table])

        def _save_session_notes_from_table(df):
            updated = 0
            for _, row in df.iterrows():
                update_session_notes(int(row["id"]), str(row["notes"] or ""))
                updated += 1
            return f"Saved notes for {updated} session(s).", list_sessions_rows()
        sess_save_notes.click(_save_session_notes_from_table,
                              inputs=[sess_table],
                              outputs=[sess_status, sess_table])

        def _delete_selected_session(sid_str):
            sid_str = (sid_str or "").strip()
            if not sid_str:
                return ("Click a row in the table above to select a session, then Delete.",
                        list_sessions_rows(), _refresh_pending_count(), "", "*No session selected.*")
            try:
                sid = int(sid_str)
            except ValueError:
                return (f"Invalid session id: {sid_str!r}",
                        list_sessions_rows(), _refresh_pending_count(), "", "*No session selected.*")
            rows, count = delete_session(sid)
            return (f"Deleted session {sid}.", rows, count, "", "*No session selected.*")
        sess_delete_btn.click(
            _delete_selected_session, inputs=[sess_selected_id],
            outputs=[sess_status, sess_table, pending_md, sess_selected_id, sess_selected],
        )

        def _delete_empty_sessions():
            with db() as c:
                empties = c.execute(
                    "SELECT id FROM sessions WHERE id NOT IN "
                    "(SELECT DISTINCT session_id FROM utterances WHERE session_id IS NOT NULL)"
                ).fetchall()
            deleted = []
            for r in empties:
                delete_session(int(r["id"]))
                deleted.append(int(r["id"]))
            msg = (f"Deleted {len(deleted)} empty session(s): {deleted}"
                   if deleted else "No empty sessions to delete.")
            return msg, list_sessions_rows(), _refresh_pending_count()
        sess_delete_empty_btn.click(
            _delete_empty_sessions,
            outputs=[sess_status, sess_table, pending_md],
        )

    with gr.Tab("Report") as report_tab:
        rpt_intro_md = gr.Markdown(
            f"**Per-day summary** of all ingested {CHILD_NAME} speech. Auto-refreshes "
            "when you switch to this tab; click 🔄 to refresh manually. "
            "Pick a day below for utterance- and word-level detail."
        )
        rpt_refresh = gr.Button("🔄 Refresh", size="sm")
        rpt_summary = gr.Dataframe(
            value=day_summary_rows(),
            headers=["day", "sessions", "utts", "labeled", "pending", "XXX",
                     "speech_sec", "avg_pitch_hz", "avg_pitch_range",
                     "avg_voiced", "?", "stmt", "!", "req", "echo"],
            datatype=["str", "number", "number", "number", "number", "number",
                      "number", "number", "number", "number",
                      "number", "number", "number", "number", "number"],
            interactive=False,
            label="By day  (XXX = labeled-as-unclear)",
            wrap=True,
        )

        gr.Markdown("---\n**Drill into a day** for every utterance + word-level stats.")
        rpt_day = gr.Dropdown(
            choices=list_days(),
            value=list_days()[0] if list_days() else None,
            label="Day",
        )
        rpt_utts = gr.Dataframe(
            headers=["id", "time", "source", "start", "dur", "sim",
                     "transcript", "type", "affect", "echo_src",
                     "pitch_mean", "pitch_range", "pitch_slope"],
            datatype=["number", "str", "str", "number", "number", "number",
                      "str", "str", "str", "str",
                      "number", "number", "number"],
            interactive=False,
            label="Utterances",
            wrap=True,
        )
        rpt_words = gr.Dataframe(
            headers=["word", "count", "avg_pitch", "rising", "flat", "falling"],
            datatype=["str", "number", "number", "number", "number", "number"],
            interactive=False,
            label="Words for selected day (most frequent first) — pitch data from audio sessions only",
            wrap=True,
        )

        gr.Markdown("---\n### 🔤 All-sessions word frequency (top 100)")
        gr.Markdown("Word counts across every labeled utterance — manual entries, audio sessions, and SLP logs combined. This is the true corpus frequency.")
        rpt_global_words = gr.Dataframe(
            value=global_word_frequency(),
            headers=["word", "count"],
            datatype=["str", "number"],
            interactive=False,
            label="Top 100 words across all sessions",
            wrap=True,
        )

        gr.Markdown("---\n**Longitudinal progress** — populated as you label "
                    "(MLU = mean words per utterance; cumulative vocab = "
                    "distinct word forms seen over time).")
        rpt_mlu_plot = gr.LinePlot(
            value=mlu_and_vocab_by_day(),
            x="day", y="mlu",
            title="Mean Length of Utterance (words/utt) by day",
            y_title="MLU", height=240,
        )
        rpt_vocab_plot = gr.LinePlot(
            value=mlu_and_vocab_by_day(),
            x="day", y="cumulative_vocab",
            title="Cumulative unique words by day",
            y_title="distinct words", height=240,
        )
        rpt_utt_count_plot = gr.LinePlot(
            value=mlu_and_vocab_by_day(),
            x="day", y="utterances",
            title="Labeled utterances per day",
            y_title="count", height=240,
        )

        def _refresh_all_report():
            summary = day_summary_rows()
            days = list_days()
            mv = mlu_and_vocab_by_day()
            return (summary,
                    gr.Dropdown(choices=days, value=days[0] if days else None),
                    mv, mv, mv)

        rpt_refresh.click(
            _refresh_all_report,
            outputs=[rpt_summary, rpt_day,
                     rpt_mlu_plot, rpt_vocab_plot, rpt_utt_count_plot],
        )
        rpt_day.change(load_day_detail, inputs=[rpt_day], outputs=[rpt_utts, rpt_words])
        app.load(load_day_detail, inputs=[rpt_day], outputs=[rpt_utts, rpt_words])

        gr.Markdown("---\n### 📄 Per-day report (selected day)")
        gr.Markdown("Export all utterances for the selected day — transcripts, tags, "
                    "pitch, and echolalia sources. HTML includes embedded audio players.")
        with gr.Row():
            rpt_html_btn = gr.Button("📄 HTML (with audio)", variant="primary")
            rpt_pdf_btn  = gr.Button("📑 PDF",               variant="secondary")
        rpt_html_status = gr.Textbox(label="Export status", interactive=False)
        with gr.Row():
            rpt_html_file = gr.File(label="HTML report")
            rpt_pdf_file  = gr.File(label="PDF report")

        def _gen_report(day):
            if not day:
                return "Pick a day first.", None, None
            out = build_html_report(day)
            if not out:
                return f"No labeled utterances for {day}.", None, None
            return f"Wrote {out}", out, None
        rpt_html_btn.click(_gen_report, inputs=[rpt_day],
                            outputs=[rpt_html_status, rpt_html_file, rpt_pdf_file])

        def _gen_pdf_report(day):
            if not day:
                return "Pick a day first.", None, None
            out = build_pdf_report(day)
            if not out:
                return f"No labeled utterances for {day}.", None, None
            return f"Wrote {out}", None, out
        rpt_pdf_btn.click(_gen_pdf_report, inputs=[rpt_day],
                          outputs=[rpt_html_status, rpt_html_file, rpt_pdf_file])

        gr.Markdown("---\n### 📊 Master SLP Report (all sessions)")
        gr.Markdown(
            "All sessions combined — executive summary, MLU & vocabulary trend, "
            "echolalia source analysis, every utterance grouped by session, "
            "and a top-100 word frequency table. Formatted for sharing with your SLP."
        )
        with gr.Row():
            rpt_master_btn     = gr.Button("📊 HTML (all sessions)", variant="primary")
            rpt_master_pdf_btn = gr.Button("📑 PDF (all sessions)",  variant="secondary")
        rpt_master_status = gr.Textbox(label="Report status", interactive=False)
        with gr.Row():
            rpt_master_file     = gr.File(label="Download master HTML")
            rpt_master_pdf_file = gr.File(label="Download master PDF")

        def _gen_master():
            out = build_master_report()
            if not out:
                return "No labeled utterances to report on.", None, None
            return f"Wrote {out}", out, None
        rpt_master_btn.click(_gen_master,
                             outputs=[rpt_master_status, rpt_master_file, rpt_master_pdf_file])

        def _gen_master_pdf():
            out = build_master_pdf()
            if not out:
                return "No labeled utterances to report on.", None, None
            return f"Wrote {out}", None, out
        rpt_master_pdf_btn.click(_gen_master_pdf,
                                 outputs=[rpt_master_status, rpt_master_file, rpt_master_pdf_file])

        # Auto-refresh everything on the Report tab when the user switches to it,
        # so edits made in Browse & Edit / Label show up without a manual reload.
        def _refresh_report_and_detail():
            summary = day_summary_rows()
            days = list_days()
            mv = mlu_and_vocab_by_day()
            day = days[0] if days else None
            utts, words = load_day_detail(day) if day else ([], [])
            return (summary,
                    gr.Dropdown(choices=days, value=day),
                    mv, mv, mv, utts, words, global_word_frequency())
        report_tab.select(
            _refresh_report_and_detail,
            outputs=[rpt_summary, rpt_day,
                     rpt_mlu_plot, rpt_vocab_plot, rpt_utt_count_plot,
                     rpt_utts, rpt_words, rpt_global_words],
        )


    with gr.Tab("Maintenance"):
        gr.Markdown("### ⚙️ Settings")
        with gr.Row():
            set_name_in = gr.Textbox(
                label="Child's name",
                value=CHILD_NAME,
                max_lines=1,
                info="Appears as a label throughout the app.",
                scale=3,
            )
            set_name_btn = gr.Button("💾 Save name", variant="primary", scale=1)
        set_name_status = gr.Markdown("")

        gr.Markdown("---")
        gr.Markdown("**Data safety & hygiene.** Auto-backup runs once at app "
                    "startup (kept: 14 most recent). Use the controls below for "
                    "manual operations.")
        with gr.Row():
            mnt_backup_btn = gr.Button("💾 Backup database now")
            mnt_vacuum_btn = gr.Button("🧹 VACUUM (reclaim space)")
            mnt_export_btn = gr.Button("📤 Export all tables to CSV")
        mnt_status = gr.Textbox(label="Status", interactive=False, lines=4)
        gr.Markdown(f"Backups directory: `{BACKUPS_DIR}`  \n"
                    f"Exports directory: `{EXPORTS_DIR}`")

        mnt_backup_btn.click(lambda: f"Backed up to {auto_backup_db()}",
                              outputs=[mnt_status])
        mnt_vacuum_btn.click(vacuum_db, outputs=[mnt_status])
        mnt_export_btn.click(export_csv, outputs=[mnt_status])

        mnt_disc_header = gr.Markdown(f"---\n### 🚫 Not-{CHILD_NAME} discriminator")
        mnt_disc_text = gr.Markdown(
            f"Every time you delete an utterance, its ECAPA embedding is "
            f"stored as a 'not {CHILD_NAME}' negative sample. Ingest then rejects "
            f"new audio that's closer to this centroid than to {CHILD_NAME}. Counter:"
        )
        mnt_excluded_count = gr.Textbox(value=str(count_excluded()), label=f"Not-{CHILD_NAME} samples", interactive=False)
        with gr.Row():
            mnt_refresh_count = gr.Button("🔄 Refresh count", size="sm")
            mnt_clear_excluded = gr.Button(f"🗑 Clear all not-{CHILD_NAME} samples", variant="stop", size="sm")
        mnt_refresh_count.click(lambda: str(count_excluded()), outputs=[mnt_excluded_count])

        def _clear_excluded_samples():
            msg = clear_excluded()
            return msg, str(count_excluded())
        mnt_clear_excluded.click(_clear_excluded_samples, outputs=[mnt_status, mnt_excluded_count])

    # ── Settings callbacks (cross-tab — wired after all UI elements exist) ────

    _NAME_OUTPUTS = [
        main_header,
        ing_intro_md, ing_ref, ing_thresh, ing_auto_rebuild, ref_intro_md,
        lbl_intro_md, lbl_transcript, delete_btn, lbl_rebuild_md,
        me_intro_md, me_transcript,
        rpt_intro_md,
        mnt_disc_header, mnt_disc_text, mnt_excluded_count, mnt_clear_excluded,
        set_name_in,
    ]

    def _apply_name(name: str):
        global CHILD_NAME
        name = name.strip() or "Child"
        CHILD_NAME = name
        return (
            gr.update(value=f"# 🎙 GLP Tracker — {name} Speech Labeling"),
            # Ingest tab
            gr.update(value=(
                f"**Drop one or more audio/video files.** Each is split into "
                f"{name}-only utterance chunks via VAD + ECAPA matching, then saved "
                "to the database. Date is auto-extracted from the filename when "
                "possible; override below if needed."
            )),
            gr.update(label=f"{name} reference (default: {DEFAULT_REF.name})"),
            gr.update(label=f"{name} similarity threshold (low = recall everything plausible)"),
            gr.update(
                label=f"🔄 Auto-rebuild {name} reference from labels before ingest (active learning)",
                info=f"Before ingesting, concatenates your confirmed-{name} clips into a "
                     "fresh reference and sets the threshold from their actual "
                     "similarity distribution. Every ingest benefits from every label.",
            ),
            gr.update(value=(
                f"Once you've labeled some utterances, rebuild the {name} reference "
                f"by concatenating your confirmed-{name} clips. The more labels you "
                "accumulate, the more comprehensive the reference embedding "
                f"becomes — fewer false positives, fewer missed-{name} chunks on "
                "future ingests. The suggested similarity threshold comes from "
                "the actual distribution of your confirmed clips."
            )),
            # Label tab
            gr.update(value=(
                f"**One utterance at a time.** Play the clip, type what {name} said, "
                "pick sentence type/affect, hit Save. Per-word intonation is "
                "computed automatically from your text via wav2vec2 forced alignment."
            )),
            gr.update(label=f"What did {name} say?"),
            gr.update(value=f"🗑 Delete (not {name})"),
            gr.update(value=(
                f"Pulls every confirmed-{name} clip from the DB, concatenates "
                "them into a richer reference, and reports the suggested "
                "ingest threshold. The Ingest tab's reference picker and "
                "threshold slider are auto-updated."
            )),
            # Manual Entry tab
            gr.update(value=(
                f"**Log an utterance manually** (no audio). Use this when {name} "
                "said something memorable but the recording missed it, or to "
                "add notes to the corpus without going through ingest."
            )),
            gr.update(label=f"What did {name} say?"),
            # Report tab
            gr.update(value=(
                f"**Per-day summary** of all ingested {name} speech. Auto-refreshes "
                "when you switch to this tab; click 🔄 to refresh manually. "
                "Pick a day below for utterance- and word-level detail."
            )),
            # Maintenance tab
            gr.update(value=f"---\n### 🚫 Not-{name} discriminator"),
            gr.update(value=(
                f"Every time you delete an utterance, its ECAPA embedding is "
                f"stored as a 'not {name}' negative sample. Ingest then rejects "
                f"new audio that's closer to this centroid than to {name}. Counter:"
            )),
            gr.update(label=f"Not-{name} samples"),
            gr.update(value=f"🗑 Clear all not-{name} samples"),
            # Settings field
            gr.update(value=name),
        )

    def _first_run_save(name: str):
        name = name.strip()
        if not name:
            return (gr.update(),) * len(_NAME_OUTPUTS) + (gr.update(visible=True), "⚠️ Please enter a name.", gr.update())
        d = load_settings()
        d["child_name"] = name
        save_settings(d)
        updates = _apply_name(name)
        show_ref_panel = not DEFAULT_REF.exists()
        return updates + (gr.update(visible=False), "", gr.update(visible=show_ref_panel))

    setup_btn.click(
        _first_run_save,
        inputs=[setup_name_in],
        outputs=_NAME_OUTPUTS + [setup_panel, setup_status, ref_setup_panel],
    )

    def _ref_wiz_save(uploaded_path: str):
        if not uploaded_path:
            return "Upload an audio file first.", gr.update(), gr.update()
        try:
            r = subprocess.run(
                [_get_ffmpeg(), "-i", uploaded_path, "-ar", str(SR), "-ac", "1",
                 "-y", str(DEFAULT_REF)],
                capture_output=True,
            )
            if r.returncode != 0:
                err = r.stderr.decode(errors="ignore")[:200]
                return f"Conversion failed: {err}", gr.update(), gr.update()
        except FileNotFoundError:
            import shutil as _sh
            if Path(uploaded_path).suffix.lower() != ".wav":
                return ("ffmpeg not found — upload a WAV file or install ffmpeg.",
                        gr.update(), gr.update())
            _sh.copy2(uploaded_path, DEFAULT_REF)
        return ("Reference saved. You're ready to ingest!",
                gr.update(visible=False),
                gr.update(value=str(DEFAULT_REF)))

    ref_wiz_save_btn.click(
        _ref_wiz_save,
        inputs=[ref_wiz_upload],
        outputs=[ref_wiz_status, ref_setup_panel, ing_ref],
    )

    ref_wiz_skip_btn.click(
        lambda: (gr.update(visible=False),),
        outputs=[ref_setup_panel],
    )

    def _settings_save(name: str):
        name = name.strip()
        if not name:
            return (gr.update(),) * len(_NAME_OUTPUTS) + ("⚠️ Name cannot be empty.",)
        d = load_settings()
        d["child_name"] = name
        save_settings(d)
        updates = _apply_name(name)
        return updates + (f"✅ Saved. Name is now **{name}**.",)

    set_name_btn.click(
        _settings_save,
        inputs=[set_name_in],
        outputs=_NAME_OUTPUTS + [set_name_status],
    )


if __name__ == "__main__":
    _URL = "http://127.0.0.1:7861"

    def _open_browser():
        import time, urllib.request
        for _ in range(120):          # wait up to 2 min for server
            try:
                urllib.request.urlopen(_URL, timeout=1)
                break
            except Exception:
                time.sleep(1)
        try:
            os.startfile(_URL)        # Windows shell open — most reliable
        except Exception:
            import webbrowser
            webbrowser.open(_URL)

    import threading
    threading.Thread(target=_open_browser, daemon=True).start()

    name_display = CHILD_NAME if not _IS_FIRST_RUN else "(not set - first run)"
    print("\n" + "=" * 50)
    print(f"  GLP Tracker  {name_display}")
    print(f"  {_URL}")
    print("=" * 50 + "\n")
    app.launch(server_name="127.0.0.1", server_port=7861, share=False, show_error=True, inbrowser=False)


