# Child Speech Monitor — Technical Specification

## Overview
Room-recording pipeline that isolates one child's speech from ambient audio,
transcribes it with Whisper, and presents results in a local web GUI.
No cloud. No subscription. No device on the child.

---

## Architecture

```
[Room Recorder]
      │ audio file (any format)
      ▼
[ffmpeg] ──► 16kHz mono WAV
      │
      ├──► [pyannote/speaker-diarization-3.1]
      │         │ speaker segments + labels
      │         ▼
      │    [speechbrain/spkrec-ecapa-voxceleb]
      │         │ cosine similarity vs. child reference
      │         ▼
      │    child speaker label identified
      │
      └──► child segments extracted as WAV clips
                │
                ▼
          [openai/whisper (small)]
                │ text per segment
                ▼
          [Gradio Web UI]
                │
                ├── timestamped transcript (.txt)
                └── structured data (.json)
```

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| CPU | Any modern x86 | Apple M1/M2 or Intel i5+ |
| GPU | None required | NVIDIA 4GB+ VRAM (optional) |
| Storage | 2 GB free | 5 GB free |
| OS | macOS 12+, Ubuntu 20+, Windows 10 (WSL2) | macOS (M-series) |

Processing time estimate (30-min recording, no GPU):
- Apple M1/M2: ~10–15 min
- Modern Intel/AMD CPU: ~25–40 min
- NVIDIA RTX 3060+: ~5–8 min

---

## Software Requirements

### System
- Python 3.9–3.11
- ffmpeg (system install)

### Python Packages
```
gradio>=4.0
pyannote.audio>=3.1
openai-whisper
torch>=2.0
scipy
numpy
```

### External Accounts
- HuggingFace (free): https://hf.co/settings/tokens
- Accept model license at: https://hf.co/pyannote/speaker-diarization-3.1
- Accept model license at: https://hf.co/pyannote/segmentation-3.0

### One-Time Model Downloads (~500 MB total)
| Model | Size | Purpose |
|-------|------|---------|
| pyannote/speaker-diarization-3.1 | ~200 MB | Speaker segmentation |
| speechbrain/spkrec-ecapa-voxceleb | ~90 MB | Voice embeddings |
| openai/whisper-small | ~465 MB | Speech-to-text |

---

## Pipeline Stages

### Stage 1: Audio Normalization
- Input: Any audio format (m4a, wav, mp3, aac, flac, ogg)
- Tool: ffmpeg
- Output: 16kHz, mono, 16-bit WAV
- Why: pyannote and Whisper both require 16kHz mono

### Stage 2: Speaker Diarization
- Model: pyannote/speaker-diarization-3.1
- Input: session recording WAV
- Output: timeline of (start, end, speaker_label) segments
- Notes: CPU-safe; GPU accelerates ~3–5x

### Stage 3: Voice Enrollment & Matching
- Model: speechbrain/spkrec-ecapa-voxceleb (ECAPA-TDNN)
- Input: child reference WAV + diarized session WAV
- Method: Extract 256-dim embedding from reference;
          extract embedding from each speaker's longest segment;
          cosine similarity → highest match = child
- Output: child's speaker label (e.g., SPEAKER_01)

### Stage 4: Segment Extraction
- Input: session WAV + child speaker label
- Minimum segment length: 0.4 seconds (skip shorter)
- Output: individual WAV clips per child utterance

### Stage 5: Transcription
- Model: openai-whisper (configurable: tiny/base/small/medium/large)
- Input: individual child segment WAVs
- Settings: language="en", condition_on_previous_text=False
- Output: text per segment

### Stage 6: Output Assembly
- Timestamped transcript (.txt)
- Structured JSON (.json) with summary stats
- UI display with copy/download

---

## Configuration Options

| Parameter | Default | Options | Notes |
|-----------|---------|---------|-------|
| whisper_model | small | tiny/base/small/medium/large | small = best tradeoff |
| language | en | any | hardcoded for this use case |
| min_segment_sec | 0.4 | float | skip very short segments |
| hf_token | — | string | required, password field |

---

## Web UI Specification

### Framework: Gradio 4.x
- Runs at: http://localhost:7860
- Single page, no login required
- Local only (share=False)

### UI Layout
```
┌─────────────────────────────────────────────────────┐
│  🎙️ Child Speech Monitor                            │
├──────────────────┬──────────────────────────────────┤
│ Configuration    │ Session Recording                │
│ • HF Token       │ • Audio upload (drag/drop)       │
│ • Whisper model  │ • Any format accepted            │
│                  │                                  │
│ Reference Audio  │                                  │
│ • child sample   │                                  │
│   (30–60 sec)    │                                  │
├──────────────────┴──────────────────────────────────┤
│  [ ▶ Run Pipeline ]                                 │
├─────────────────────────────────────────────────────┤
│  Pipeline Log (streaming, real-time)                │
│  ✓ [1/5] Audio converted                           │
│  ✓ [2/5] Models loaded                             │
│  ⏳ [3/5] Running diarization...                   │
├─────────────────────────────────────────────────────┤
│  Summary Stats                                      │
│  47 utterances | 124 words | 02:31 speech time      │
├─────────────────────────────────────────────────────┤
│  Child's Utterances (timestamped, monospace)        │
│  [00:00:15 → 00:00:18]  want juice                 │
│  [00:01:03 → 00:01:05]  more                        │
│  ...                                                │
│  [ Copy ] [ ⬇ Download .txt ]                      │
└─────────────────────────────────────────────────────┘
```

---

## Output Formats

### child_transcript.txt
```
Child Speech Transcript
============================================================
Utterances: 47 | Words: 124 | Speech time: 02:31 | Avg: 2.6 words/utt
============================================================

[00:00:15 → 00:00:18]
want juice

[00:01:03 → 00:01:05]
more

...
```

### child_transcript.json
```json
{
  "summary": {
    "utterances": 47,
    "words": 124,
    "speech_seconds": 151.3,
    "avg_words": 2.6
  },
  "utterances": [
    {
      "start": 15.2,
      "end": 18.1,
      "dur": 2.9,
      "text": "want juice"
    }
  ]
}
```

---

## Model Caching Behavior
- Models are loaded once into a global dict `_MODELS`
- Subsequent pipeline runs reuse cached models (no reload)
- Changing Whisper model size forces a new load for that size only
- HF token only used on first diarization load

---

## Known Limitations

1. **Child speech ASR accuracy**: Whisper was trained on adult speech.
   WER on 3-year-old speech is higher than benchmarks suggest.
   Use `medium` model if `small` misses too many words.

2. **Very short utterances (<0.5 sec)**: Filtered out.
   Single-word vocalizations may be missed.

3. **Speaker confusion**: If the child and another speaker have similar pitch,
   some segments may be misattributed. Check similarity scores in the log.

4. **Background noise**: HVAC, TV, or distant conversations reduce accuracy.
   Recorder placement matters (3–5 ft from play area is ideal).

5. **Processing time**: No progress bar inside diarization step —
   it shows "running" until complete. Normal for long recordings.

6. **Reference audio quality**: Use the cleanest possible child clip.
   Noisy reference = poor voice matching.

---

## Running the App

```bash
# Install dependencies (once)
pip install gradio pyannote.audio openai-whisper torch scipy numpy
brew install ffmpeg   # macOS
# apt install ffmpeg  # Linux

# Set HF token (once per session)
export HF_TOKEN=hf_your_token_here

# Run
python child_monitor.py
# Opens at http://localhost:7860
```

---

## File Structure

```
child_monitor.py        ← main app (single file)
SPEC.md              ← this document
requirements.txt     ← pip dependencies
```
