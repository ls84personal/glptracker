#!/usr/bin/env python3
"""Locate a phrase in an audio file via whisperx word-level timestamps."""
import sys
import torch
import whisperx

PATH = sys.argv[1]
NEEDLE = (sys.argv[2] if len(sys.argv) > 2 else "sock").lower()

device = "cuda" if torch.cuda.is_available() else "cpu"
compute = "float16" if device == "cuda" else "int8"
print(f"device={device} compute={compute}; loading audio...", flush=True)

audio = whisperx.load_audio(PATH)
model = whisperx.load_model("small", device, compute_type=compute, language="en")
print("transcribing...", flush=True)
result = model.transcribe(audio, batch_size=16)

print("aligning for word timestamps...", flush=True)
amodel, meta = whisperx.load_align_model(language_code="en", device=device)
aligned = whisperx.align(result["segments"], amodel, meta, audio, device,
                         return_char_alignments=False)

print(f"\n=== segments containing '{NEEDLE}' ===", flush=True)
hits = 0
for seg in aligned["segments"]:
    if NEEDLE in seg["text"].lower():
        hits += 1
        print(f"[{seg['start']:.2f}s - {seg['end']:.2f}s]  {seg['text'].strip()}")
        for w in seg.get("words", []):
            if NEEDLE in w.get("word", "").lower():
                s = w.get("start"); e = w.get("end")
                if s is not None:
                    print(f"     word '{w['word']}' @ {s:.2f}s - {e:.2f}s")
if not hits:
    print("(no matches)")
