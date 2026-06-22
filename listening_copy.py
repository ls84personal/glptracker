#!/usr/bin/env python3
"""
listening_copy.py — make a silence-stripped MP3 for fast manual review.

Runs silero-vad on the input, then uses ffmpeg to keep only the speech regions
(padded slightly so word edges aren't clipped and small natural gaps remain),
preserving the original audio quality. Output is an MP3 next to the input.

Usage:
  python listening_copy.py INPUT [--out OUT.mp3] [--pad 0.15]
                           [--vad-threshold 0.3] [--min-speech 0.2]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

SR = 16000

# Wind noise is mostly low-frequency buffeting/rumble; a steep high-pass removes
# the bulk of it, and afftdn (adaptive FFT denoiser) cleans the remaining
# broadband hiss. Applied to both detection and the final output when --denoise.
DENOISE_AF = "highpass=f=120:poles=2,afftdn=nf=-25"


def to_wav16(src, dst, boost=False, denoise=False):
    pre = []
    if denoise:
        pre.append(DENOISE_AF)
    if boost:
        # Dynamic-range normalization lifts quiet passages toward full scale so
        # near-noise-floor speech crosses the VAD threshold.
        pre.append("dynaudnorm=f=150:g=15:p=0.9:m=40")
    cmd = ["ffmpeg", "-i", src, "-ar", str(SR), "-ac", "1"]
    if pre:
        cmd += ["-af", ",".join(pre)]
    cmd += ["-y", dst]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed: {r.stderr.decode(errors='ignore')}")


def vad_regions(wav, threshold, min_speech):
    from silero_vad import load_silero_vad, get_speech_timestamps
    model = load_silero_vad()
    ts = get_speech_timestamps(
        torch.tensor(wav, dtype=torch.float32), model,
        sampling_rate=SR, threshold=threshold,
        min_speech_duration_ms=int(min_speech * 1000),
        min_silence_duration_ms=300, return_seconds=True)
    return [(float(t["start"]), float(t["end"])) for t in ts]


def pad_merge(regions, pad, total_dur):
    """Pad each region by `pad` seconds, then merge overlapping/adjacent ones."""
    padded = [(max(0.0, s - pad), min(total_dur, e + pad)) for s, e in regions]
    if not padded:
        return []
    padded.sort()
    merged = [list(padded[0])]
    for s, e in padded[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out")
    ap.add_argument("--pad", type=float, default=0.15,
                    help="Seconds of padding around each speech region (default 0.15)")
    ap.add_argument("--vad-threshold", type=float, default=0.3)
    ap.add_argument("--min-speech", type=float, default=0.2,
                    help="Minimum speech duration in seconds to keep (default 0.2)")
    ap.add_argument("--boost", action="store_true",
                    help="Dynamic-range normalize before VAD so near-noise-floor "
                         "speech is detected (detection only; output stays original)")
    ap.add_argument("--denoise", action="store_true",
                    help="Remove wind/low-frequency rumble and broadband hiss from "
                         "both detection and the final output audio")
    args = ap.parse_args()

    src = str(Path(args.input).resolve())
    if not Path(src).exists():
        sys.exit(f"Input not found: {src}")
    out = args.out or (str(Path(src).with_suffix("")) + "_speech.mp3")

    with tempfile.TemporaryDirectory() as tmp:
        wav16 = str(Path(tmp) / "v.wav")
        print(f"Analyzing {Path(src).name} ...")
        to_wav16(src, wav16, boost=args.boost, denoise=args.denoise)
        sr, data = wavfile.read(wav16)
        if data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        else:
            audio = data.astype(np.float32)
        total_dur = len(audio) / SR
        print(f"  duration: {total_dur/60:.1f} min, running VAD...")

        regions = vad_regions(audio, args.vad_threshold, args.min_speech)
        merged = pad_merge(regions, args.pad, total_dur)
        speech_dur = sum(e - s for s, e in merged)
        print(f"  {len(regions)} speech regions -> {len(merged)} after padding/merge")
        if not merged:
            sys.exit("No speech detected. Try a lower --vad-threshold.")
        pct = 100 * speech_dur / total_dur if total_dur else 0
        print(f"  speech: {speech_dur/60:.1f} min ({pct:.0f}% of original)")

        # Keep only speech regions from the ORIGINAL file (preserve quality).
        # A single aselect expression with hundreds of between() terms overflows
        # ffmpeg's filtergraph allocator, so process the regions in batches and
        # concatenate the batch outputs at the end.
        print(f"  encoding -> {out}")
        BATCH = 50
        parts = []
        for i in range(0, len(merged), BATCH):
            chunk = merged[i:i + BATCH]
            expr = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in chunk)
            af = f"aselect='{expr}',asetpts=N/SR/TB"
            if args.denoise:
                af = f"{DENOISE_AF},{af}"
            part = str(Path(tmp) / f"part{i:05d}.wav")
            r = subprocess.run(
                ["ffmpeg", "-i", src, "-af", af, "-c:a", "pcm_s16le", "-y", part],
                capture_output=True)
            if r.returncode != 0:
                sys.exit(f"ffmpeg segment encode failed:\n"
                         f"{r.stderr.decode(errors='ignore')[-2000:]}")
            parts.append(part)

        if len(parts) == 1:
            # Single batch: encode straight to the output.
            r = subprocess.run(
                ["ffmpeg", "-i", parts[0], "-q:a", "2", "-y", out],
                capture_output=True)
        else:
            listfile = Path(tmp) / "concat.txt"
            listfile.write_text(
                "".join(f"file '{p.replace(chr(92), '/')}'\n" for p in parts))
            r = subprocess.run(
                ["ffmpeg", "-f", "concat", "-safe", "0", "-i", str(listfile),
                 "-q:a", "2", "-y", out],
                capture_output=True)
        if r.returncode != 0:
            sys.exit(f"ffmpeg encode failed:\n{r.stderr.decode(errors='ignore')[-2000:]}")

    speedup = total_dur / max(speech_dur, 0.1)
    print(f"\nDone: {out}")
    print(f"Original {total_dur/60:.1f} min -> {speech_dur/60:.1f} min of speech "
          f"({speedup:.1f}x faster to review)")


if __name__ == "__main__":
    main()
