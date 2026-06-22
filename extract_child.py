#!/usr/bin/env python3
"""
extract_child.py
================
Extract a single speaker's voice from one or more recordings,
producing a clean training sample with silence gaps capped.

Two-pass workflow:

  Pass 1 — prepare
    python extract_child.py prepare INPUT [INPUT ...] [--workdir DIR] [--speakers 3] [--min-gap 1.5]
      • Converts each input to 16 kHz mono WAV (cached)
      • Runs silero-vad to split on silence >= --min-gap
      • Embeds each chunk with ECAPA, clusters into --speakers groups
      • Writes WORKDIR/sample_speaker_{N}.wav (~30s per cluster) for you to listen to
      • Writes WORKDIR/chunks.json (used by pass 2)

  Pass 2 — extract
    python extract_child.py extract --target N [--workdir DIR] [--gap-cap 4.0] [--out FILE]
      • Reads chunks.json, picks the cluster you identified as the target speaker
      • Concatenates target speaker's chunks with silence between them capped at --gap-cap
      • Writes child_sample.wav (default) — single mono 16 kHz WAV

Reuses child_monitor's ECAPA loader (with the speechbrain compatibility patches).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from sklearn.cluster import KMeans

# Windows default console is cp1252 and chokes on UTF-8 progress characters.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


SR = 16000

# ── Speechbrain compatibility patches (duplicated from child_monitor to avoid
#    pulling in gradio when running this CLI). Keep in sync if patches change. ─

_PATCHED = False


def _apply_speechbrain_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return
    import speechbrain.utils.fetching as _sb_fetch
    import speechbrain.inference.interfaces as _sb_if
    import speechbrain.inference.classifiers as _sb_cls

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

    _orig_init = _sb_if.Pretrained.__init__
    _DROP_KW = ("token", "huggingface_cache_dir", "revision")

    def _patched_init(self, *args, **kwargs):
        for k in _DROP_KW:
            kwargs.pop(k, None)
        ro = kwargs.get("run_opts")
        if isinstance(ro, dict) and isinstance(ro.get("device"), torch.device):
            ro = {**ro, "device": str(ro["device"])}
            kwargs["run_opts"] = ro
        return _orig_init(self, *args, **kwargs)

    _sb_if.Pretrained.__init__ = _patched_init
    _PATCHED = True


_EMB_MODEL = None


def load_ecapa():
    global _EMB_MODEL
    if _EMB_MODEL is not None:
        return _EMB_MODEL
    # Import pyannote FIRST so torch._dynamo finishes initializing before any
    # speechbrain module enters sys.modules. Speechbrain 1.1.0 has lazy submodules
    # (k2_fsa) whose failing import corrupts inspect-based stack walks that
    # torch.library.register_fake performs during dynamo setup.
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
    _apply_speechbrain_patches()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Path.home() / ".cache" / "child_monitor"
    cache.mkdir(parents=True, exist_ok=True)
    _EMB_MODEL = PretrainedSpeakerEmbedding(
        "speechbrain/spkrec-ecapa-voxceleb",
        device=device,
        cache_dir=cache,
    )
    return _EMB_MODEL


# ── Helpers ──────────────────────────────────────────────────────────────────

def to_wav(src: str, dst: str, boost: bool = True) -> None:
    """
    Convert to 16 kHz mono WAV. When boost=True, applies a high-pass + dynamic
    range normalizer so quiet speakers (e.g. a parent across the room talking
    softly to a child) rise to roughly the same loudness as the dominant
    speaker. Critical for clustering quality when one speaker is much quieter.
      - highpass 80 Hz: strip HVAC / AC rumble
      - dynaudnorm:     per-frame normalization, up to 12x gain on quiet frames
    """
    if os.path.exists(dst):
        return
    # Aggressive chain for rooms with one near-mic and one quiet/across-room talker:
    #   highpass:    strip HVAC/AC rumble (<80 Hz)
    #   compand:     compress dynamic range (quiet -> louder, loud -> kept)
    #   dynaudnorm:  per-frame normalize up to 30x gain on quiet frames
    #   volume +6dB: final post-gain so silero-vad sees high-energy speech
    af = (
        "highpass=f=80,"
        "compand=attacks=0.05:decays=0.5:points=-90/-90|-60/-20|-30/-10|-10/-5|0/-3,"
        "dynaudnorm=p=0.95:m=30:s=10:g=15,"
        "volume=6dB"
    ) if boost else "anull"
    r = subprocess.run(
        ["ffmpeg", "-i", src, "-af", af, "-ar", str(SR), "-ac", "1", "-y", dst],
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {src}:\n{r.stderr.decode(errors='ignore')}")


def read_wav(path: str) -> np.ndarray:
    sr, data = wavfile.read(path)
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    return data


def write_wav(path: str, audio: np.ndarray) -> None:
    wavfile.write(path, SR, (np.clip(audio, -1.0, 1.0) * 32768).astype(np.int16))


# ── VAD ──────────────────────────────────────────────────────────────────────

def vad_chunks(wav: np.ndarray, min_gap: float, threshold: float = 0.3):
    """Return list of (start_sec, end_sec) for speech regions, merged if gap < min_gap."""
    from silero_vad import load_silero_vad, get_speech_timestamps

    model = load_silero_vad()
    ts = get_speech_timestamps(
        torch.tensor(wav, dtype=torch.float32),
        model,
        sampling_rate=SR,
        threshold=threshold,
        min_speech_duration_ms=300,
        min_silence_duration_ms=int(min_gap * 1000),
        return_seconds=True,
    )
    return [(float(t["start"]), float(t["end"])) for t in ts]


# ── Embedding ────────────────────────────────────────────────────────────────

def embed_chunks(emb_model, wav: np.ndarray, chunks, min_chunk_sec: float = 0.5):
    """Returns (embeddings array, surviving chunks). Skips chunks < min_chunk_sec."""
    embs, kept = [], []
    for s, e in chunks:
        seg = wav[int(s * SR) : int(e * SR)]
        if len(seg) < int(min_chunk_sec * SR):
            continue
        # Cap at 6s for embedding stability (long chunks distort the centroid)
        if len(seg) > int(6.0 * SR):
            seg = seg[: int(6.0 * SR)]
        wf = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        v = np.asarray(emb_model(wf)).squeeze()
        embs.append(v)
        kept.append((s, e))
    if not embs:
        return np.zeros((0, 192), dtype=np.float32), []
    return np.vstack(embs).astype(np.float32), kept


# ── Pass 1: prepare ─────────────────────────────────────────────────────────

def prepare(inputs, workdir: Path, n_speakers: int, min_gap: float,
            boost: bool = True, vad_threshold: float = 0.3, min_chunk: float = 0.5):
    workdir.mkdir(parents=True, exist_ok=True)
    emb_model = load_ecapa()

    all_records = []   # one dict per chunk: {file_idx, start, end, emb_idx}
    all_embs = []

    # Cache key: boost flag affects WAV content, so name reflects it.
    suffix = "_boost" if boost else ""

    for file_idx, src in enumerate(inputs):
        src = str(Path(src).resolve())
        wav_path = workdir / f"src_{file_idx:02d}{suffix}.wav"
        print(f"[{file_idx+1}/{len(inputs)}] converting -> {wav_path.name} (boost={boost})")
        to_wav(src, str(wav_path), boost=boost)

        print(f"           reading WAV...")
        wav = read_wav(str(wav_path))
        dur = len(wav) / SR
        print(f"           duration: {dur/60:.1f} min, running VAD (threshold={vad_threshold})...")

        chunks = vad_chunks(wav, min_gap=min_gap, threshold=vad_threshold)
        print(f"           {len(chunks)} speech chunks, embedding (min={min_chunk}s)...")

        embs, kept = embed_chunks(emb_model, wav, chunks, min_chunk_sec=min_chunk)
        base = len(all_embs)
        for i, (s, e) in enumerate(kept):
            all_records.append({
                "file_idx": file_idx,
                "src": src,
                "wav": str(wav_path),
                "start": s,
                "end": e,
                "emb_idx": base + i,
            })
        if len(embs):
            all_embs.append(embs)

    if not all_embs:
        sys.exit("No usable chunks found across inputs.")
    X = np.vstack(all_embs)
    # Cosine-friendly: L2-normalize before KMeans (KMeans uses Euclidean)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    print(f"\nClustering {len(X)} chunks into {n_speakers} speakers...")
    km = KMeans(n_clusters=n_speakers, n_init=20, random_state=0).fit(X)
    labels = km.labels_

    for r, lbl in zip(all_records, labels):
        r["cluster"] = int(lbl)

    # Save manifest
    manifest = {
        "inputs": [str(Path(p).resolve()) for p in inputs],
        "n_speakers": n_speakers,
        "min_gap": min_gap,
        "chunks": all_records,
    }
    (workdir / "chunks.json").write_text(json.dumps(manifest, indent=2))

    # Write a ~30 s representative per cluster: pick chunks closest to centroid
    print("\nWriting per-cluster samples (≈30 s each)...")
    for c in range(n_speakers):
        member_idx = [i for i, l in enumerate(labels) if l == c]
        if not member_idx:
            print(f"  speaker_{c}: empty cluster")
            continue
        # rank by distance to centroid (smallest first)
        centroid = km.cluster_centers_[c]
        dists = np.linalg.norm(X[member_idx] - centroid, axis=1)
        order = np.argsort(dists)
        target_sec = 30.0
        out_segments = []
        total = 0.0
        for j in order:
            r = all_records[member_idx[j]]
            seg_wav = read_wav(r["wav"])[int(r["start"] * SR) : int(r["end"] * SR)]
            dur = len(seg_wav) / SR
            out_segments.append(seg_wav)
            total += dur
            if total >= target_sec:
                break
        if out_segments:
            silence = np.zeros(int(0.5 * SR), dtype=np.float32)
            joined = np.concatenate([s for seg in out_segments for s in (seg, silence)])
            out_path = workdir / f"sample_speaker_{c}.wav"
            write_wav(str(out_path), joined)
            n_members = len(member_idx)
            sec = total
            print(f"  speaker_{c}: {n_members} chunks total, sample = {sec:.1f}s -> {out_path.name}")

    print(f"\n[OK] Done. Listen to {workdir}/sample_speaker_*.wav and rerun:")
    print(f"  python extract_child.py extract --target N --workdir {workdir}")


# ── Pass 1.5: refine (seed-based) ───────────────────────────────────────────

def _parse_cluster_list(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]


def refine(workdir: Path, target_clusters: list, not_target_clusters: list,
           gap_cap: float, out_path: Path, margin: float = 0.05,
           min_sim: float = None):
    """
    Per-cluster speaker matching. For each non-target cluster, compute its
    centroid embedding. For each chunk in the dataset, keep it iff:

        cos_sim(chunk, target_ref) > max_i cos_sim(chunk, not_cluster_centroid_i) + margin

    This is stricter than averaging all non-target clusters into one centroid
    (which would dilute distinct parent voices into one blob). With per-cluster
    comparison, a chunk that sounds like a specific parent gets rejected
    because that parent's centroid wins, even if the target would beat the average.

    If not_target_clusters is empty, defaults to ALL clusters not in target_clusters.
    """
    manifest = json.loads((workdir / "chunks.json").read_text())
    chunks = manifest["chunks"]

    if not not_target_clusters:
        all_clusters = sorted(set(c["cluster"] for c in chunks))
        not_target_clusters = [c for c in all_clusters if c not in target_clusters]

    print(f"Re-embedding {len(chunks)} chunks for similarity scoring...")
    emb_model = load_ecapa()
    wav_cache = {}
    embs = np.zeros((len(chunks), 192), dtype=np.float32)
    for i, c in enumerate(chunks):
        if c["wav"] not in wav_cache:
            wav_cache[c["wav"]] = read_wav(c["wav"])
        wav = wav_cache[c["wav"]]
        seg = wav[int(c["start"] * SR) : int(c["end"] * SR)]
        if len(seg) > int(6.0 * SR):
            seg = seg[: int(6.0 * SR)]
        if len(seg) < int(0.4 * SR):
            continue
        wf = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        embs[i] = np.asarray(emb_model(wf)).squeeze()

    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_n = embs / (norms + 1e-9)

    target_idx = [i for i, c in enumerate(chunks) if c["cluster"] in target_clusters]
    if not target_idx:
        sys.exit(f"No chunks found in clusters {target_clusters}")

    # Iterative seed cleanup: the seed clusters themselves can be contaminated
    # by other speakers (parents). Compute target ref, drop the worst 30% of seed
    # chunks (those farthest from the ref = most likely contamination), recompute,
    # repeat. Converges on a tight target speaker identity.
    clean_idx = list(target_idx)
    for it in range(3):
        ref = embs_n[clean_idx].mean(axis=0)
        ref = ref / (np.linalg.norm(ref) + 1e-9)
        sims_seed = embs_n[clean_idx] @ ref
        keep_n = max(int(len(clean_idx) * 0.7), 3)
        order = np.argsort(sims_seed)[::-1][:keep_n]
        new_idx = [clean_idx[i] for i in order]
        if len(new_idx) == len(clean_idx):
            break
        print(f"  seed-clean iter {it+1}: {len(clean_idx)} -> {len(new_idx)} chunks "
              f"(dropped sims: {sorted(sims_seed[np.argsort(sims_seed)[:len(clean_idx)-keep_n]].tolist())})")
        clean_idx = new_idx
    print(f"Final target seed:    {len(clean_idx)}/{len(target_idx)} chunks after cleanup")
    target_ref = embs_n[clean_idx].mean(axis=0)
    target_ref = target_ref / (np.linalg.norm(target_ref) + 1e-9)

    # Per-cluster centroids for the non-target side
    not_centroids = []
    not_centroid_sizes = []
    for cid in not_target_clusters:
        idx = [i for i, c in enumerate(chunks) if c["cluster"] == cid]
        if not idx:
            continue
        cen = embs_n[idx].mean(axis=0)
        cen = cen / (np.linalg.norm(cen) + 1e-9)
        not_centroids.append(cen)
        not_centroid_sizes.append((cid, len(idx)))
    if not not_centroids:
        sys.exit("No non-target clusters available")
    not_C = np.vstack(not_centroids)   # (K, D)

    sims_target = embs_n @ target_ref               # (N,)
    sims_not_each = embs_n @ not_C.T                # (N, K)
    sims_not_max = sims_not_each.max(axis=1)        # (N,)

    keep = sims_target > (sims_not_max + margin)
    if min_sim is not None:
        keep &= sims_target >= min_sim

    print(f"Target seed:          {len(target_idx)} chunks from clusters {target_clusters}")
    print(f"Non-target centroids: {not_centroid_sizes}")
    print(f"Kept {int(keep.sum())}/{len(chunks)} chunks (margin={margin}, per-cluster max comparison)")

    # Sort kept chunks by time
    kept_chunks = [c for c, k in zip(chunks, keep) if k]
    kept_chunks.sort(key=lambda c: (c["file_idx"], c["start"]))
    if not kept_chunks:
        sys.exit("Refinement kept zero chunks. Try margin=-0.05 to relax.")

    # Concat with capped gaps
    gap_samples = int(gap_cap * SR)
    silence_cap = np.zeros(gap_samples, dtype=np.float32)
    pieces = []
    prev_file = None
    prev_end = None
    total_speech = 0.0

    for c in kept_chunks:
        wav = wav_cache[c["wav"]]
        seg = wav[int(c["start"] * SR) : int(c["end"] * SR)]
        if prev_file is None:
            pieces.append(seg)
        elif c["file_idx"] != prev_file:
            pieces.append(silence_cap)
            pieces.append(seg)
        else:
            gap = max(0.0, min(c["start"] - prev_end, gap_cap))
            if gap > 0:
                pieces.append(np.zeros(int(gap * SR), dtype=np.float32))
            pieces.append(seg)
        prev_file = c["file_idx"]
        prev_end = c["end"]
        total_speech += c["end"] - c["start"]

    out = np.concatenate(pieces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(str(out_path), out)
    print(f"[OK] Wrote {out_path}")
    print(f"  speech: {total_speech:.1f}s  |  total: {len(out)/SR:.1f}s")


# ── Simple stitch (no clustering — for a clean single-speaker recording) ────

def stitch(inputs, out_path: Path, gap_cap: float, boost: bool, vad_threshold: float,
           min_gap: float, min_chunk: float):
    """
    For an already-clean single-speaker recording: VAD-segment each input,
    concatenate speech with silence gaps capped at gap_cap. No clustering,
    no embeddings, no refinement — every speech region is kept.
    """
    pieces = []
    gap_samples = int(gap_cap * SR)
    silence_cap = np.zeros(gap_samples, dtype=np.float32)
    total_speech = 0.0
    total_chunks = 0
    tmpdir = out_path.parent / "_stitch_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)

    for file_idx, src in enumerate(inputs):
        src = str(Path(src).resolve())
        wav_path = tmpdir / f"src_{file_idx:02d}.wav"
        print(f"[{file_idx+1}/{len(inputs)}] converting -> {wav_path.name} (boost={boost})")
        to_wav(src, str(wav_path), boost=boost)
        wav = read_wav(str(wav_path))
        dur = len(wav) / SR
        print(f"           duration: {dur:.1f}s, VAD threshold={vad_threshold}, min-gap={min_gap}s")

        chunks = vad_chunks(wav, min_gap=min_gap, threshold=vad_threshold)
        kept = [(s, e) for s, e in chunks if (e - s) >= min_chunk]
        print(f"           {len(chunks)} regions, {len(kept)} >= {min_chunk}s kept")
        total_chunks += len(kept)

        if file_idx > 0 and pieces:
            pieces.append(silence_cap)

        prev_end = None
        for s, e in kept:
            seg = wav[int(s * SR) : int(e * SR)]
            if prev_end is not None:
                gap = max(0.0, min(s - prev_end, gap_cap))
                if gap > 0:
                    pieces.append(np.zeros(int(gap * SR), dtype=np.float32))
            pieces.append(seg)
            prev_end = e
            total_speech += e - s

    if not pieces:
        sys.exit("No speech detected in any input.")
    out = np.concatenate(pieces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(str(out_path), out)
    print(f"[OK] Wrote {out_path}")
    print(f"  {total_chunks} regions  |  speech: {total_speech:.1f}s  |  total: {len(out)/SR:.1f}s")


# ── Pass 2: extract ─────────────────────────────────────────────────────────

def extract(workdir: Path, target_cluster: int, gap_cap: float, out_path: Path):
    manifest = json.loads((workdir / "chunks.json").read_text())
    chunks = [c for c in manifest["chunks"] if c["cluster"] == target_cluster]
    if not chunks:
        sys.exit(f"No chunks with cluster={target_cluster}. Re-run prepare?")
    chunks.sort(key=lambda c: (c["file_idx"], c["start"]))

    # Group by source file so gaps only apply within a file (files are concatenated
    # with a fixed gap_cap silence at the boundary).
    wav_cache = {}
    pieces = []
    gap_samples = int(gap_cap * SR)
    silence_cap = np.zeros(gap_samples, dtype=np.float32)

    prev_file = None
    prev_end = None
    total_speech = 0.0

    for c in chunks:
        if c["wav"] not in wav_cache:
            wav_cache[c["wav"]] = read_wav(c["wav"])
        wav = wav_cache[c["wav"]]
        seg = wav[int(c["start"] * SR) : int(c["end"] * SR)]

        if prev_file is None:
            pieces.append(seg)
        elif c["file_idx"] != prev_file:
            # cross-file boundary: pad with the cap
            pieces.append(silence_cap)
            pieces.append(seg)
        else:
            gap_sec = c["start"] - prev_end
            actual_gap = min(max(gap_sec, 0.0), gap_cap)
            if actual_gap > 0:
                pieces.append(np.zeros(int(actual_gap * SR), dtype=np.float32))
            pieces.append(seg)

        prev_file = c["file_idx"]
        prev_end = c["end"]
        total_speech += c["end"] - c["start"]

    out = np.concatenate(pieces)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(str(out_path), out)
    total_dur = len(out) / SR
    print(f"[OK] Wrote {out_path}")
    print(f"  {len(chunks)} chunks  |  speech: {total_speech:.1f}s  |  total (incl. capped gaps): {total_dur:.1f}s")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Extract a single speaker's voice for training.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare", help="Convert, VAD-chunk, cluster, write per-speaker samples")
    p1.add_argument("inputs", nargs="+", help="Audio or video files")
    p1.add_argument("--workdir", type=Path, default=Path("work/child"))
    p1.add_argument("--speakers", type=int, default=5,
                    help="Cluster count. Over-cluster (5+) helps separate quiet speakers; pick one or more from samples (default: 5)")
    p1.add_argument("--min-gap", type=float, default=1.5,
                    help="Silence (seconds) required to split chunks (default: 1.5)")
    p1.add_argument("--no-boost", dest="boost", action="store_false", default=True,
                    help="Disable ffmpeg dynaudnorm boost (default: enabled)")
    p1.add_argument("--vad-threshold", type=float, default=0.3,
                    help="silero-vad threshold; lower = catches quieter speech (default: 0.3)")
    p1.add_argument("--min-chunk", type=float, default=0.5,
                    help="Minimum chunk length in seconds for embedding (default: 0.5)")

    p2 = sub.add_parser("extract", help="Concatenate one speaker's chunks with capped gaps")
    p2.add_argument("--target", type=int, required=True, help="Cluster ID identified as the target speaker")
    p2.add_argument("--workdir", type=Path, default=Path("work/child"))
    p2.add_argument("--gap-cap", type=float, default=4.0)
    p2.add_argument("--out", type=Path, default=Path("work/child/child_sample.wav"))

    p4 = sub.add_parser("stitch", help="Clean single-speaker recording: VAD-segment + cap gaps (no clustering)")
    p4.add_argument("inputs", nargs="+", help="Audio or video files of a clean single-speaker recording")
    p4.add_argument("--out", type=Path, default=Path("work/child_sample.wav"))
    p4.add_argument("--gap-cap", type=float, default=4.0)
    p4.add_argument("--no-boost", dest="boost", action="store_false", default=False,
                    help="Disable boost (default: disabled for clean recordings — pass --boost to enable)")
    p4.add_argument("--boost", dest="boost", action="store_true")
    p4.add_argument("--vad-threshold", type=float, default=0.4)
    p4.add_argument("--min-gap", type=float, default=0.8,
                    help="Silence (sec) required to split (default: 0.8 — tighter than prepare since one speaker)")
    p4.add_argument("--min-chunk", type=float, default=0.3,
                    help="Minimum kept region length in sec (default: 0.3)")

    p3 = sub.add_parser("refine", help="Seed-based extraction: keep chunks closer to target seed than to non-target seed")
    p3.add_argument("--target", required=True, help="Comma-separated positive cluster IDs (e.g. 5,6)")
    p3.add_argument("--not-target", default="", help="Comma-separated negative cluster IDs. Empty (default) = all clusters not in --target")
    p3.add_argument("--margin", type=float, default=0.05,
                    help="Required margin: sim_target - max(sim_other_cluster) > margin (default: 0.05)")
    p3.add_argument("--min-sim", type=float, default=None,
                    help="Optional absolute similarity floor to target ref (default: off)")
    p3.add_argument("--workdir", type=Path, default=Path("work/child"))
    p3.add_argument("--gap-cap", type=float, default=4.0)
    p3.add_argument("--out", type=Path, default=Path("work/child/child_sample.wav"))

    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.inputs, args.workdir, args.speakers, args.min_gap,
                boost=args.boost, vad_threshold=args.vad_threshold, min_chunk=args.min_chunk)
    elif args.cmd == "extract":
        extract(args.workdir, args.target, args.gap_cap, args.out)
    elif args.cmd == "stitch":
        stitch(args.inputs, args.out, args.gap_cap, args.boost,
               args.vad_threshold, args.min_gap, args.min_chunk)
    else:
        refine(args.workdir,
               _parse_cluster_list(args.target),
               _parse_cluster_list(args.not_target),
               args.gap_cap, args.out, margin=args.margin, min_sim=args.min_sim)


if __name__ == "__main__":
    main()
