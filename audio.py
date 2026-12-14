"""Shared audio helpers: BS.1770 measurements, level envelopes, the closing applause.

Used by the processing methods (processing_methods/) and by the evaluation (eval_metrics.py).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SR_ENV = 8000          # sample rate used for the envelope analysis
BLOCK_S = 0.05         # envelope block length (seconds)
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv"}


# ---------------------------------------------------------------- measuring

def measure(path: Path, audio_filter: str | None = None,
            start: float | None = None, end: float | None = None) -> dict:
    """Integrated loudness, loudness range and true peak, as on Fairlight's BS.1770 meters.

    start/end limit the measurement to part of the file (after audio_filter is applied,
    so the filter sees the file from the beginning just like the real export).
    """
    chain = [audio_filter] if audio_filter else []
    if start is not None or end is not None:
        trim = []
        if start is not None:
            trim.append(f"start={start:.3f}")
        if end is not None:
            trim.append(f"end={end:.3f}")
        chain.append("atrim=" + ":".join(trim))
    chain.append("ebur128=peak=true")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
                        "-af", ",".join(chain), "-f", "null", "-"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read {path}:\n{r.stderr[-2000:]}")
    s = r.stderr[r.stderr.rfind("Summary:"):]

    def grab(pattern):
        v = re.search(pattern + r"\s+(-?[\d.]+|-inf)", s).group(1)
        return float("-inf") if v == "-inf" else float(v)

    return {"I": grab(r"I:"), "LRA": grab(r"LRA:"), "TP": grab(r"True peak:\s+Peak:")}


def envelope_db(path: Path) -> np.ndarray:
    """Short-term level (dBFS RMS) of the audio in 50 ms blocks."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", str(SR_ENV), "-f", "f32le", "-"], capture_output=True, check=True)
    x = np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64)
    blk = int(SR_ENV * BLOCK_S)
    n = len(x) // blk
    rms = np.sqrt((x[: n * blk].reshape(n, blk) ** 2).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-9))


def duration_of(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


# ---------------------------------------------------------------- closing applause

@dataclass
class Applause:
    onset: float | None      # seconds where the closing applause begins; None = not found
    level: float = 0.0       # applause loudness relative to the recording's integrated loudness (dB)


def find_end_applause(env: np.ndarray, integrated: float,
                      search_s: float = 45.0, min_gap_s: float = 0.3,
                      min_applause_s: float = 2.0, max_applause_s: float = 30.0) -> Applause:
    """Performances end with: music -> a short near-silent pause -> applause to the end.

    Returns where the sound after the last such pause begins, and how loud it is.
    """
    n = len(env)
    first = max(0, n - int(search_s / BLOCK_S))
    quiet = env < (integrated - 18.0)          # "near silence" relative to the recording's loudness
    min_gap = int(min_gap_s / BLOCK_S)

    i = n - 1
    while i >= first:
        if quiet[i]:
            j = i
            while j - 1 >= first and quiet[j - 1]:
                j -= 1
            onset = i + 1
            tail_s = (n - onset) * BLOCK_S
            if i - j + 1 >= min_gap and tail_s >= min_applause_s:
                if tail_s > max_applause_s:
                    break
                seg = env[onset:n - 10]               # ignore the last 0.5 s (camera/SMS fade)
                level = 10 * np.log10(np.mean(10 ** (seg / 10))) - integrated
                return Applause(onset * BLOCK_S, round(float(level), 1))
            i = j - 1
        else:
            i -= 1
    return Applause(None)


# ---------------------------------------------------------------- inputs

def collect(inputs: list[str]) -> list[Path]:
    files = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"Not found: {s}")
    return files
