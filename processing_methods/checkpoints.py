"""Find moments in a performance video that are worth a quick listen after processing."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BLOCK_S = 0.05            # 50 ms analysis blocks
SR_MONO = 8000            # for level and noise-likeness
SR_FULL = 48000           # for peaks


@dataclass
class Checkpoint:
    time: float            # seconds
    kind: str
    detail: str

    @property
    def clock(self) -> str:
        m, s = divmod(int(round(self.time)), 60)
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# ---------------------------------------------------------------- audio readers

def load_mono(path: Path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", str(SR_MONO), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64)


def level_db(x: np.ndarray) -> np.ndarray:
    """RMS level per 50 ms block."""
    blk = int(SR_MONO * BLOCK_S)
    n = len(x) // blk
    rms = np.sqrt((x[: n * blk].reshape(n, blk) ** 2).mean(axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-9))


def noisiness(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectral flatness (300-3800 Hz) per 50 ms: (raw, smoothed over 1 s).

    Music (pitched notes) stays below ~0.06; applause and room noise are ~0.2-0.45.
    """
    nfft, hop = 1024, int(SR_MONO * BLOCK_S)
    n = max(0, (len(x) - nfft) // hop)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, 1 / SR_MONO)
    band = (freqs > 300) & (freqs < 3800)
    out = np.empty(n)
    for a in range(0, n, 4096):                      # chunked to keep memory low
        b = min(n, a + 4096)
        frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[a * hop:b * hop:hop] * win
        p = np.abs(np.fft.rfft(frames, axis=1))[:, band] ** 2 + 1e-12
        out[a:b] = np.exp(np.log(p).mean(axis=1)) / p.mean(axis=1)
    k = 10
    pad = np.pad(out, k, mode="edge")
    return out, np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), axis=1)[:n]


def block_stats(path: Path, audio_filter: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """RMS level and sample peak (dBFS) per 50 ms block of the full-rate stereo audio."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn"]
    if audio_filter:
        cmd += ["-af", audio_filter]
    cmd += ["-ac", "2", "-ar", str(SR_FULL), "-f", "f32le", "-"]
    blk = int(SR_FULL * BLOCK_S)
    chunk = blk * 2 * 4 * 1200                        # one minute at a time
    rms, peak = [], []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        while True:
            data = p.stdout.read(chunk)
            if not data:
                break
            x = np.frombuffer(data, dtype=np.float32)
            n = len(x) // (blk * 2)
            if n == 0:
                break
            b = x[: n * blk * 2].reshape(n, blk * 2).astype(np.float64)
            rms.append(np.sqrt((b ** 2).mean(axis=1)))
            peak.append(np.abs(b).max(axis=1))
    rms, peak = np.concatenate(rms), np.concatenate(peak)
    return 20 * np.log10(np.maximum(rms, 1e-9)), 20 * np.log10(np.maximum(peak, 1e-9))


# ---------------------------------------------------------------- helpers

def runs(mask: np.ndarray, min_len: int = 1, bridge: int = 0):
    """(start, end) index pairs of consecutive True values at least min_len long.

    Runs separated by gaps of at most `bridge` blocks are merged first.
    """
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    pairs = list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
    merged = []
    for s, e in pairs:
        if merged and s - merged[-1][1] <= bridge:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= min_len]


def top_spots(score: np.ndarray, valid: np.ndarray, count: int, min_apart_s: float, floor: float):
    """Indices of the highest scores, at least min_apart_s apart, above floor."""
    order = np.argsort(np.where(valid, score, -np.inf))[::-1]
    picks, gap = [], int(min_apart_s / BLOCK_S)
    for i in order:
        if not valid[i] or score[i] < floor or len(picks) == count:
            break
        if all(abs(i - j) > gap for j in picks):
            picks.append(i)
    return picks


# ---------------------------------------------------------------- the checks

def find_checkpoints(src: Path, audio_filter: str, integrated: float, boost: float,
                     music_end: float, ceiling: float, compressed: bool) -> list[Checkpoint]:
    x = load_mono(src)
    lvl = level_db(x)
    flat_raw, flat = noisiness(x)
    src_rms, _ = block_stats(src)
    out_rms, out_peak = block_stats(src, audio_filter)

    n = min(len(lvl), len(flat), len(src_rms), len(out_rms))
    lvl, flat, flat_raw = lvl[:n], flat[:n], flat_raw[:n]
    src_rms, out_rms, out_peak = src_rms[:n], out_rms[:n], out_peak[:n]
    t = np.arange(n) * BLOCK_S
    music = (t > 2.0) & (t < music_end - 1.0)          # skip the first seconds and the closing applause
    cps: list[Checkpoint] = []

    # 1. Applause (or other loud noise-like sound) in the middle of the video.
    in_applause = np.zeros(n, bool)
    for s, e in runs(music & (flat > 0.12) & (lvl > integrated - 25), int(1.5 / BLOCK_S),
                     bridge=int(1.0 / BLOCK_S)):
        in_applause[max(0, s - 20):e + 20] = True
        rel = 10 * np.log10(np.mean(10 ** (lvl[s:e] / 10))) - integrated
        cps.append(Checkpoint(t[s], "applause mid-video?",
                              f"{(e - s) * BLOCK_S:.0f}s of noise-like sound, {rel:+.0f} dB vs the music"
                              f" - applause between movements? lower it if too loud"))

    # 2. Where the compressor works hardest.
    if compressed:
        gr = (src_rms + boost) - out_rms
        k = int(1.0 / BLOCK_S)
        gr_s = np.convolve(gr, np.ones(k) / k, mode="same")
        for i in top_spots(gr_s, music, 3, 30, 2.5):
            cps.append(Checkpoint(t[i], "heaviest compression",
                                  f"compressor pulling the level down ~{gr_s[i]:.1f} dB - does it sound squashed?"))

    # 3. Highest peaks left in the music (sample peak; true peak can be a little higher).
    for i in top_spots(out_peak, music, 3, 10, ceiling - 1.5):
        cps.append(Checkpoint(t[i], "highest peak",
                              f"peak {out_peak[i]:+.1f} dBFS (limit {ceiling:+.1f}) - any distortion?"))

    # 4. Sudden short loud sounds while the music plays (bump, cough, dropped object):
    #    a short jump in level that is noise-like (notes are pitched, coughs and thumps are not).
    k = int(2.0 / BLOCK_S)
    pad = np.pad(lvl, (k, 0), mode="edge")
    before = np.median(np.lib.stride_tricks.sliding_window_view(pad, k)[:n], axis=1)
    jump = lvl - before
    spikes = []
    for s, e in runs(music & ~in_applause & (jump > 12) & (before > integrated - 25)):
        if flat_raw[s:e].max() < 0.1:
            continue
        if (e - s) * BLOCK_S <= 0.6 and (not spikes or s - spikes[-1][0] > int(5 / BLOCK_S)):
            spikes.append((s, float(jump[s:e].max())))
    for s, j in sorted(spikes, key=lambda z: -z[1])[:3]:
        cps.append(Checkpoint(t[s], "sudden loud sound",
                              f"jumps {j:.0f} dB above the surrounding music for a moment - bump or cough?"))

    # 5. Dropouts: the sound cuts to digital silence.
    for s, e in runs(music & (out_rms < -80), int(0.2 / BLOCK_S)):
        cps.append(Checkpoint(t[s], "dropout",
                              f"{(e - s) * BLOCK_S:.1f}s of complete digital silence - a pause, or a glitch?"))

    # 6. Quietest musical passage (5 s), where the boost can make hiss audible.
    k = int(5.0 / BLOCK_S)
    if music.sum() > k:
        tonal = music & (flat < 0.06)
        lin = np.where(tonal, 10 ** (out_rms / 10), np.nan)
        win = np.lib.stride_tricks.sliding_window_view(lin, k)
        ok = ~np.isnan(win).any(axis=1)
        if ok.any():
            mean = np.where(ok, np.nanmean(np.where(np.isnan(win), 0, win), axis=1), np.inf)
            i = int(np.argmin(mean))
            cps.append(Checkpoint(t[i], "quietest passage",
                                  f"music at {10 * np.log10(mean[i]):.0f} dBFS after the boost - any hiss or noise?"))

    return sorted(cps, key=lambda c: c.time)
