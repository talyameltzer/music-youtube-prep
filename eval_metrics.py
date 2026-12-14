"""Method-independent measurements of a processed video against its original.

The measures are agnostic to the processing method: they use only the processed audio and
the original, never a method's settings, internals or own records (details.json). Every
method, including the manual exports, is judged the same way, and a new method needs no
change here. Anything method-specific belongs in processing_methods/, not in this file.

Every comparison first lines the two up in time and removes the overall level change
(the boost is the point of the processing, not a side effect). What remains is what the
processing did to the music: gain riding, lost loudness range, flattened peaks, damage
to the waveform, tone changes and samples over full scale.

All "music" measurements stop where the closing applause starts (found in the original).
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from audio import envelope_db, find_end_applause, measure

SR = 48000
FRAME_S = 0.1                       # ffmpeg ebur128 reports momentary/short-term loudness every 0.1 s
SDR_WIN_S = 0.5                     # window for the distortion ratio
CREST_WIN_S = 0.4                   # window for peak flattening (same as momentary loudness)
TONE_WIN_S = 5.0                    # window for tone-balance moments
TONE_NFFT = 8000                    # divides 5 s at 48 kHz exactly (30 frames), so window times are exact
BANDS = [("bass", 20, 150), ("low mids", 150, 500), ("mids", 500, 2000),
         ("presence", 2000, 6000), ("air", 6000, 16000)]


# ---------------------------------------------------------------- reading audio

def decode(path: Path) -> np.ndarray:
    """Whole audio track as float32, shape (samples, 2), 48 kHz."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR),
                        "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype="<f4").reshape(-1, 2)


def loudness_series(path: Path) -> dict:
    """Momentary (0.4 s) and short-term (3 s) loudness every 0.1 s, as on Fairlight's meters."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn",
                        "-af", "ebur128=metadata=1,ametadata=mode=print:file=-", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
    m, s = [], []
    for line in r.stdout.splitlines():
        if line.startswith("lavfi.r128.M="):
            m.append(float(line.split("=", 1)[1]))
        elif line.startswith("lavfi.r128.S="):
            s.append(float(line.split("=", 1)[1]))
    n = min(len(m), len(s))
    return {"M": np.array(m[:n]), "S": np.array(s[:n])}


# ---------------------------------------------------------------- alignment

def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> int:
    """Lag L (|L| <= max_lag) maximising sum a[n] * b[n + L].

    Positive lags can't exceed len(b) - 1 and negative ones len(a) - 1 (beyond that the
    signals don't overlap), which also keeps the indexing inside the FFT buffer."""
    n = len(a) + len(b)
    nfft = 1 << (n - 1).bit_length()
    c = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft)
    pos, neg = min(max_lag, len(b) - 1), min(max_lag, len(a) - 1)
    lags = np.concatenate([np.arange(0, pos + 1), np.arange(-neg, 0)])
    vals = np.concatenate([c[:pos + 1], c[nfft - neg:] if neg > 0 else c[:0]])
    return int(lags[np.argmax(vals)])


def align(orig: np.ndarray, proc: np.ndarray) -> tuple[int, int]:
    """Offset in samples such that proc[n + offset] lines up with orig[n].

    Coarse match on 10 ms energy envelopes (up to +-60 s), then sample-accurate matching on
    10 s excerpts at 30% and 70% of the piece. Returns (offset, drift between the two)."""
    hop = 480
    def env(x):
        mono = x.mean(axis=1)
        k = len(mono) // hop
        e = np.sqrt((mono[:k * hop].reshape(k, hop).astype(np.float64) ** 2).mean(axis=1) + 1e-12)
        e = 20 * np.log10(e)
        return e - e.mean()
    coarse = _xcorr_lag(env(orig), env(proc), int(60 * SR / hop)) * hop

    offsets = []
    for frac in (0.3, 0.7):
        L, pad = 10 * SR, 2 * hop
        start = int(len(orig) * frac)
        a = orig[start:start + L].mean(axis=1).astype(np.float64)
        b0 = start + coarse - pad
        if b0 < 0 or b0 + L + 2 * pad > len(proc) or len(a) < L:
            continue
        b = proc[b0:b0 + L + 2 * pad].mean(axis=1).astype(np.float64)
        offsets.append(coarse + _xcorr_lag(a, b, 2 * pad) - pad)
    if not offsets:
        return coarse, 0
    return offsets[0], (offsets[-1] - offsets[0])


# ---------------------------------------------------------------- measures

@dataclass
class Reference:
    """Everything about the original that the comparisons need."""
    path: Path
    audio: np.ndarray
    series: dict
    music_end: float
    whole: dict
    music: dict

    @staticmethod
    def load(path: Path) -> "Reference":
        whole = measure(path)
        app = find_end_applause(envelope_db(path), whole["I"])
        audio = decode(path)
        music_end = app.onset if app.onset is not None else len(audio) / SR
        return Reference(path, audio, loudness_series(path), music_end, whole,
                         measure(path, end=music_end))


@dataclass
class Comparison:
    metrics: dict = field(default_factory=dict)
    gain_curve: np.ndarray | None = None      # gain relative to the full boost, dB, every 0.1 s (original timeline)
    sdr: np.ndarray | None = None             # per SDR_WIN_S window (nan = too quiet to judge)
    crest_change: np.ndarray | None = None    # per CREST_WIN_S window, dB (negative = peaks flattened)
    tone_dev: np.ndarray | None = None        # per TONE_WIN_S window: (windows, bands) dB
    clip_times: np.ndarray | None = None      # seconds (original timeline) of clipped samples


def _frames(x: np.ndarray, win: int) -> np.ndarray:
    k = len(x) // win
    return x[:k * win].reshape(k, win, *x.shape[1:])


def _band_powers(mono: np.ndarray, nfft: int) -> np.ndarray:
    """Average power in each band for consecutive nfft-long frames: (frames, bands)."""
    fr = _frames(mono, nfft).astype(np.float64)
    spec = np.abs(np.fft.rfft(fr * np.hanning(nfft), axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    return np.stack([spec[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for _, lo, hi in BANDS], axis=1) + 1e-20


def compare(ref: Reference, proc_path: Path, manual: "Comparison | None" = None) -> Comparison:
    """Measure one processed version against the original."""
    proc = decode(proc_path)
    offset, drift = align(ref.audio, proc)
    off_s = offset / SR
    whole = measure(proc_path)
    music = measure(proc_path, start=max(0.0, off_s), end=ref.music_end + off_s)
    m = {
        "I": whole["I"], "TP": whole["TP"], "TP_music": music["TP"], "I_music": music["I"],
        "LRA_music": music["LRA"],
        "offset_ms": round(1000 * off_s, 2), "drift_samples": drift,
        "delta_LRA": round(music["LRA"] - ref.music["LRA"], 2),
        "PLR_music": round(music["TP"] - music["I"], 2),
        "delta_PLR": round((music["TP"] - music["I"]) - (ref.music["TP"] - ref.music["I"]), 2),
    }

    # Line the processed audio up with the original over the music.
    n_music = int(ref.music_end * SR)
    start_o = max(0, -offset)
    o = ref.audio[start_o:n_music]
    p = proc[start_o + offset:start_o + offset + len(o)]
    o = o[:len(p)]

    # Applied gain over time: short-term loudness difference, measured from the full boost.
    # A compressor only turns sound down, so the passages it leaves alone get the full boost:
    # the top of the gain range (95th percentile, robust to measurement noise). Below 0 = compressed.
    s_o = ref.series["S"]
    s_p = loudness_series(proc_path)["S"]
    shift = int(round(off_s / FRAME_S))
    n_fr = min(int(ref.music_end / FRAME_S), len(s_o))
    idx = np.arange(n_fr)
    ok = (idx + shift >= 0) & (idx + shift < len(s_p))
    diff = np.full(n_fr, np.nan)
    diff[ok] = s_p[idx[ok] + shift] - s_o[idx[ok]]
    gate = s_o[:n_fr] > ref.music["I"] - 20           # ignore near-silence and the first 3 s
    gate[:int(3 / FRAME_S)] = False
    g = diff[gate & ok]
    boost = float(np.percentile(g, 95)) if len(g) else float("nan")
    curve = diff - boost
    curve[~(gate & ok)] = np.nan
    gc = curve[np.isfinite(curve)]
    m.update({
        "boost_fitted": round(boost, 2),
        "gain_riding": round(float(np.std(gc)), 2) if len(gc) else None,
        "max_reduction": round(float(-np.min(gc)), 2) if len(gc) else None,     # curve is 3 s-smoothed
    })

    # Distortion ratio (scale-invariant SDR) in short windows: what is left after the best
    # gain for that window is removed. Slow gain changes count as gain, not damage.
    w = int(SDR_WIN_S * SR)
    fo = _frames(o.astype(np.float64), w).reshape(-1, w * 2)
    fp = _frames(p.astype(np.float64), w).reshape(-1, w * 2)
    eo = (fo ** 2).sum(axis=1)
    alpha = (fo * fp).sum(axis=1) / np.maximum(eo, 1e-20)
    err = ((fp - alpha[:, None] * fo) ** 2).sum(axis=1)
    sig = alpha ** 2 * eo
    sdr = 10 * np.log10(np.maximum(sig, 1e-20) / np.maximum(err, 1e-20))
    level = 10 * np.log10(eo / (w * 2) + 1e-20)
    sdr[level < ref.music["I"] - 25] = np.nan
    good = sdr[np.isfinite(sdr)]
    m.update({
        "sdr_median": round(float(np.median(good)), 1) if len(good) else None,
        "sdr_worst5": round(float(np.percentile(good, 5)), 1) if len(good) else None,
    })

    # Peak flattening: change in peak-to-average (crest) ratio in 0.4 s windows.
    cw = int(CREST_WIN_S * SR)
    def crest(x):
        f = _frames(x, cw).reshape(-1, cw * 2).astype(np.float64)
        pk = np.abs(f).max(axis=1)
        rms = np.sqrt((f ** 2).mean(axis=1))
        return 20 * np.log10(pk + 1e-12) - 20 * np.log10(rms + 1e-12), 20 * np.log10(rms + 1e-12)
    c_o, lvl_o = crest(o)
    c_p, _ = crest(p)
    crest_change = c_p - c_o
    crest_change[lvl_o < ref.music["I"] - 20] = np.nan

    # Tone balance: per band, the spectrum change within each 5 s window *at equal level*
    # (so turning loud, bright passages down doesn't read as an EQ change), then the median
    # over the piece.
    nfft = TONE_NFFT
    mono_o = o.mean(axis=1)
    bo = _band_powers(mono_o, nfft)
    bp = _band_powers(p.mean(axis=1), nfft)
    tw = int(TONE_WIN_S * SR) // nfft                    # spectrum frames per tone window (exactly 5 s)
    k = len(bo) // tw
    nb = len(BANDS)
    bo_w = bo[:k * tw].reshape(k, tw, nb).sum(axis=1)
    bp_w = bp[:k * tw].reshape(k, tw, nb).sum(axis=1)
    tone_dev = (10 * np.log10(bp_w / bo_w)
                - 10 * np.log10(bp_w.sum(axis=1, keepdims=True) / bo_w.sum(axis=1, keepdims=True)))
    # Skip quiet windows, judged by the original's RMS level in the time domain.
    win = _frames(mono_o[:k * tw * nfft].astype(np.float64), tw * nfft)
    rms_db = 10 * np.log10((win ** 2).mean(axis=1) + 1e-20) if k else np.zeros(0)
    tone_dev[rms_db < ref.music["I"] - 20] = np.nan
    band_db = np.nanmedian(tone_dev, axis=0) if np.isfinite(tone_dev).any() else np.zeros(len(BANDS))
    for (name, _, _), v in zip(BANDS, band_db):
        m[f"tone_{name.replace(' ', '_')}"] = round(float(v), 2)
    m["tone_max"] = round(float(np.max(np.abs(band_db))), 2)

    # Over full scale: decoded samples at or past 0 dBFS (anywhere in the video).
    over = np.abs(proc) >= 1.0
    m["clipped_samples"] = int(over.sum())                       # channel samples
    clip_times = (np.flatnonzero(over.any(axis=1)) - offset) / SR  # instants, for moments

    cmp = Comparison(m, curve, sdr, crest_change, tone_dev, clip_times)

    # Agreement with the manual version (both measured on the original's timeline).
    if manual is not None and manual.gain_curve is not None:
        a, b = curve, manual.gain_curve[:len(curve)]
        n = min(len(a), len(b))
        both = np.isfinite(a[:n]) & np.isfinite(b[:n])
        if both.sum() > 10:
            m["vs_manual_gain_corr"] = round(float(np.corrcoef(a[:n][both], b[:n][both])[0, 1]), 3)
            m["vs_manual_gain_gap"] = round(float(np.sqrt(np.mean((a[:n][both] - b[:n][both]) ** 2))), 2)
        m["vs_manual_I"] = round(m["I"] - manual.metrics["I"], 2)
        m["vs_manual_LRA"] = round(m["LRA_music"] - manual.metrics["LRA_music"], 2)
    return cmp


def reference_metrics(ref: Reference) -> dict:
    """The original's own numbers, for context in the reports."""
    return {"I": ref.whole["I"], "TP": ref.whole["TP"], "TP_music": ref.music["TP"],
            "I_music": ref.music["I"], "LRA_music": ref.music["LRA"],
            "PLR_music": round(ref.music["TP"] - ref.music["I"], 2), "music_end": round(ref.music_end, 1)}
