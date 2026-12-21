"""The rule-based method: DaVinci Resolve / Fairlight routine as rules.

  1. Measure integrated loudness (BS.1770) and the true peak of the music
     (the closing applause is measured separately).
  2. Boost the audio so it measures the target loudness (-14 LUFS) before compression.
  3. If the boost would push the music's true peaks over the ceiling (+1.0 dBTP), apply a
     light compressor (threshold -11 dB): ratio 1.5, or 1.7 when the boost is more
     than 6.5 dB.
  4. Closing applause: turn it down if its claps would peak over the ceiling, and fade
     it out if it is loud compared with the music. Quiet applause is left alone.
     Optional (--limiter): a true-peak limiter last, 0.5 dB under the ceiling, which turns
     down only the milliseconds around peaks the compressor leaves over it. It is used only
     in short windows around those peaks (and not at all if there are none); everywhere
     else the audio is exactly what it would be without it.
  5. Write an MP4 (video copied untouched); the reports (report.html, CSV files) cover
     the before/after numbers, the compression grid and moments worth a listen.
"""
from __future__ import annotations

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

import make_report
import timing
from audio import duration_of, envelope_db, find_end_applause, measure
from processing_methods.base import Method, export, video_codec
from processing_methods.checkpoints import Checkpoint, find_checkpoints


# ---------------------------------------------------------------- settings and results

@dataclass
class Settings:
    target: float = -14.0          # LUFS the boost aims for (pre-compression, as in Resolve)
    floor: float = -17.0           # never end up quieter than this
    ceiling: float = 1.0           # true peak limit, dBTP
    comp_threshold: float = -11.0  # dB
    comp_ratio: float | None = None  # None = auto: 1.5, or 1.7 for big boosts
    ratio_gentle: float = 1.5
    ratio_firm: float = 1.7
    firm_above: float = 6.5        # boost (dB) above which the firmer ratio is used
    comp_attack: float = 3.0       # ms
    comp_release: float = 150.0    # ms
    compress: str = "auto"         # auto | always | never
    fade: float | None = None      # None = decide from the applause; 0 = none; >0 = seconds
    fade_if_louder: float = -6.2   # fade the applause when it is louder than (music loudness + this)
    fade_offset: float = 0.5       # start the fade this long after the applause begins
    # True-peak limiter, last in the chain: turns down only the few milliseconds around a peak
    # that would go over the ceiling, so the compressor doesn't have to be stronger.
    limiter: bool = False
    limiter_margin: float = 0.5    # dB below the ceiling: room for the peaks AAC encoding adds
    limiter_attack: float = 5.0    # ms (look-ahead)
    limiter_release: float = 50.0  # ms
    limiter_oversample: int = 4    # run at 4x the sample rate, to catch peaks between samples
    # The limiter is used only in windows around the peaks it turns down; everywhere else the
    # audio is exactly what it would be without it. Each window starts this long before the
    # first turned-down 10 ms block and ends this long after the last (room for the look-ahead
    # and the release), with a short crossfade at each end.
    limiter_pad_before: float = 0.05   # s
    limiter_pad_after: float = 0.2     # s
    limiter_crossfade: float = 0.01    # s
    # Smaller turn-downs don't count: they are far inside the margin and nobody hears them,
    # and without them a video often needs no limiter at all (and comes out exactly as without).
    limiter_min_db: float = 0.1
    video: str = "copy"            # copy | h264
    audio_bitrate: str = "320k"
    # Compression grid shown in the report (threshold dB x ratio): the music's true peak
    # and loudness for each pair, so the choice can be checked or made by hand.
    grid_thresholds: tuple = (-11.0, -11.5, -12.0, -12.5, -13.0)
    grid_ratios: tuple = tuple(round(1.2 + 0.1 * i, 1) for i in range(9))   # 1.2 ... 2.0


@dataclass
class Result:
    file: str
    source: str = ""            # path of the original video
    before_I: float = 0.0
    before_TP_all: float = 0.0
    before_TP_music: float = 0.0
    boost_dB: float = 0.0
    boosted_TP_music: float = 0.0   # after the boost, before compression
    boosted_TP_all: float = 0.0
    compressor: str = "off"
    comp_threshold: float | None = None
    comp_ratio: float | None = None
    applause: str = ""
    fade: str = ""
    limiter: str = "off"        # its limit, and where and how much it turned peaks down
    after_I: float = 0.0
    after_TP_music: float = 0.0
    after_TP_all: float = 0.0
    notes: list[str] = field(default_factory=list)
    # (threshold, ratio) -> {"TP": music true peak, "I": music loudness}, after boost + compressor
    grid: dict = field(default_factory=dict)
    checkpoints: list = field(default_factory=list)   # moments worth a listen


def compressor(threshold: float, ratio: float, st: Settings) -> str:
    return (f"acompressor=threshold={threshold}dB:ratio={ratio}"
            f":attack={st.comp_attack}:release={st.comp_release}"
            f":detection=peak:knee=1:link=maximum")


def limiter(limit_db: float, st: Settings) -> str:
    """ffmpeg true-peak limiter at limit_db (dBTP). alimiter can't limit above 0 dBFS, so the
    signal is scaled down 6 dB going in and back up coming out (lossless: the chain is float)."""
    pre = 6.0
    sr = 48000 * st.limiter_oversample
    return (f"aresample={sr},alimiter=level_in={10 ** (-pre / 20):.6f}"
            f":limit={10 ** ((limit_db - pre) / 20):.6f}:level_out={10 ** (pre / 20):.6f}"
            f":attack={st.limiter_attack}:release={st.limiter_release}:level=0:latency=1,aresample=48000")


BLOCK = 0.01                       # s: the limiter analysis works in 10 ms blocks
SR = 48000                         # every export is 48 kHz


@dataclass
class AudioLayout:
    channels: int
    layout: str        # e.g. "stereo"; "" if the file doesn't say
    offset: float      # s the (decoded) audio starts after the start of the file, e.g. after the picture


def audio_layout(src: Path) -> AudioLayout:
    """The source audio's channels and where it starts, so a re-assembled soundtrack keeps them."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                          "-show_entries", "stream=channels,channel_layout,start_time:format=start_time",
                          "-of", "json", str(src)], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    st, fmt = j["streams"][0], j.get("format", {})
    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return 0.0
    return AudioLayout(int(st["channels"]), st.get("channel_layout") or "",
                       max(0.0, num(st.get("start_time")) - num(fmt.get("start_time"))))


def audio_gap(src: Path) -> float:
    """The largest break in the source audio's timeline, in seconds: a gap between packets,
    or an overlap. Raw decoded audio has no timestamps, so a break would shift everything
    after it against the picture in a re-assembled soundtrack. Reads packet times only."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                          "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        # pts, duration; a row may go on with side data (e.g. "Skip Samples,..." for AAC
        # priming), and a packet without a time says N/A. Such a packet is kept as a hole, so
        # that no gap is measured across it.
        try:
            pts, dur = (float(v) for v in line.split(",")[:2])
            rows.append((pts, dur))
        except ValueError:
            rows.append(None)
    gaps = [abs(b[0] - (a[0] + a[1])) for a, b in zip(rows, rows[1:]) if a and b]
    return max(gaps, default=0.0)


def _decode(src: Path, af: str) -> subprocess.Popen:
    """Start ffmpeg decoding src's audio through filter af, as 48 kHz float on stdout, with the
    source's channels (the same ones export() keeps)."""
    return subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0", "-af", af,
                             "-ar", str(SR), "-f", "f32le", "-"], stdout=subprocess.PIPE)


def _check(p: subprocess.Popen) -> None:
    if p.wait():
        raise subprocess.CalledProcessError(p.returncode, p.args)


def turn_down(src: Path, without: str, with_limiter: str, limit_db: float) -> np.ndarray:
    """dB the limiter turned the peak down, per 10 ms block (all channels): the audio with
    and without the limiter, peak against peak. Only blocks peaking within 6 dB of the limit
    count (0 elsewhere): the limiter can't act below it, and in quiet blocks the resampling
    in its path (~-90 dBFS) would look like a turn-down. Read a minute at a time, so that
    long performances don't need the whole audio in memory."""
    blk = int(SR * BLOCK) * audio_layout(src).channels     # samples in 10 ms, all channels

    def peaks(af):
        out = []
        with _decode(src, af) as p:
            while data := p.stdout.read(blk * 4 * 6000):   # one minute, in bytes
                x = np.frombuffer(data, dtype=np.float32)
                if len(x) % blk:                           # the last, partial block: padded, not dropped
                    x = np.concatenate([x, np.zeros(blk - len(x) % blk, dtype=np.float32)])
                out.append(np.abs(x).reshape(-1, blk).max(axis=1))
        _check(p)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    a, b = peaks(without), peaks(with_limiter)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    near = a > 10 ** ((limit_db - 6) / 20)
    return np.where(near, 20 * np.log10(np.maximum(a, 1e-9) / np.maximum(b, 1e-9)), 0.0)


def limiter_moments(down: np.ndarray, min_db: float = 0.3,
                    bridge_s: float = 0.5) -> list[tuple[float, float, float]]:
    """Where the limiter turned the sound down by min_db or more: [(start s, most dB, total s
    turned down)]. Blocks less than bridge_s apart count as one moment."""
    idx = np.where(down > min_db)[0]
    moments, bridge = [], int(bridge_s / BLOCK)
    start = prev = None
    for i in list(idx) + [None]:
        if i is not None and prev is not None and i - prev <= bridge:
            prev = i
            continue
        if start is not None:
            blocks = idx[(idx >= start) & (idx <= prev)]
            moments.append((start * BLOCK, float(down[blocks].max()), len(blocks) * BLOCK))
        start = prev = i
    return moments


def limiter_windows(down: np.ndarray, st: Settings) -> list[tuple[float, float]]:
    """The stretches (start s, end s) to take from the limited audio: every block the limiter
    turned down by limiter_min_db or more, padded for its look-ahead and release; overlapping
    windows merge."""
    wins: list[list[float]] = []
    for i in np.where(down >= st.limiter_min_db)[0]:
        s, e = max(0.0, i * BLOCK - st.limiter_pad_before), (i + 1) * BLOCK + st.limiter_pad_after
        if wins and s <= wins[-1][1]:
            wins[-1][1] = e
        else:
            wins.append([s, e])
    return [(round(float(s), 3), round(float(e), 3)) for s, e in wins]


def export_windowed(src: Path, dst: Path, without: str, with_limiter: str,
                    windows: list[tuple[float, float]], st: Settings) -> None:
    """Write dst like export(), but take the audio from the limited chain only inside
    `windows` (with a short linear crossfade at each end) and from the chain without the
    limiter everywhere else, so that outside the windows the samples going into the AAC
    encoder are exactly those of the export without the limiter. The two chains are decoded
    side by side and spliced a minute at a time."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    lay = audio_layout(src)
    ch = lay.channels
    xf = max(1, round(st.limiter_crossfade * SR))
    # A window that starts at the very beginning has no fade-in: limited from the first sample.
    spans = [(round(s * SR) if s > 0 else -xf, round(e * SR)) for s, e in windows]
    # Raw audio has no timestamps: give it the source's channel layout, and shift it to where
    # the source's audio starts (-itsoffset is ignored for raw input; asetpts changes only
    # timestamps), so it sits against the picture exactly as export() would put it.
    pcm = ["-f", "f32le", "-ar", str(SR),
           *(["-ch_layout", lay.layout] if lay.layout else ["-ac", str(ch)]), "-i", "pipe:"]
    shift = ["-af", f"asetpts=PTS+{lay.offset:.6f}/TB"] if lay.offset > 0 else []
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-i", str(src), *pcm,
                            "-map", "0:v:0", "-map", "1:a:0", *video_codec(st.video), *shift,
                            "-c:a", "aac", "-b:a", st.audio_bitrate, "-ar", str(SR),
                            "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
    chunk = SR * 60 * ch * 4                           # one minute of float audio, in bytes
    with _decode(src, without) as dry_p, _decode(src, with_limiter) as lim_p:
        pos = 0                                        # sample frames written so far
        while data := dry_p.stdout.read(chunk):
            dry = np.frombuffer(data, dtype=np.float32).reshape(-1, ch)
            lim = np.frombuffer(lim_p.stdout.read(len(data)), dtype=np.float32).reshape(-1, ch)
            n = len(dry)
            w = np.zeros(n, dtype=np.float32)          # share of the limited audio
            for s, e in spans:                         # only where the window meets this chunk
                a, b = max(s, pos), min(e, pos + n)
                if a < b:
                    t = np.arange(a, b)
                    ramp = np.clip(np.minimum(t - s, e - t) / xf, 0, 1).astype(np.float32)
                    w[a - pos:b - pos] = np.maximum(w[a - pos:b - pos], ramp)
            out = dry.copy()
            k = min(n, len(lim))                       # the limited chain may end a few samples early
            mix = w[:k] > 0
            out[:k][mix] = (dry[:k][mix] * (1 - w[:k][mix, None]) + lim[:k][mix] * w[:k][mix, None])
            enc.stdin.write(out.tobytes())
            pos += n
        lim_p.stdout.read()                            # let it finish
    enc.stdin.close()
    _check(dry_p), _check(lim_p), _check(enc)


def process_video(src: Path, dst: Path, st: Settings, dry_run: bool = False) -> Result:
    res = Result(file=src.name, source=str(src.resolve()))
    with timing.step("measure loudness"):
        dur = duration_of(src)
        whole = measure(src)
    res.before_I, res.before_TP_all = whole["I"], whole["TP"]

    # Where does the music end? (closing applause found after the final pause)
    with timing.step("find closing applause"):
        app = find_end_applause(envelope_db(src), whole["I"])
    music_end = app.onset if app.onset is not None else dur
    if app.onset is None:
        res.applause = "not found"
        res.notes.append("no closing applause found - check the end")
    else:
        res.applause = f"from {app.onset:.1f}s, {app.level:+.1f} dB vs music"

    # 1. Boost - what "Analyze audio levels" + dragging the level up does.
    boost = round(st.target - whole["I"], 1)
    res.boost_dB = boost

    # 2. Compression, judged on the music's peaks (not the applause).
    with timing.step("measure music peak"):
        tp_music = measure(src, end=music_end)["TP"]
    res.before_TP_music = tp_music
    boosted_peak = tp_music + boost
    # A boost raises every peak by exactly the boost.
    res.boosted_TP_music = round(boosted_peak, 1)
    res.boosted_TP_all = round(whole["TP"] + boost, 1)

    # Grid: what each (threshold, ratio) pair would do to the music's peaks and loudness.
    pairs = [(t, r) for t in st.grid_thresholds for r in st.grid_ratios]
    def try_pair(tr):
        m = measure(src, f"volume={boost:.2f}dB," + compressor(tr[0], tr[1], st), end=music_end)
        return tr, {"TP": m["TP"], "I": m["I"]}
    with timing.step("compression grid"), ThreadPoolExecutor(8) as ex:
        res.grid = dict(ex.map(try_pair, pairs))

    if st.compress == "always":
        use_comp = True
    elif st.compress == "never":
        use_comp = False
    else:
        use_comp = boosted_peak > st.ceiling
    chain = [f"volume={boost:.2f}dB"]
    if use_comp:
        ratio = st.comp_ratio or (st.ratio_firm if boost > st.firm_above else st.ratio_gentle)
        chain.append(compressor(st.comp_threshold, ratio, st))
        res.compressor = f"threshold {st.comp_threshold:g} dB, ratio {ratio}"
        res.comp_threshold, res.comp_ratio = st.comp_threshold, ratio

    # 3. Closing applause: turn down claps that would peak over the ceiling.
    if app.onset is not None:
        with timing.step("measure applause peak"):
            tp_app = measure(src, ",".join(chain), start=app.onset)["TP"]
        if tp_app > st.ceiling:
            cut = round(tp_app - st.ceiling + 0.3, 1)
            chain.append(f"volume=-{cut}dB:enable='gte(t,{app.onset:.2f})'")
            res.applause += f", lowered {cut} dB"

    # 4. Fade-out.
    if st.fade is not None:
        fade_start = dur - st.fade if st.fade > 0 else None
        why = "manual"
    elif app.onset is not None and app.level > st.fade_if_louder:
        fade_start = app.onset + st.fade_offset
        why = "loud applause"
    else:
        fade_start = None
        why = "applause already quiet" if app.onset is not None else "none"
    if st.fade is None and app.onset is not None and abs(app.level - st.fade_if_louder) < 1.5:
        res.notes.append("applause loudness is borderline for a fade - listen to the end")
    if fade_start is not None:
        length = dur - fade_start
        chain.append(f"afade=t=out:st={fade_start:.2f}:d={length:.2f}:curve=tri")
        res.fade = f"{length:.1f}s from {fade_start:.1f}s ({why})"
    else:
        res.fade = f"no fade ({why})"

    # 5. True-peak limiter, last, so it also catches what the steps above leave over the ceiling.
    #    It is used only in windows around the peaks it actually turns down, and left out
    #    altogether when it turns nothing down.
    without_limiter = ",".join(chain)
    limit = st.ceiling - st.limiter_margin
    windows: list[tuple[float, float]] = []
    down = None

    def plan(limit, again=""):
        with timing.step(again + "limiter: find windows"):
            with_limiter = without_limiter + "," + limiter(limit, st)
            down = turn_down(src, without_limiter, with_limiter, limit)
            return with_limiter, down, limiter_windows(down, st)

    def write(with_limiter, windows, again=""):
        if windows and whole_track:
            with timing.step(again + "export, limiter throughout"):
                export(src, dst, with_limiter, audio_bitrate=st.audio_bitrate, video=st.video)
        elif windows:
            with timing.step(again + "export, limiter in windows"):
                export_windowed(src, dst, without_limiter, with_limiter, windows, st)
        else:
            with timing.step(again + "export"):
                export(src, dst, without_limiter, audio_bitrate=st.audio_bitrate, video=st.video)

    def measure_result(again=""):
        with timing.step(again + "measure result"):
            return measure(target)

    with_limiter = without_limiter
    # Splicing works on raw audio, which has no timestamps: with a break in the source's
    # timeline it would shift the sound after it. Then the limiter goes on the whole track,
    # through the normal export, which keeps the timeline.
    gap = audio_gap(src) if st.limiter else 0.0
    whole_track = gap > 0.001
    if st.limiter:
        with_limiter, down, windows = plan(limit)

    # 6. Export (or just measure).
    if dry_run:
        # Measured with the limiter everywhere: outside the windows it changes nothing audible.
        target = src
        with timing.step("measure result (dry run)"):
            final = measure(src, with_limiter if windows else without_limiter)
            final_music = measure(src, with_limiter if windows else without_limiter, end=music_end)
    else:
        target = dst
        write(with_limiter, windows)
        final = measure_result()
        if st.limiter and final["TP"] > st.ceiling:
            # AAC added more than the margin: once more, with the limit lowered by the excess.
            limit = round(limit - (final["TP"] - st.ceiling) - 0.1, 2)
            with_limiter, down, windows = plan(limit, "retry: ")
            write(with_limiter, windows, "retry: ")
            final = measure_result("retry: ")
        with timing.step("measure result (music)"):
            final_music = measure(target, end=music_end)

    # Moments worth a sanity check by ear, for the chain actually delivered (after any retry).
    # (With windows, measured on the limited chain throughout: the same, to within ~0.00001 dB.)
    af = with_limiter if windows else without_limiter
    with timing.step("find moments to check"):
        res.checkpoints = find_checkpoints(src, af, whole["I"], boost, music_end, st.ceiling, use_comp)

    if st.limiter:
        if windows and whole_track:
            res.notes.append(f"the audio has a {gap:.3f}s break in its timeline: the limiter was"
                             f" used throughout, and times after the break may be off")
        if not windows:
            res.limiter = f"limit {limit:+.1f} dBTP: not needed - no peak reached it, so it was left out"
        else:
            moments = limiter_moments(down)
            span = ("used throughout (the audio's timeline has a break)" if whole_track else
                    f"used only in {len(windows)} window{'s' if len(windows) > 1 else ''},"
                    f" {sum(e - s for s, e in windows):.1f}s in all; the rest is untouched")
            if moments:
                most = max(m[1] for m in moments)
                res.limiter = (f"limit {limit:+.1f} dBTP: {len(moments)} moment{'s' if len(moments) > 1 else ''},"
                               f" at most {-most:.1f} dB, {sum(m[2] for m in moments):.2f}s in all; {span}")
                for t0, db, secs in sorted(moments, key=lambda m: -m[1])[:5]:
                    if db >= 0.5:
                        res.checkpoints.append(Checkpoint(t0, "limiter", f"peak turned down {db:.1f} dB"
                                                          f" for {secs * 1000:.0f} ms - any audible distortion?"))
                res.checkpoints.sort(key=lambda c: c.time)
            else:
                res.limiter = f"limit {limit:+.1f} dBTP: nothing turned down by 0.3 dB or more; {span}"
    res.after_I, res.after_TP_all = final["I"], final["TP"]
    res.after_TP_music = final_music["TP"]

    if res.after_I < st.floor:
        res.notes.append(f"quieter than {st.floor} LUFS")
    if res.after_TP_music > st.ceiling + 0.2:
        res.notes.append(f"music peaks at {res.after_TP_music:+.1f} dBTP - check the loud spots")
    if res.after_TP_all > st.ceiling + 0.2 and res.after_TP_all > res.after_TP_music:
        res.notes.append(f"peak {res.after_TP_all:+.1f} dBTP outside the music - applause mid-piece?")
    return res



# ---------------------------------------------------------------- reports

def grid_table(r: Result, st: Settings) -> str:
    """Music true peak for each (threshold, ratio); * = setting used."""
    lines = ["  compression grid - music true peak (dBTP) after boost + compressor; * = used",
             "    threshold \\ ratio " + "".join(f"{x:>8g}" for x in st.grid_ratios)]
    for t in st.grid_thresholds:
        cells = []
        for q in st.grid_ratios:
            mark = "*" if (t, q) == (r.comp_threshold, r.comp_ratio) else " "
            cells.append(f"{r.grid[(t, q)]['TP']:+7.1f}{mark}")
        lines.append(f"    {t:>8g} dB        " + "".join(cells))
    return "\n".join(lines)


def write_reports(results: list[Result], st: Settings, out_dir: Path):
    """report.csv: one row per video (peaks before, after the boost and after processing; settings used).
    compression_grid.csv: one row per video x (threshold, ratio), with peak and loudness."""
    pairs = [(t, q) for t in st.grid_thresholds for q in st.grid_ratios]
    rep = out_dir / "report.csv"
    with open(rep, "w", newline="", encoding="utf-8") as fh:
        skip = ("grid", "checkpoints")
        base = [k for k in asdict(results[0]) if k not in skip]
        w = csv.DictWriter(fh, fieldnames=base + ["checkpoints"])
        w.writeheader()
        for r in results:
            d = {k: v for k, v in asdict(r).items() if k not in skip}
            d["notes"] = "; ".join(r.notes)
            d["checkpoints"] = len(r.checkpoints)
            w.writerow(d)
    grid = out_dir / "compression_grid.csv"
    with open(grid, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "boost_dB", "boosted_TP_music", "ceiling", "threshold_dB", "ratio",
                    "TP_music_after", "I_music_after", "within_ceiling", "used"])
        for r in results:
            for t, q in pairs:
                g = r.grid[(t, q)]
                w.writerow([r.file, r.boost_dB, r.boosted_TP_music, st.ceiling, t, q, g["TP"], g["I"],
                            "yes" if g["TP"] <= st.ceiling else "no",
                            "yes" if (t, q) == (r.comp_threshold, r.comp_ratio) else ""])
    cp = out_dir / "checkpoints.csv"
    with open(cp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "time", "seconds", "what", "detail"])
        for r in results:
            for c in r.checkpoints:
                w.writerow([r.file, c.clock, round(c.time, 1), c.kind, c.detail])
    page = make_report.build(out_dir, target=st.target, floor=st.floor)
    print(f"\nReport page: {page}\nReport:      {rep}\nGrid:        {grid}\nCheckpoints: {cp}")


# ---------------------------------------------------------------- the method

class Rules(Method):
    kind = "rules"

    def __init__(self, name: str = "rules", label: str | None = "Rules", description: str = "",
                 yardstick: bool = False, settings: Settings | None = None, dry_run: bool = False,
                 verbose: bool = True, **options):
        """options: any Settings field, e.g. {"comp_ratio": 1.7} in methods.json."""
        super().__init__(name, label, description, yardstick)
        known = {f.name for f in fields(Settings)}
        unknown = set(options) - known
        if unknown:
            raise ValueError(f"Unknown rules setting(s): {', '.join(sorted(unknown))}")
        self.st = settings or Settings(**options)
        self.dry_run = dry_run
        self.verbose = verbose
        self.results: list[Result] = []

    def settings(self) -> dict:
        d = asdict(self.st)
        d["dry_run"] = self.dry_run
        return d

    def process(self, src: Path, dst: Path) -> dict:
        if self.verbose:
            print(f"\n=== {src.name}", flush=True)
        r = process_video(src, dst, self.st, dry_run=self.dry_run)
        self.results.append(r)
        if self.verbose:
            print_result(r, self.st)
        return {"boost_dB": r.boost_dB,
                "compressor": r.compressor,
                "comp_threshold": r.comp_threshold,
                "comp_ratio": r.comp_ratio,
                "applause": r.applause,
                "fade": r.fade,
                "limiter": r.limiter,
                "notes": r.notes}

    def finish(self, out_dir: Path, done: dict[str, dict]) -> None:
        if self.results:
            write_reports(self.results, self.st, out_dir)
            self.results = []


def print_result(r: Result, st: Settings) -> None:
    print(f"  before:   {r.before_I:6.1f} LUFS   peak: music {r.before_TP_music:+5.1f}, whole {r.before_TP_all:+5.1f}")
    print(f"  boost:    {r.boost_dB:+.1f} dB    -> peak before compression: music {r.boosted_TP_music:+5.1f},"
          f" whole {r.boosted_TP_all:+5.1f}")
    print(grid_table(r, st))
    print(f"  compressor: {r.compressor}")
    print(f"  ending:   applause {r.applause};  {r.fade}")
    if r.limiter != "off":
        print(f"  limiter:  {r.limiter}")
    print(f"  after:    {r.after_I:6.1f} LUFS   peak: music {r.after_TP_music:+5.1f}, whole {r.after_TP_all:+5.1f}")
    for n in r.notes:
        print(f"  !! {n}")
    if r.checkpoints:
        print("  worth a listen:")
        for c in r.checkpoints:
            print(f"    {c.clock:>7}  {c.kind:<21} {c.detail}")
