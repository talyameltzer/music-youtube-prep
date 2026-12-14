#!/usr/bin/env python3
"""Prepare chamber-music performance videos for YouTube.

Automates the DaVinci Resolve / Fairlight routine:
  1. Measure integrated loudness (BS.1770) and the true peak of the music
     (the closing applause is measured separately).
  2. Boost the audio so it measures the target loudness (-14 LUFS) before compression.
  3. If the boost would push the music's true peaks over the ceiling (+1.0 dBTP), apply a
     light compressor (threshold -11 dB): ratio 1.5, or 1.7 when the boost is more
     than 6.5 dB.
  4. Closing applause: turn it down if its claps would peak over the ceiling, and fade
     it out if it is loud compared with the music. Quiet applause is left alone.
  5. Write an MP4 (video copied untouched) and report the before/after numbers
     (report.html to browse, plus CSV files).

Usage:
  python prep_for_youtube.py VIDEO_OR_FOLDER [...] [-o OUTPUT_DIR] [options]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from checkpoints import Checkpoint, find_checkpoints
import make_report

METHOD = "rules"       # name of this processing method (used in run_info.json and reports)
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


# ---------------------------------------------------------------- processing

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


def process(src: Path, out_dir: Path, st: Settings, dry_run: bool = False) -> Result:
    res = Result(file=src.name, source=str(src.resolve()))
    dur = duration_of(src)
    whole = measure(src)
    res.before_I, res.before_TP_all = whole["I"], whole["TP"]

    # Where does the music end? (closing applause found after the final pause)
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
    with ThreadPoolExecutor(8) as ex:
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

    af = ",".join(chain)

    # Moments worth a sanity check by ear.
    res.checkpoints = find_checkpoints(src, af, whole["I"], boost, music_end, st.ceiling, use_comp)

    # 5. Export (or just measure).
    if dry_run:
        target = src
        final = measure(src, af)
        final_music = measure(src, af, end=music_end)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / src.name
        vcodec = (["-c:v", "copy"] if st.video == "copy" else
                  ["-c:v", "libx264", "-preset", "medium", "-b:v", "10M", "-maxrate", "12M",
                   "-bufsize", "20M", "-pix_fmt", "yuv420p"])
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                        "-map", "0:v:0", "-map", "0:a:0", *vcodec,
                        "-af", af, "-c:a", "aac", "-b:a", st.audio_bitrate, "-ar", "48000",
                        "-movflags", "+faststart", str(target)], check=True)
        final = measure(target)
        final_music = measure(target, end=music_end)
    res.after_I, res.after_TP_all = final["I"], final["TP"]
    res.after_TP_music = final_music["TP"]

    if res.after_I < st.floor:
        res.notes.append(f"quieter than {st.floor} LUFS")
    if res.after_TP_music > st.ceiling + 0.2:
        res.notes.append(f"music peaks at {res.after_TP_music:+.1f} dBTP - check the loud spots")
    if res.after_TP_all > st.ceiling + 0.2 and res.after_TP_all > res.after_TP_music:
        res.notes.append(f"peak {res.after_TP_all:+.1f} dBTP outside the music - applause mid-piece?")
    return res


# ---------------------------------------------------------------- CLI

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="video files or folders")
    ap.add_argument("-o", "--out", default="processed", help="output folder (default: processed)")
    ap.add_argument("--target", type=float, default=-14.0, help="target loudness, LUFS (default -14)")
    ap.add_argument("--ceiling", type=float, default=1.0, help="true-peak limit, dBTP (default +1.0)")
    ap.add_argument("--compress", choices=["auto", "always", "never"], default="auto")
    ap.add_argument("--threshold", type=float, default=-11.0, help="compressor threshold, dB")
    ap.add_argument("--ratio", type=float, default=None,
                    help="compressor ratio (default: 1.5, or 1.7 when the boost is over 6.5 dB)")
    ap.add_argument("--fade", type=float, default=None,
                    help="fade-out length in seconds (0 = none; default: decide from the applause)")
    ap.add_argument("--video", choices=["copy", "h264"], default="copy",
                    help="copy the video untouched (default, no quality loss) or re-encode to H.264")
    ap.add_argument("--dry-run", action="store_true", help="analyze and write the reports only; no videos")
    a = ap.parse_args()

    st = Settings(target=a.target, ceiling=a.ceiling, compress=a.compress,
                  comp_threshold=a.threshold, comp_ratio=a.ratio, fade=a.fade, video=a.video)
    out_dir = Path(a.out)
    started, t0 = datetime.now().astimezone(), time.time()
    results = []
    for f in collect(a.inputs):
        print(f"\n=== {f.name}", flush=True)
        r = process(f, out_dir, st, dry_run=a.dry_run)
        results.append(r)
        print(f"  before:   {r.before_I:6.1f} LUFS   peak: music {r.before_TP_music:+5.1f}, whole {r.before_TP_all:+5.1f}")
        print(f"  boost:    {r.boost_dB:+.1f} dB    -> peak before compression: music {r.boosted_TP_music:+5.1f},"
              f" whole {r.boosted_TP_all:+5.1f}")
        print(grid_table(r, st))
        print(f"  compressor: {r.compressor}")
        print(f"  ending:   applause {r.applause};  {r.fade}")
        print(f"  after:    {r.after_I:6.1f} LUFS   peak: music {r.after_TP_music:+5.1f}, whole {r.after_TP_all:+5.1f}")
        for n in r.notes:
            print(f"  !! {n}")
        if r.checkpoints:
            print("  worth a listen:")
            for c in r.checkpoints:
                print(f"    {c.clock:>7}  {c.kind:<21} {c.detail}")

    if results:
        out_dir.mkdir(parents=True, exist_ok=True)
        info = write_run_info(out_dir, a, st, results, started, time.time() - t0)
        write_reports(results, st, out_dir)
        print(f"Run info:    {info}")


def _cmd_output(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def write_run_info(out_dir: Path, args, st: Settings, results: list[Result],
                   started: datetime, seconds: float) -> Path:
    """run_info.json: what was run, how, on what, and with which code - to know or reproduce a run."""
    here = Path(__file__).resolve().parent
    git = ["git", "-C", str(here)]
    commit = _cmd_output(git + ["rev-parse", "HEAD"])
    changed = _cmd_output(git + ["status", "--porcelain"])
    ffmpeg = _cmd_output(["ffmpeg", "-version"]).split("\n")[0]
    info = {
        "method": METHOD,
        "command": shlex.join([sys.executable, sys.argv[0]] + sys.argv[1:]),   # replay from working_dir
        "working_dir": str(Path.cwd()),
        "inputs": [str(Path(i).resolve()) for i in args.inputs],
        "output_dir": str(out_dir.resolve()),
        "dry_run": args.dry_run,
        "started": started.isoformat(timespec="seconds"),
        "duration_s": round(seconds, 1),
        "videos": [r.file for r in results],
        "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(st).items()},
        "code": {
            "git_commit": commit or None,
            "git_branch": _cmd_output(git + ["branch", "--show-current"]) or None,
            "uncommitted_changes": bool(changed) if commit else None,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "ffmpeg": ffmpeg or None,
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        },
    }
    path = out_dir / "run_info.json"
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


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

if __name__ == "__main__":
    main()
