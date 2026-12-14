#!/usr/bin/env python3
"""Compare processing methods on a set of videos, always against the original.

Methods are defined in methods.json: either a command that processes the videos (run here,
its output kept in OUT/<method>_output and reused next time), or a folder of videos that
were processed elsewhere (e.g. the manual Resolve exports), matched by file name.

Usage:
  python evaluate.py ORIGINALS_DIR [-o evaluation] [--methods manual,rules,boost_only]
                     [--rerun rules] [--config methods.json]

Writes, in the output folder:
  evaluation.html   scorecard, per-video players, gain curves and moments to check
  metrics.csv       one row per video and method
  moments.csv       moments worth a listen, with the method(s) responsible
  evaluation.json   everything the page shows (rebuild it with evaluation_page.py)
  run_info.json     the command, methods, code and software versions
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import eval_metrics as em
import evaluation_page
from prep_for_youtube import collect

HERE = Path(__file__).resolve().parent
COLORS = ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#d55e00", "#56b4e9"]   # Okabe-Ito, colorblind-safe
MANUAL_COLOR = "#5c5c5c"


# ---------------------------------------------------------------- methods

def load_methods(config: Path, wanted: list[str] | None) -> list[dict]:
    cfg = json.loads(config.read_text(encoding="utf-8"))
    names = wanted or list(cfg)
    unknown = [n for n in names if n not in cfg]
    if unknown:
        sys.exit(f"Unknown method(s): {', '.join(unknown)}. Defined in {config}: {', '.join(cfg)}")
    methods, i = [], 0
    for n in names:
        m = dict(cfg[n], name=n)
        if n == "manual":
            m["color"] = MANUAL_COLOR
        else:
            m["color"] = COLORS[i % len(COLORS)]
            i += 1
        methods.append(m)
    return methods


def prepare(method: dict, originals: list[Path], out_dir: Path, rerun: bool) -> dict[str, Path]:
    """Make sure the method's processed videos exist. Returns {file name: processed path}."""
    if method["kind"] == "folder":
        folder = Path(method["folder"])
        folder = folder if folder.is_absolute() else HERE / folder
        method["output"] = str(folder)
        return {f.name: folder / f.name for f in originals if (folder / f.name).exists()}

    target = out_dir / f"{method['name']}_output"
    method["output"] = str(target)
    missing = [f for f in originals if not (target / f.name).exists()]
    if missing or rerun:
        todo = originals if rerun else missing
        cmd = []
        for part in method["command"]:
            if part == "{inputs}":
                cmd += [str(f.resolve()) for f in todo]
            else:
                cmd.append(part.replace("{python}", sys.executable).replace("{output}", str(target.resolve())))
        print(f"\n--- {method['label']}: processing {len(todo)} video(s)", flush=True)
        subprocess.run(cmd, cwd=HERE, check=True)
    else:
        print(f"\n--- {method['label']}: reusing {target}", flush=True)
    return {f.name: target / f.name for f in originals if (target / f.name).exists()}


# ---------------------------------------------------------------- moments

def peaks(score: np.ndarray, dt: float, threshold: float, k: int, min_sep_s: float):
    """Up to k (time, value) where score is highest and >= threshold, min_sep_s apart."""
    s = np.where(np.isfinite(score), score, -np.inf)
    out, sep = [], max(1, int(min_sep_s / dt))
    for i in np.argsort(s)[::-1]:
        if s[i] < threshold or len(out) >= k:
            break
        if all(abs(i - j) >= sep for j, _ in out):
            out.append((int(i), float(s[i])))
    return [(i * dt, v) for i, v in out]


def method_moments(name: str, c: em.Comparison) -> list[dict]:
    found = []
    def add(kind, t, value, text):
        found.append({"t": round(t, 1), "kind": kind, "method": name, "value": round(value, 2), "text": text})

    for t, v in peaks(-c.gain_curve, em.FRAME_S, 2.0, 2, 30):
        add("heaviest compression", max(0.0, t - 1.5), v, f"turned down {v:.1f} dB below the full boost")
    typical = np.nanmedian(c.sdr) if np.isfinite(c.sdr).any() else np.nan
    for t, v in peaks(-c.sdr, em.SDR_WIN_S, -15, 3, 20):
        add("least clean", t, -v, f"distortion ratio {-v:.0f} dB (typical {typical:.0f} dB) - any distortion?")
    for t, v in peaks(-c.crest_change, em.CREST_WIN_S, 3, 3, 20):
        add("peaks flattened", t, v, f"peaks {v:.1f} dB lower relative to the sound around them")
    if c.tone_dev is not None and c.tone_dev.size:
        dev = np.nanmax(np.abs(np.nan_to_num(c.tone_dev, nan=0.0)), axis=1)
        for t, v in peaks(dev, em.TONE_WIN_S, 3, 2, 30):
            row = c.tone_dev[int(t / em.TONE_WIN_S)]
            b = int(np.nanargmax(np.abs(np.nan_to_num(row, nan=0.0))))
            add("tone change", t, v, f"{em.BANDS[b][0]} {row[b]:+.1f} dB compared with the rest of the sound")
    if c.clip_times is not None and len(c.clip_times):
        ct = np.sort(c.clip_times)
        groups = np.split(ct, np.flatnonzero(np.diff(ct) > 1.0) + 1)
        for g in sorted(groups, key=len, reverse=True)[:3]:
            add("over full scale", max(0.0, float(g[0])), len(g),
                f"{len(g)} sample(s) at or past full scale - any crackle?")
    return found


def disagreement_moments(comps: dict[str, em.Comparison], labels: dict[str, str]) -> list[dict]:
    found, names = [], list(comps)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ca, cb = comps[a].gain_curve, comps[b].gain_curve
            n = min(len(ca), len(cb))
            d = ca[:n] - cb[:n]
            for t, v in peaks(np.abs(d), em.FRAME_S, 2.0, 2, 30):
                i_t = int(t / em.FRAME_S)
                lo, hi = (a, b) if d[i_t] < 0 else (b, a)
                found.append({"t": round(max(0.0, t - 1.5), 1), "kind": "methods disagree", "method": lo,
                              "other": hi, "value": round(v, 2),
                              "text": f"{labels[lo]} turns it down {v:.1f} dB more than {labels[hi]}"})
    return found


def merge_moments(items: list[dict], window_s: float = 5.0) -> list[dict]:
    """Same kind of moment within a few seconds, from different methods -> one moment."""
    merged: list[dict] = []
    for it in sorted(items, key=lambda x: (x["kind"], x["t"])):
        last = merged[-1] if merged else None
        if (last and last["kind"] == it["kind"] and it["t"] - last["t"] <= window_s
                and it["method"] not in [e["method"] for e in last["entries"]] and it["kind"] != "methods disagree"):
            last["entries"].append(it)
        else:
            merged.append({"t": it["t"], "kind": it["kind"], "entries": [it]})
    return sorted(merged, key=lambda m: m["t"])


# ---------------------------------------------------------------- main

def downsample(curve: np.ndarray, step: int = 10) -> list:
    """0.1 s curve -> one value per second (nan -> None) for the page."""
    k = len(curve) // step
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # all-nan seconds (silence) -> None
        x = np.nanmean(curve[:k * step].reshape(k, step), axis=1)
    return [None if not np.isfinite(v) else round(float(v), 2) for v in x]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="original videos, or folders of them")
    ap.add_argument("-o", "--out", default="evaluation", help="output folder (default: evaluation)")
    ap.add_argument("--methods", help="comma-separated method names (default: all in the config)")
    ap.add_argument("--rerun", default="", help="comma-separated methods to process again even if done")
    ap.add_argument("--config", default=str(HERE / "methods.json"))
    a = ap.parse_args()

    started, t0 = datetime.now().astimezone(), time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    originals = collect(a.inputs)
    names = [f.name for f in originals]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        sys.exit("These file names appear more than once in the inputs, and outputs are matched by name: "
                 + ", ".join(dupes) + ". Evaluate those folders separately, or rename the files.")
    methods = load_methods(Path(a.config), a.methods.split(",") if a.methods else None)
    rerun = set(filter(None, a.rerun.split(",")))
    versions = {m["name"]: prepare(m, originals, out_dir, m["name"] in rerun) for m in methods}
    labels = {m["name"]: m["label"] for m in methods}

    videos, rows, moment_rows = [], [], []
    for f in originals:
        print(f"\n=== {f.name}", flush=True)
        ref = em.Reference.load(f)
        comps: dict[str, em.Comparison] = {}
        order = sorted(methods, key=lambda m: m["name"] != "manual")       # manual first, for the agreement measures
        for m in order:
            p = versions[m["name"]].get(f.name)
            if p is None:
                continue
            c = em.compare(ref, p, manual=comps.get("manual") if m["name"] != "manual" else None)
            comps[m["name"]] = c
            print(f"  {m['label']:<12} I {c.metrics['I']:6.1f}  TP {c.metrics['TP']:+5.1f}  "
                  f"range {c.metrics['delta_LRA']:+5.1f} LU  riding {c.metrics['gain_riding']} dB  "
                  f"distortion ratio {c.metrics['sdr_median']} dB", flush=True)
            rows.append({"video": f.name, "method": m["name"], **c.metrics})
        found = [x for n, c in comps.items() for x in method_moments(n, c)]
        found += disagreement_moments(comps, labels)
        moments = merge_moments(found)
        for mo in moments:
            for e in mo["entries"]:
                moment_rows.append({"video": f.name, "time": em_clock(mo["t"]), "seconds": mo["t"],
                                    "what": mo["kind"], "method": e["method"], "detail": e["text"]})
        videos.append({
            "file": f.name, "original": str(f.resolve()),
            "versions": {n: str(versions[n][f.name].resolve()) for n in comps},
            "reference": em.reference_metrics(ref),
            "metrics": {n: c.metrics for n, c in comps.items()},
            "curves": {n: downsample(c.gain_curve) for n, c in comps.items()},
            "moments": moments,
        })
        del ref, comps

    # metrics.csv (one row per video x method), moments.csv
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "moments.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["video", "time", "seconds", "what", "method", "detail"])
        w.writeheader()
        w.writerows(moment_rows)

    run = run_info(a, methods, originals, started, time.time() - t0)
    (out_dir / "run_info.json").write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    data = {"created": started.isoformat(timespec="seconds"), "methods": methods, "videos": videos, "run": run}
    (out_dir / "evaluation.json").write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    page = evaluation_page.build(out_dir)
    print(f"\nEvaluation page: {page}\nMetrics:         {out_dir / 'metrics.csv'}\n"
          f"Moments:         {out_dir / 'moments.csv'}")


def em_clock(t: float) -> str:
    m, s = divmod(int(round(t)), 60)
    return f"{m}:{s:02d}"


def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def run_info(a, methods, originals, started, seconds) -> dict:
    git = ["git", "-C", str(HERE)]
    commit = _out(git + ["rev-parse", "HEAD"])
    return {
        "tool": "evaluate.py",
        "command": shlex.join([sys.executable, sys.argv[0]] + sys.argv[1:]),   # replay from working_dir
        "working_dir": str(Path.cwd()),
        "inputs": [str(Path(i).resolve()) for i in a.inputs],
        "videos": [f.name for f in originals],
        "methods": {m["name"]: {k: m[k] for k in ("label", "kind", "description", "output") if k in m}
                    for m in methods},
        "started": started.isoformat(timespec="seconds"),
        "duration_s": round(seconds, 1),
        "code": {"git_commit": commit or None,
                 "git_branch": _out(git + ["branch", "--show-current"]) or None,
                 "uncommitted_changes": bool(_out(git + ["status", "--porcelain"]))
                 if commit else None},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "ffmpeg": (_out(["ffmpeg", "-version"]).split("\n")[0]) or None,
                     "os": f"{platform.system()} {platform.release()} ({platform.machine()})"},
    }


if __name__ == "__main__":
    main()
