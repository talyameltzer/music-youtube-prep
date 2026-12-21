"""How long each step of the processing takes, per video: timing.csv in the output folder.

    with timing.video("rules", src, out_dir):      # one video (done by Method.run)
        with timing.step("export"):                # a step inside it (done by the methods)
            ...

Each video adds one row per step, then a "total" row, to <out_dir>/timing.csv. The file is
appended to, never rewritten, so runs (say, without and then with the limiter) can be
compared; "run" tells the runs apart. Steps outside a timed video are not recorded.
"""
from __future__ import annotations

import csv
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from audio import duration_of

FIELDS = ["run", "method", "video", "video_s", "step", "seconds", "x_realtime"]
RUN = datetime.now().astimezone().isoformat(timespec="seconds")   # when this program started

_current: dict | None = None        # the video being timed


@contextmanager
def video(method: str, src: Path, out_dir: Path, label: str | None = None):
    """Time one video's processing; on the way out (even after an error) write its rows."""
    global _current
    try:
        length = duration_of(src)
    except Exception:
        length = None
    _current = {"method": method, "video": label or src.name, "video_s": length, "steps": []}
    t0 = time.perf_counter()
    try:
        yield
    finally:
        cur, _current = _current, None
        cur["steps"].append(("total", time.perf_counter() - t0))
        write(out_dir, cur)
        print("  time: " + ", ".join(f"{s} {clock(x)}" for s, x in cur["steps"]), flush=True)


@contextmanager
def step(name: str):
    """Time one step of the video being timed (a no-op when none is)."""
    cur = _current
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if cur is not None and cur is _current:
            cur["steps"].append((name, time.perf_counter() - t0))


def batch(method: str, videos: list[Path], out_dir: Path, seconds: float) -> None:
    """One row for a method that processes all its videos in one go (a "command" method)."""
    try:
        length = sum(duration_of(f) for f in videos)
    except Exception:
        length = None
    write(out_dir, {"method": method, "video": f"all {len(videos)} videos", "video_s": length,
                    "steps": [("total", seconds)]})


def write(out_dir: Path, cur: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "timing.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for s, x in cur["steps"]:
            length = cur["video_s"]
            w.writerow({"run": RUN, "method": cur["method"], "video": cur["video"],
                        "video_s": round(length, 1) if length else "", "step": s, "seconds": round(x, 1),
                        # how many times faster than playing the video (for the step)
                        "x_realtime": round(length / x, 1) if length and x >= 0.1 else ""})


def clock(s: float) -> str:
    return f"{s:.1f}s" if s < 60 else f"{int(s // 60)}m{s % 60:02.0f}s"
