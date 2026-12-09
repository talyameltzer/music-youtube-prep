#!/usr/bin/env python3
"""Heatmap of the compression grid: the music's true peak for each (threshold, ratio).

Reads compression_grid.csv written by prep_for_youtube.py.

Usage:
  python plot_grid.py OUTPUT/compression_grid.csv                    # every video
  python plot_grid.py OUTPUT/compression_grid.csv "performance_#9"   # one video

Images go to <folder of the csv>/grid_search_TP/<video>.png (or -o FOLDER).
Blue cells keep the true peak within the ceiling, red cells go over it, and gray
is close to the ceiling. A dark line separates the cells within the ceiling from those
over it. The setting the tool used is outlined.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

# Diverging blue <-> red with a neutral gray midpoint (at the ceiling).
CMAP = LinearSegmentedColormap.from_list(
    "tp", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c62a2b"])
TEXT, TEXT_2, SURFACE = "#191919", "#666666", "#ffffff"


def load(csv_path: Path) -> dict[str, list[dict]]:
    by_file = defaultdict(list)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            by_file[row["file"]].append(row)
    return by_file


def match(name: str, files: list[str]) -> str:
    """Accept the file name with or without .mp4."""
    for f in files:
        if name in (f, Path(f).stem):
            return f
    sys.exit(f"'{name}' is not in the grid file. Videos in it:\n  " + "\n  ".join(files))


def luminance(rgba) -> float:
    r, g, b = rgba[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def plot(rows: list[dict], out_png: Path) -> None:
    thresholds = sorted({float(r["threshold_dB"]) for r in rows}, reverse=True)   # -11 at top
    ratios = sorted({float(r["ratio"]) for r in rows})
    tp = {(float(r["threshold_dB"]), float(r["ratio"])): float(r["TP_music_after"]) for r in rows}
    used = next(((float(r["threshold_dB"]), float(r["ratio"])) for r in rows if r["used"] == "yes"), None)
    ceiling = float(rows[0].get("ceiling") or 1.0)
    name, boost, boosted = rows[0]["file"], float(rows[0]["boost_dB"]), float(rows[0]["boosted_TP_music"])

    grid = [[tp[(t, q)] for q in ratios] for t in thresholds]
    span = max(abs(v - ceiling) for row in grid for v in row) or 1.0
    norm = TwoSlopeNorm(vcenter=ceiling, vmin=ceiling - span, vmax=ceiling + span)

    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(ratios), 1.9 + 0.6 * len(thresholds)), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(grid, cmap=CMAP, norm=norm, aspect="auto")

    # 2px surface gaps between cells
    for i in range(len(thresholds) + 1):
        ax.axhline(i - 0.5, color=SURFACE, lw=2)
    for j in range(len(ratios) + 1):
        ax.axvline(j - 0.5, color=SURFACE, lw=2)

    for i, t in enumerate(thresholds):
        for j, q in enumerate(ratios):
            v = grid[i][j]
            dark_bg = luminance(CMAP(norm(v))) < 0.5
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9,
                    color=SURFACE if dark_bg else TEXT)
    # Boundary between settings that keep the peak within the ceiling and those that don't.
    ok = [[v <= ceiling for v in row] for row in grid]
    for i in range(len(thresholds)):
        for j in range(len(ratios)):
            if j + 1 < len(ratios) and ok[i][j] != ok[i][j + 1]:
                ax.plot([j + 0.5, j + 0.5], [i - 0.5, i + 0.5], color=TEXT, lw=2, zorder=4)
            if i + 1 < len(thresholds) and ok[i][j] != ok[i + 1][j]:
                ax.plot([j - 0.5, j + 0.5], [i + 0.5, i + 0.5], color=TEXT, lw=2, zorder=4)
    if used in tp:
        i, j = thresholds.index(used[0]), ratios.index(used[1])
        ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, fill=False, ec=TEXT, lw=2.5, zorder=5))

    ax.set_xticks(range(len(ratios)), [f"{q:g}" for q in ratios])
    ax.set_yticks(range(len(thresholds)), [f"{t:g}" for t in thresholds])
    ax.set_xlabel("ratio", color=TEXT_2)
    ax.set_ylabel("threshold (dB)", color=TEXT_2)
    ax.tick_params(colors=TEXT_2, length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    used_txt = f"used: {used[0]:g} dB / {used[1]:g}" if used else "compressor not used"
    ax.set_title(Path(name).stem, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=34)
    ax.text(0, 1.02, f"Music true peak (dBTP) after boost + compressor.  Ceiling {ceiling:+.1f} dBTP (dark line = edge of the cells within it).\n"
                     f"Boost {boost:+.1f} dB; peak without compression {boosted:+.1f}.  {used_txt} (outlined).",
            transform=ax.transAxes, fontsize=8, color=TEXT_2, va="bottom")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("true peak (dBTP)  -  blue: within ceiling, red: over", color=TEXT_2, fontsize=8)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    cb.outline.set_visible(False)
    cb.ax.axhline(ceiling, color=TEXT, lw=1)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid_csv", help="compression_grid.csv from prep_for_youtube.py")
    ap.add_argument("video", nargs="?", help="video file name (with or without .mp4); omit for all")
    ap.add_argument("-o", "--out", help="output folder (default: <csv folder>/grid_search_TP)")
    a = ap.parse_args()

    csv_path = Path(a.grid_csv)
    by_file = load(csv_path)
    if not by_file:
        sys.exit(f"No rows in {csv_path}")
    out_dir = Path(a.out) if a.out else csv_path.parent / "grid_search_TP"
    names = [match(a.video, list(by_file))] if a.video else sorted(by_file)
    for n in names:
        png = out_dir / f"{Path(n).stem}.png"
        plot(by_file[n], png)
        print(png)


if __name__ == "__main__":
    main()
