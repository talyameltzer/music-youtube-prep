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
  With --limiter: a true-peak limiter last, 0.5 dB under the ceiling, turns down only
     the milliseconds around peaks still over it (listed in the report as moments to check).
     It is used only in short windows around those peaks; elsewhere the audio is untouched.
  5. Write an MP4 (video copied untouched) and report the before/after numbers
     (report.html to browse, plus CSV files).

Usage:
  python prep_for_youtube.py VIDEO_OR_FOLDER [...] [-o OUTPUT_DIR] [options]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from audio import collect
from processing_methods.rules import Rules, Settings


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
    ap.add_argument("--limiter", action="store_true",
                    help="add a true-peak limiter after the compressor, so no peak goes over the ceiling")
    ap.add_argument("--video", choices=["copy", "h264"], default="copy",
                    help="copy the video untouched (default, no quality loss) or re-encode to H.264")
    ap.add_argument("--dry-run", action="store_true", help="analyze and write the reports only; no videos")
    a = ap.parse_args()

    st = Settings(target=a.target, ceiling=a.ceiling, compress=a.compress,
                  comp_threshold=a.threshold, comp_ratio=a.ratio, fade=a.fade, limiter=a.limiter,
                  video=a.video)
    out_dir = Path(a.out)
    # Named as in methods.json, so run_info.json and timing.csv tell the two apart.
    name, label = ("rules_limiter", "Rules + limiter") if a.limiter else ("rules", "Rules")
    method = Rules(name, label, settings=st, dry_run=a.dry_run)
    method.run(collect(a.inputs), out_dir, rerun=True)
    print(f"Run info:    {out_dir / 'run_info.json'}")


if __name__ == "__main__":
    main()
