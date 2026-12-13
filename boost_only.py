#!/usr/bin/env python3
"""Yardstick for evaluations: boost each video to the target loudness and nothing else.

No compression, no applause handling, no peak control - so it shows what the boost alone
does, and what every other method changes beyond it. Video is copied untouched.

Usage:  python boost_only.py VIDEO_OR_FOLDER [...] -o OUTPUT_DIR [--target -14]
"""
import argparse
import subprocess
from pathlib import Path

from prep_for_youtube import collect, measure


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--target", type=float, default=-14.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in collect(a.inputs):
        boost = round(a.target - measure(f)["I"], 1)
        print(f"{f.name}: boost {boost:+.1f} dB", flush=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(f), "-map", "0:v:0", "-map", "0:a:0",
                        "-c:v", "copy", "-af", f"volume={boost}dB", "-c:a", "aac", "-b:a", "320k",
                        "-ar", "48000", "-movflags", "+faststart", str(out / f.name)], check=True)


if __name__ == "__main__":
    main()
