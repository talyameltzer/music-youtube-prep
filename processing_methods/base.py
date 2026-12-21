"""The base class every processing method implements.

A method turns an original video into a processed one (`process`), and says what it did
for that video (settings, decisions, notes) so reports and the evaluation can show it.
The base class does the rest the same way for every method: skipping videos already done,
saving what was done (details.json), how the run was made (run_info.json) and how long
each step took (timing.csv; a method marks its steps with `with timing.step(name):`).
"""
from __future__ import annotations

import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import run_info
import timing


class Method(ABC):
    kind = ""                      # the "class" name used in methods.json

    def __init__(self, name: str, label: str | None = None, description: str = "",
                 yardstick: bool = False):
        self.name = name
        self.label = label or name
        self.description = description
        self.yardstick = yardstick       # a reference for comparison, never ranked "best"

    # ------------------------------------------------------------ to implement

    @abstractmethod
    def process(self, src: Path, dst: Path) -> dict:
        """Make the processed video `dst` from the original `src`.

        Returns what was done for this video (JSON-friendly): settings chosen, decisions, notes.
        """

    def available(self) -> str | None:
        """None if the method can run here; otherwise what's missing (e.g. an external tool)."""
        return None

    def settings(self) -> dict:
        """The method's settings, recorded in run_info.json."""
        return {}

    def finish(self, out_dir: Path, done: dict[str, dict]) -> None:
        """Called once after a run that processed videos, e.g. to write reports.
        `done` maps each processed file name to what `process` returned."""

    # ------------------------------------------------------------ shared

    def output_dir(self, base: Path) -> Path:
        """Where this method's videos go when it runs inside an evaluation folder."""
        return base / f"{self.name}_output"

    def run(self, originals: list[Path], out_dir: Path, rerun: bool = False) -> dict[str, Path]:
        """Process the originals that aren't done yet (all of them with rerun=True).

        Returns {file name: processed video} for every original that has a processed version."""
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = originals if rerun else [f for f in originals if not (out_dir / f.name).exists()]
        if todo:
            started, t0 = datetime.now().astimezone(), time.time()
            details = self.load_details(out_dir)
            done = {}
            for f in todo:
                with timing.video(self.name, f, out_dir):     # timing.csv: each step's time
                    done[f.name] = _jsonable(self.process(f, out_dir / f.name))
                # Saved after every video, so a later failure doesn't lose what's already done.
                details[f.name] = done[f.name]
                self.save_details(out_dir, details)
            self.write_run_info(out_dir, todo, started, time.time() - t0)
            self.finish(out_dir, done)
        return {f.name: out_dir / f.name for f in originals if (out_dir / f.name).exists()}

    def load_details(self, out_dir: Path) -> dict:
        path = out_dir / "details.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {}

    def save_details(self, out_dir: Path, details: dict) -> None:
        path = out_dir / "details.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)                       # never leaves a half-written file

    def info(self) -> dict:
        return {"name": self.name, "label": self.label, "class": self.kind,
                "description": self.description, "yardstick": self.yardstick}

    def write_run_info(self, out_dir: Path, videos: list[Path], started: datetime, seconds: float) -> Path:
        """run_info.json: what was run, how, on what, and with which code - to know or reproduce a run."""
        info = {
            "method": self.name,
            "label": self.label,
            "class": self.kind,
            "command": run_info.command_line(),        # replay from working_dir
            "working_dir": str(Path.cwd()),
            "inputs": [str(f.resolve()) for f in videos],
            "output_dir": str(out_dir.resolve()),
            "started": started.isoformat(timespec="seconds"),
            "duration_s": round(seconds, 1),
            "videos": [f.name for f in videos],
            "settings": _jsonable(self.settings()),
            "code": run_info.code_version(),
            "versions": run_info.software_versions(),
        }
        path = out_dir / "run_info.json"
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


# ---------------------------------------------------------------- helpers for methods

def video_codec(video: str = "copy") -> list[str]:
    """ffmpeg options for the picture: copied untouched, or re-encoded to H.264."""
    return (["-c:v", "copy"] if video == "copy" else
            ["-c:v", "libx264", "-preset", "medium", "-b:v", "10M", "-maxrate", "12M",
             "-bufsize", "20M", "-pix_fmt", "yuv420p"])


def export(src: Path, dst: Path, audio_filter: str, audio_bitrate: str = "320k", video: str = "copy") -> None:
    """Write dst: the original's picture (copied untouched by default) with the audio run
    through an ffmpeg filter and encoded to AAC."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-map", "0:v:0", "-map", "0:a:0", *video_codec(video),
                    "-af", audio_filter, "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000",
                    "-movflags", "+faststart", str(dst)], check=True)


def replace_audio(src: Path, audio: Path, dst: Path, audio_bitrate: str = "320k") -> None:
    """Write dst: the original's picture copied untouched, with a separately processed audio
    file (e.g. a WAV from an external tool) as its sound, encoded to AAC."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-i", str(audio),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000",
                    "-movflags", "+faststart", str(dst)], check=True)


def _jsonable(x):
    if is_dataclass(x):
        x = asdict(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and x != x:
        return None
    return x
