"""Any external program that processes a list of videos into an output folder.

In methods.json: "command": ["{python}", "some_tool.py", "{inputs}", "-o", "{output}"]
  {python}  this Python      {inputs}  the original videos      {output}  the output folder
The program runs from the project folder. What it did per video isn't known to the
evaluation, unless it writes its own details.json ({file name: {...}}) in the output folder.
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import timing
from processing_methods.base import Method

HERE = Path(__file__).resolve().parent.parent


class Command(Method):
    kind = "command"

    def __init__(self, name: str, label: str | None = None, description: str = "",
                 yardstick: bool = False, command: list[str] | None = None):
        super().__init__(name, label, description, yardstick)
        if not command:
            raise ValueError(f"Method '{name}': a command method needs \"command\"")
        self.command = command

    def settings(self) -> dict:
        return {"command": self.command}

    def process(self, src: Path, dst: Path) -> dict:
        self._call([src], dst.parent)
        return {}

    def run(self, originals: list[Path], out_dir: Path, rerun: bool = False) -> dict[str, Path]:
        """One call for all the videos to do (the program handles the list itself)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = originals if rerun else [f for f in originals if not (out_dir / f.name).exists()]
        if todo:
            started, t0 = datetime.now().astimezone(), time.time()
            info = out_dir / "run_info.json"
            before = info.stat().st_mtime_ns if info.exists() else None
            self._call(todo, out_dir)
            timing.batch(self.name, todo, out_dir, time.time() - t0)   # one call: one total
            # Keep the program's own run_info.json if it wrote one in this run;
            # otherwise record this run (replacing any left from an earlier run).
            after = info.stat().st_mtime_ns if info.exists() else None
            if after is None or after == before:
                self.write_run_info(out_dir, todo, started, time.time() - t0)
        return {f.name: out_dir / f.name for f in originals if (out_dir / f.name).exists()}

    def _call(self, videos: list[Path], out_dir: Path) -> None:
        cmd = []
        for part in self.command:
            if part == "{inputs}":
                cmd += [str(f.resolve()) for f in videos]
            else:
                cmd.append(part.replace("{python}", sys.executable).replace("{output}", str(out_dir.resolve())))
        subprocess.run(cmd, cwd=HERE, check=True)
