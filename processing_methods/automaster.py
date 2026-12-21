"""AutoMaster: AutomasterBCCM by ebaenamar (Eduardo), github.com/ebaenamar/AutomasterBCCM: a preset learned from before/after pairs.

Gain to the model's target loudness -> 6-band EQ -> compressor -> true-peak limiter, the same
settings for every video (see the model file, e.g. models/boris.json in that repository).

Its code isn't part of this project: the method runs the `automaster master` command from a
local clone of the repository, in that clone's own Python environment (Python 3.11+ with
PyTorch). It produces a WAV, which is then put back into the original video, untouched.

In methods.json:
  "automaster": {"class": "automaster", "repo": "../ebaenamar/AutomasterBCCM"}
Options: repo (the clone; relative paths are from this project's folder), python (default:
the clone's .venv), editor ("boris") or model (a model JSON file), limiter (true),
ceiling (-1.0 dBTP), audio_bitrate ("320k").
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import timing
from processing_methods.base import Method, replace_audio

HERE = Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(in |out): *(-?[\d.]+|-?inf|nan) LUFS +(-?[\d.]+|-?inf|nan) dBTP")


def _path(p: str) -> Path:
    """Absolute path; relative ones are from this project's folder. Symlinks are kept as they
    are: a virtualenv's bin/python is a symlink, and following it would leave the virtualenv."""
    return Path(os.path.abspath(HERE / Path(p).expanduser()))


class AutoMaster(Method):
    kind = "automaster"

    def __init__(self, name: str = "automaster", label: str | None = "AutoMaster", description: str = "",
                 yardstick: bool = False, repo: str = "", python: str | None = None,
                 editor: str = "boris", model: str | None = None, limiter: bool = True,
                 ceiling: float = -1.0, audio_bitrate: str = "320k"):
        super().__init__(name, label, description, yardstick)
        if not repo:
            raise ValueError(f"Method '{name}': an automaster method needs \"repo\", the path of its clone")
        self.repo = _path(repo)
        self.python = _path(python) if python else self.repo / ".venv" / "bin" / "python"
        self.editor = editor
        self.model_file = _path(model) if model else self.repo / "models" / f"{editor}.json"
        self.limiter = limiter
        self.ceiling = ceiling
        self.audio_bitrate = audio_bitrate

    def available(self) -> str | None:
        if not self.repo.is_dir():
            return f"no clone of AutomasterBCCM at {self.repo}"
        if not self.python.exists():
            return f"no Python environment at {self.python} (see the README)"
        if not self.model_file.exists():
            return f"no model file at {self.model_file}"
        return None

    def model(self) -> dict:
        return json.loads(self.model_file.read_text(encoding="utf-8"))

    def settings(self) -> dict:
        commit = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        return {"repo": str(self.repo), "repo_commit": commit or None, "python": str(self.python),
                "model_file": str(self.model_file), "model": self.model(),
                "limiter": self.limiter, "ceiling": self.ceiling, "audio_bitrate": self.audio_bitrate}

    def process(self, src: Path, dst: Path) -> dict:
        problem = self.available()
        if problem:
            raise RuntimeError(f"{self.label}: {problem}")
        print(f"{src.name}: AutoMaster ({self.editor})", flush=True)
        with tempfile.TemporaryDirectory(prefix="automaster_") as tmp:
            wav = Path(tmp) / (src.stem + ".wav")
            cmd = [str(self.python), "-m", "automaster.cli", "master", str(src.resolve()),
                   "-o", str(wav), "--model", str(self.model_file), "--ceiling", str(self.ceiling)]
            if not self.limiter:
                cmd.append("--no-limiter")
            with timing.step("AutoMaster (its own analysis and processing)"):
                out = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError(f"automaster failed on {src.name}:\n{out.stderr.strip()[-2000:]}")
            with timing.step("export"):
                replace_audio(src, wav, dst, audio_bitrate=self.audio_bitrate)

        levels = {m.group(1).strip(): (float(m.group(2)), float(m.group(3)))
                  for m in map(LINE.match, out.stdout.splitlines()) if m}
        model = self.model()
        th = model.get("theta", {})
        eq = [th.get(k) for k in ("ls_gain_db", "b0_gain_db", "b1_gain_db", "b2_gain_db",
                                  "b3_gain_db", "hs_gain_db")]
        d = {}
        if "in" in levels:
            d["boost_dB"] = round(model["target_lufs"] - levels["in"][0], 1)
        d["target"] = f"{model['target_lufs']:.1f} LUFS"
        if "comp_threshold_db" in th:
            d["compressor"] = f"threshold {th['comp_threshold_db']:.1f} dB, ratio {th['comp_ratio']:.1f}"
        if all(v is not None for v in eq):
            d["EQ"] = "low shelf, 4 bands, high shelf: " + " / ".join(f"{v:+.1f}" for v in eq) + " dB"
        d["limiter"] = f"{self.ceiling:+.1f} dBTP" if self.limiter else "off"
        if "out" in levels:
            d["WAV out"] = f"{levels['out'][0]:.1f} LUFS, {levels['out'][1]:+.1f} dBTP (before AAC)"
        return d
