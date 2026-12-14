"""What every run records about itself: the command, the code version and the software used."""
from __future__ import annotations

import platform
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def command_line() -> str:
    """The command as run, with full paths, so it can be replayed from the working folder."""
    return shlex.join([sys.executable, sys.argv[0]] + sys.argv[1:])


def code_version() -> dict:
    git = ["git", "-C", str(HERE)]
    commit = _out(git + ["rev-parse", "HEAD"])
    return {
        "git_commit": commit or None,
        "git_branch": _out(git + ["branch", "--show-current"]) or None,
        "uncommitted_changes": bool(_out(git + ["status", "--porcelain"])) if commit else None,
    }


def software_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ffmpeg": _out(["ffmpeg", "-version"]).split("\n")[0] or None,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
    }
