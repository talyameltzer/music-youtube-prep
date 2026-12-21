"""Yardstick for evaluations: boost to the target loudness and nothing else.

No compression, no applause handling, no peak control - so it shows what the boost alone
does, and what every other method changes beyond it. Video is copied untouched.
"""
from __future__ import annotations

from pathlib import Path

import timing
from audio import measure
from processing_methods.base import Method, export


class BoostOnly(Method):
    kind = "boost_only"

    def __init__(self, name: str = "boost_only", label: str | None = "Boost only", description: str = "",
                 yardstick: bool = True, target: float = -14.0, audio_bitrate: str = "320k"):
        super().__init__(name, label, description, yardstick)
        self.target = target
        self.audio_bitrate = audio_bitrate

    def settings(self) -> dict:
        return {"target": self.target, "audio_bitrate": self.audio_bitrate}

    def process(self, src: Path, dst: Path) -> dict:
        with timing.step("measure loudness"):
            boost = round(self.target - measure(src)["I"], 1)
        print(f"{src.name}: boost {boost:+.1f} dB", flush=True)
        with timing.step("export"):
            export(src, dst, f"volume={boost}dB", audio_bitrate=self.audio_bitrate)
        return {"boost_dB": boost}
