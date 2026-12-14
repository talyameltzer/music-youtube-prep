"""Videos processed elsewhere (e.g. by hand in DaVinci Resolve), matched to the originals by
file name. Nothing is processed; the folder is used as it is."""
from __future__ import annotations

from pathlib import Path

from processing_methods.base import Method

HERE = Path(__file__).resolve().parent.parent


class Folder(Method):
    kind = "folder"

    def __init__(self, name: str, label: str | None = None, description: str = "",
                 yardstick: bool = False, folder: str = ""):
        super().__init__(name, label, description, yardstick)
        if not folder:
            raise ValueError(f"Method '{name}': a folder method needs \"folder\"")
        p = Path(folder).expanduser()
        self.folder = p if p.is_absolute() else HERE / p

    def available(self) -> str | None:
        return None if self.folder.is_dir() else f"no folder {self.folder}"

    def settings(self) -> dict:
        return {"folder": str(self.folder)}

    def output_dir(self, base: Path) -> Path:
        return self.folder

    def process(self, src: Path, dst: Path) -> dict:
        raise RuntimeError("A folder method doesn't process videos")

    def run(self, originals: list[Path], out_dir: Path, rerun: bool = False) -> dict[str, Path]:
        """Use the videos that are there; missing ones are simply absent for this method."""
        return {f.name: self.folder / f.name for f in originals if (self.folder / f.name).exists()}
