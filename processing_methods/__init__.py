"""Processing methods: each turns an original video into a processed one.

To add a method: write a class in this folder that subclasses Method and implements
process(src, dst) (returning what it did for that video), give it a `kind`, register it
in CLASSES below, and add an entry to methods.json.
"""
from __future__ import annotations

from processing_methods.automaster import AutoMaster
from processing_methods.base import Method
from processing_methods.boost_only import BoostOnly
from processing_methods.command import Command
from processing_methods.folder import Folder
from processing_methods.rules import Rules

CLASSES: dict[str, type[Method]] = {c.kind: c for c in (Rules, BoostOnly, Folder, Command, AutoMaster)}

COMMON = ("label", "description", "yardstick")


def from_config(name: str, cfg: dict) -> Method:
    """Build a method from its methods.json entry: {"class": ..., "label": ..., other options}."""
    kind = cfg.get("class")
    if kind not in CLASSES:
        raise ValueError(f"Method '{name}': unknown class {kind!r} (known: {', '.join(CLASSES)})")
    options = {k: v for k, v in cfg.items() if k != "class"}
    return CLASSES[kind](name=name, **options)
