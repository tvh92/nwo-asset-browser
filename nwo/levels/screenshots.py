"""File names of the level viewer's screenshots: "<Level Name> screen <n>.png", numbered on from the folder's own files."""
from __future__ import annotations

import os
from pathlib import Path
import re


def level_title(level):
    """A level path as a readable name: levels/novalis/novalis.level -> Novalis, levels/06_Nebula_G34 -> Nebula G34."""
    stem = re.sub(r"\.(level|zone)$", "", level.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1], flags=re.I)
    if stem.isdigit():
        return f"Level {stem}"
    stem = re.sub(r"^\d+_", "", stem)   # the PS2 discs' level numbers
    stem = re.sub(r'[<>:"/|?*\x00-\x1f]', "", stem)
    words = stem.replace("_", " ").split()
    return " ".join(w[0].upper() + w[1:] for w in words) or "Level"


def next_screenshot(folder, level):
    """The path of the level's next screenshot in ``folder``: one past the highest number there, so a deleted picture's
    number is not used again while a later one exists."""
    title = level_title(level)
    pattern = re.compile(re.escape(title) + r" screen (\d+)\.png", re.I)
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        names = []
    numbers = [int(match[1]) for match in map(pattern.fullmatch, names) if match]
    return Path(folder) / f"{title} screen {max(numbers, default=0) + 1}.png"
