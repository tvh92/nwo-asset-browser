"""The level viewer's screenshots: "<Level Name> screen <n>.png", 4K, lossless and below ``SIZE_LIMIT``, numbered on from the
folder's own files."""
from __future__ import annotations

import io
import os
from pathlib import Path
import re

SIZE = (3840, 2160)
SIZE_LIMIT = 10_000_000   # bytes; a file must stay below it


def level_title(level):
    """A level path as a readable name: levels/novalis/novalis.level -> Novalis, levels/06_Nebula_G34 -> Nebula G34."""
    stem = re.sub(r"\.(level|zone)$", "", level.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1], flags=re.I)
    if stem.isdigit():
        return f"Level {stem}"
    stem = re.sub(r"^\d+_", "", stem)   # the PS2 discs' level numbers
    stem = re.sub(r'[<>:"/|?*\x00-\x1f]', "", stem)
    words = stem.replace("_", " ").split()
    return " ".join(w[0].upper() + w[1:] for w in words) or "Level"


def next_screenshot(folder, level, pending=()):
    """The path of the level's next screenshot in ``folder``: one past the highest number there or among ``pending`` (the
    paths still being written), so a deleted picture's number is not used again while a later one exists."""
    title = level_title(level)
    pattern = re.compile(re.escape(title) + r" screen (\d+)\.(?:png|webp)", re.I)
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        names = []
    names += [path.name for path in pending if path.parent == Path(folder)]
    numbers = [int(match[1]) for match in map(pattern.fullmatch, names) if match]
    return Path(folder) / f"{title} screen {max(numbers, default=0) + 1}.png"


def encode(image, limit=SIZE_LIMIT):
    """(file bytes, suffix, size) of a Pillow image below ``limit`` bytes: a PNG; where that is too large a lossless WebP
    (the same pixels, about a quarter smaller); only where that is too large as well, a smaller lossless WebP."""
    def packed(picture, kind, **options):
        out = io.BytesIO()
        picture.save(out, kind, **options)
        return out.getvalue()
    data = packed(image, "PNG", compress_level=6)
    if len(data) < 1.1 * limit:   # the highest level is several times slower and saves up to about a tenth
        data = min(data, packed(image, "PNG", compress_level=9), key=len)
    if len(data) < limit:
        return data, ".png", image.size
    webp = dict(lossless=True, quality=50, method=6)   # quality is the effort here; 100 takes over ten times as long for 2 %
    data = packed(image, "WEBP", **webp)
    if len(data) < limit:
        return data, ".webp", image.size
    from PIL import Image
    picture = image
    while len(data) >= limit and min(picture.size) > 1:
        scale = min(0.97, 0.97 * (limit / len(data)) ** 0.5)
        picture = image.resize([max(1, int(n * scale)) for n in picture.size], Image.Resampling.LANCZOS)
        data = packed(picture, "WEBP", **webp)
    return data, ".webp", picture.size


def save(pixels, size, path, limit=SIZE_LIMIT):
    """Write RGB ``pixels`` (bottom row first) as ``path``, with the suffix ``encode`` chose; (path, bytes, picture size)."""
    from PIL import Image
    image = Image.frombytes("RGB", size, pixels).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    data, suffix, size = encode(image, limit)
    path = Path(path).with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as handle:   # never over an existing file
        handle.write(data)
    return path, len(data), size
