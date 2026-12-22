"""The app's disk cache (``nwo.games.base.CACHE_ROOT``, ``.cache``): its size, its size limit and clearing it (Options…).

Everything under it is rebuilt on demand: shader translations, decoded textures, thumbnails, archive indexes and level
data. Settings live elsewhere (%APPDATA%) and are never touched. Clearing renames each entry aside first, so a reader that
opens it next sees nothing rather than a half-deleted folder, then deletes it; an entry another process holds open stays
and is reported.

The limit (``trim_cache``) covers the whole folder. Many entries are named by a hash of the code that made them, so a new
version leaves the old ones behind; the least recently used go first. Only entries whose reader makes a missing one again
are removed (``TRIMMED``); the archive indexes, thumbnails and extracted assets stay, and count towards the size.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import time
import uuid

from nwo.games.base import CACHE_ROOT

TRASH_PREFIX = '.clearing-'
# Folders of the cache, or of one game's folder in it, whose files are all remade on a miss.
TRIMMED = frozenset({'level_geometry', 'lightgrid', 'environment', 'probe_faces', 'gl_programs', 'native_translation',
                     'texture_preview', 'blender_images', 'level_effects'})
TRIMMED_INDEXES = ('links_', 'layout_')   # shared_index: one 20 to 60 MB file per version of the code or archive
LIMITS = {'5 GB': 5 << 30, '10 GB': 10 << 30, '20 GB': 20 << 30, '50 GB': 50 << 30, 'No limit': 0}
DEFAULT_LIMIT = '10 GB'
TRIM_TO = 0.9            # share of the limit left after a trim, so the next few files do not start another
MINIMUM_AGE = 3600       # seconds: a file this new may still be in use by the session that wrote it


def _files(folder, parts=()):
    """(path, parts below the root, size, time last used) of every file; unreadable entries are skipped."""
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                yield from _files(entry.path, (*parts, entry.name))
            else:
                stat = entry.stat(follow_symlinks=False)
                yield entry.path, (*parts, entry.name), stat.st_size, stat.st_mtime
        except OSError:
            continue


def cache_usage(root: Path = CACHE_ROOT) -> tuple[int, int]:
    """(bytes, files) under ``root``; (0, 0) when it does not exist. Unreadable entries are skipped."""
    sizes = [size for _path, _parts, size, _used in _files(root)]
    return sum(sizes), len(sizes)


def _trimmable(parts) -> bool:
    if parts[0].startswith(TRASH_PREFIX):   # left by a Clear cache that could not delete it
        return True
    if parts[0] == 'shared_index':
        return len(parts) == 2 and parts[1].startswith(TRIMMED_INDEXES)
    return any(part in TRIMMED for part in parts[:-1][:2])


def trim_cache(limit: int, root: Path = CACHE_ROOT, now: float | None = None) -> dict:
    """Remove the least recently used remakeable files once the cache exceeds ``limit`` bytes (0: no limit), down to
    TRIM_TO of it. Returns {'bytes', 'files', 'total'}: what was removed, and the size left. A file another process holds
    open stays."""
    now = time.time() if now is None else now
    total, candidates = 0, []
    for path, parts, size, used in _files(root):
        total += size
        if now - used >= MINIMUM_AGE and _trimmable(parts):
            candidates.append((used, size, path))
    removed = count = 0
    if limit and total > limit:
        for _used, size, path in sorted(candidates):
            if total - removed <= limit * TRIM_TO:
                break
            try:
                os.unlink(path)
            except OSError:
                continue
            removed += size
            count += 1
    return dict(bytes=removed, files=count, total=total - removed)


def clear_cache(root: Path = CACHE_ROOT) -> dict:
    """Delete everything under ``root`` (the folder itself stays). Returns {'bytes', 'files', 'left'}: what was removed
    and the entries that could not be (held open by another process, for example); those are tried again next time."""
    root = Path(root)
    if not root.is_dir():
        return dict(bytes=0, files=0, left=[])
    before = cache_usage(root)
    left = []
    for entry in list(root.iterdir()):
        target = entry
        if not entry.name.startswith(TRASH_PREFIX):
            target = root / f'{TRASH_PREFIX}{uuid.uuid4().hex}'
            try:
                entry.rename(target)
            except OSError:
                target = entry   # in use: delete in place, as far as it goes
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError:
            left.append(entry.name)
    after = cache_usage(root)
    return dict(bytes=before[0] - after[0], files=before[1] - after[1], left=sorted(left))


def size_text(size: int) -> str:
    """``size`` bytes for a label: 0 B, 812 KB, 3.4 GB."""
    value = float(size)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if value < 1024 or unit == 'GB':
            return f'{value:.0f} {unit}' if unit in ('B', 'KB') else f'{value:.1f} {unit}'
        value /= 1024
    return f'{value:.1f} TB'
