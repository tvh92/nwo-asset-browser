"""Where a PS3 Luna-engine game keeps its files: the title folder, PARAM.SFO and the per-level archives.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``ReLunacy.Engine/Games/GameLibraryScanner.cs`` and ``Loading/IO/FileManager.cs`` (the level file set).

The folder a user picks may be the title folder (``<dev_hdd0>/game/NPUA80965``, holding ``PARAM.SFO`` and ``USRDIR``),
its ``USRDIR``, or a disc copy's ``PS3_GAME`` (or the folder above it). ``USRDIR/packed/levels/<level>/`` holds the
level's archives; ``level_cached.psarc`` carries ``/built/levels/<level>/main.dat``, ``vertices.dat`` and ``textures.dat``,
and ``level_textures.psarc`` (when present) ``texstream.dat``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct

from nwo.common import extended


@dataclass(frozen=True)
class Title:
    root: Path              # the title folder (PARAM.SFO's folder), or USRDIR's parent when there is no PARAM.SFO
    usrdir: Path
    title: str = ''
    title_id: str = ''
    levels: tuple = field(default_factory=tuple)   # level folder names, sorted


def read_sfo(path):
    """{key: value} of a PARAM.SFO (strings decoded, integers as int)."""
    data = Path(extended(path)).read_bytes()
    if data[:4] != b'\0PSF':
        raise ValueError(f'{path} is not a PARAM.SFO file')
    key_table, data_table, count = struct.unpack_from('<III', data, 8)
    values = {}
    for row in range(count):
        key_offset, fmt, length, _maximum, data_offset = struct.unpack_from('<HHIII', data, 20 + 16 * row)
        end = data.index(b'\0', key_table + key_offset)
        key = data[key_table + key_offset:end].decode('ascii', 'replace')
        raw = data[data_table + data_offset:data_table + data_offset + length]
        if fmt == 0x0404:
            values[key] = struct.unpack('<I', raw[:4])[0]
        else:
            values[key] = raw.rstrip(b'\0').decode('utf-8', 'replace')
    return values


def _usrdir(folder):
    """(title folder, USRDIR) for a picked folder, or None."""
    folder = Path(folder).expanduser()
    candidates = [folder, folder / 'PS3_GAME']
    if folder.name.upper() == 'USRDIR':
        candidates.insert(0, folder.parent)
    for root in candidates:
        usrdir = root / 'USRDIR'
        if Path(extended(usrdir / 'packed' / 'levels')).is_dir():
            return root, usrdir
    return None


def level_names(usrdir):
    levels = Path(extended(Path(usrdir) / 'packed' / 'levels'))
    try:
        return tuple(sorted(p.name for p in levels.iterdir()
                            if p.is_dir() and (p / 'level_cached.psarc').is_file()))
    except OSError:
        return ()


def locate(folder):
    """The Title in a picked folder, or None when it holds no PS3 Luna-engine level archives."""
    found = _usrdir(folder)
    if found is None:
        return None
    root, usrdir = found
    levels = level_names(usrdir)
    if not levels:
        return None
    sfo = {}
    try:
        sfo = read_sfo(root / 'PARAM.SFO')
    except (OSError, ValueError, struct.error):
        pass
    title = str(sfo.get('TITLE', '')).replace('®', '').replace('™', '').strip()
    return Title(root=root, usrdir=usrdir, title=' '.join(title.split()), title_id=str(sfo.get('TITLE_ID', '')),
                 levels=levels)


def level_folder(usrdir, level):
    return Path(usrdir) / 'packed' / 'levels' / level
