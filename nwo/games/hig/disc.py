"""Disc images of the High Impact Games titles, PS2 and PSP: which game a disc is, and its files by name."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct

from nwo.common import extended
from nwo.games.ps2.disc import IMAGE_SUFFIXES, SECTOR, Image

SIZE_MATTERS_PS2, SIZE_MATTERS_PSP, SECRET_AGENT_PSP = 'sm_ps2', 'sm_psp', 'sac_psp'
SECRET_AGENT_PS2 = 'sac_ps2'   # another engine's files, read by ``san_source``
# The boot executable (PS2) and the DISC_ID of PARAM.SFO (PSP). Only the American discs were checked.
SERIALS = {'SCUS_976.15': SIZE_MATTERS_PS2, 'SCUS_976.23': SECRET_AGENT_PS2, 'UCUS98633': SIZE_MATTERS_PSP,
           'UCUS98697': SECRET_AGENT_PSP}
TITLES = ((re.compile(r'secret agent clank', re.I), SECRET_AGENT_PSP), (re.compile(r'size matters|ratchetandclank5', re.I), SIZE_MATTERS_PSP))
_BOOT = re.compile(rb'BOOT2\s*=\s*cdrom0:\\([^;\r\n]+)')
MAX_DEPTH, MAX_DIRECTORY = 12, 0x100000


def walk(image):
    """{path: (offset, size)} of every file, with forward slashes; ValueError when it is no ISO 9660 image."""
    volume = image.read(16 * SECTOR, SECTOR)
    if volume[:6] != b'\x01CD001':
        raise ValueError('not an ISO 9660 disc image')
    files, seen = {}, set()

    def directory(sector, size, prefix, depth):
        if sector in seen or depth > MAX_DEPTH or size > MAX_DIRECTORY:
            raise ValueError('the disc\'s folders are not valid')
        seen.add(sector)
        data, at = image.read(sector * SECTOR, size), 0
        while at < len(data):
            length = data[at]
            if not length:   # records never cross a sector
                at = (at // SECTOR + 1) * SECTOR
                continue
            name = data[at + 33:at + 33 + data[at + 32]]
            start, count = struct.unpack_from('<I4xI', data, at + 2)
            if name not in (b'\0', b'\x01'):
                path = prefix + name.decode('latin-1').split(';')[0]
                if data[at + 25] & 2:
                    directory(start, count, path + '/', depth + 1)
                else:
                    files[path] = (start * SECTOR, count)
            at += length
    directory(*struct.unpack_from('<I4xI', volume, 156 + 2), '', 0)
    return files


def sfo(data):
    """{key: text} of a PARAM.SFO's text values."""
    if data[:4] != b'\0PSF':
        raise ValueError('not a PARAM.SFO')
    keys, values, count = struct.unpack_from('<3I', data, 8)
    out = {}
    for i in range(count):
        key, form, length, _room, value = struct.unpack_from('<2H3I', data, 20 + 16 * i)
        if form == 0x204:
            name = data[keys + key:].split(b'\0', 1)[0].decode('latin-1')
            out[name] = data[values + value:values + value + length].rstrip(b'\0').decode('utf-8', 'replace')
    return out


@dataclass(frozen=True)
class Identity:
    game: str
    serial: str


def identify(image):
    """Which of the titles a disc is, or None."""
    files = walk(image)
    if 'SYSTEM.CNF' in files:
        offset, size = files['SYSTEM.CNF']
        boot = _BOOT.search(image.read(offset, min(size, SECTOR)))
        serial = boot.group(1).decode('latin-1').strip() if boot else ''
        return Identity(SERIALS[serial], serial) if serial in SERIALS else None
    if 'PSP_GAME/PARAM.SFO' in files:
        offset, size = files['PSP_GAME/PARAM.SFO']
        info = sfo(image.read(offset, min(size, 0x10000)))
        serial = info.get('DISC_ID', '')
        game = SERIALS.get(serial) or next((g for pattern, g in TITLES if pattern.search(info.get('TITLE', ''))), None)
        return Identity(game, serial) if game else None
    return None


def identify_path(path):
    try:
        image = Image(path)
    except OSError:
        return None
    try:
        return identify(image)
    except (ValueError, struct.error, IndexError, OSError):
        return None
    finally:
        image.close()


def find_images(path):
    """[(image path, Identity)] of the titles' discs a picked path holds: the image itself, or those directly in a folder."""
    path = Path(path)
    if Path(extended(path)).is_file():
        candidates = [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    else:
        try:
            candidates = [path / name for name in sorted(e.name for e in os.scandir(extended(path)) if e.is_file())
                          if name.lower().endswith(IMAGE_SUFFIXES)]
        except OSError:
            return []
    found = [(c, identify_path(c)) for c in candidates]
    return [(c, identity) for c, identity in found if identity is not None]
