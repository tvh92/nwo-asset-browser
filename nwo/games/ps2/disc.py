"""PS2 disc images of the four Ratchet & Clank games: the ISO file system, which game a disc is, and its tables of contents.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/iso/table_of_contents.cpp/.h`` and ``src/iso/wad_identifier.cpp``, with the level tables' order as described by
OpenRAC (https://github.com/OpenRAC/OpenRAC, ``extractor/`` MIT, Copyright (c) 2026 Krystof "Lynder063" Malinda).

The discs name a handful of files; everything else is addressed by absolute 2048-byte sectors. Ratchet & Clank keeps its
table at sector 1500: a 0x2960-byte header whose last 19 (sector, size) pairs point at the level headers (0x2434 bytes,
absolute sectors). The three later games keep theirs at sector 1001: global WAD headers, each starting with its size and
its file's sector, then per level three (sector, sectors) pairs that point at headers inside the table. A header's kind is
told by its size, and its ranges are relative to its file's sector.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import struct
import threading

from nwo.common import extended

SECTOR = 2048
TOC1_SECTOR, TOC1_SIZE, TOC1_LEVELS, LEVEL1_SIZE = 1500, 0x2960, 0x28C8, 0x2434
TOC_SECTOR, TOC_LIMIT, MAX_LEVELS = 1001, 0x200000, 100
IMAGE_SUFFIXES = ('.iso', '.bin', '.img')

# Boot executables per game (SYSTEM.CNF). Regions the reader was not checked on read through the same tables.
SERIALS = {
    'SCUS_971.99': 'rac1', 'SCES_509.16': 'rac1', 'SCPS_150.37': 'rac1', 'SCKA_200.35': 'rac1',
    'SCUS_972.68': 'rac2', 'SCES_516.07': 'rac2', 'SCPS_150.56': 'rac2', 'SCKA_200.10': 'rac2', 'SCUS_973.22': 'rac2',
    'SCUS_973.53': 'rac3', 'SCES_524.56': 'rac3', 'SCPS_150.84': 'rac3', 'SCKA_200.37': 'rac3',
    'SCUS_974.65': 'rac4', 'SCES_532.85': 'rac4', 'SCPS_150.99': 'rac4', 'SCKA_200.60': 'rac4',
}
VOLUMES = {'RATCHETANDCLANK': 'rac1', 'RATCHETANDCLANK2': 'rac2', 'RATCHETANDCLANK3': 'rac3', 'RATCHETDEADLOCKED': 'rac4'}
_BOOT = re.compile(rb'BOOT2\s*=\s*cdrom0:\\([^;\r\n]+)')

# Header kinds of the later games' tables, by size.
LEVEL, AUDIO, SCENE = 'level', 'audio', 'scene'
HEADER_KINDS = {0x60: LEVEL, 0xC68: LEVEL, 0x1018: AUDIO, 0x1818: AUDIO, 0x2A0: AUDIO, 0x1000: AUDIO,
                0x137C: SCENE, 0x26F0: SCENE, 0x2420: SCENE}


class Image:
    """Bounded, thread-safe reads of a disc image (one handle; seek and read under a lock)."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = open(extended(self.path), 'rb')
        self.size = os.fstat(self._file.fileno()).st_size
        self._lock = threading.Lock()

    def read(self, offset, size):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError(f'range 0x{offset:X}+0x{size:X} lies outside the disc image')
        with self._lock:
            self._file.seek(offset)
            data = self._file.read(size)
        if len(data) != size:
            raise ValueError('short read from the disc image')
        return data

    def sectors(self, sector, count):
        return self.read(sector * SECTOR, count * SECTOR)

    def close(self):
        self._file.close()


def root_files(image):
    """{name: (sector, size)} of the root directory, and the volume name; ValueError when it is no ISO 9660 image."""
    volume = image.read(16 * SECTOR, SECTOR)
    if volume[:6] != b'\x01CD001':
        raise ValueError('not an ISO 9660 disc image')
    sector, size = struct.unpack_from('<I4xI', volume, 156 + 2)
    directory = image.read(sector * SECTOR, min(size, 64 * SECTOR))
    files, at = {}, 0
    while at < len(directory):
        length = directory[at]
        if not length:   # records never cross a sector
            at = (at // SECTOR + 1) * SECTOR
            continue
        name = directory[at + 33:at + 33 + directory[at + 32]]
        if not directory[at + 25] & 2:
            files[name.decode('latin-1').split(';')[0]] = struct.unpack_from('<I4xI', directory, at + 2)
        at += length
    return files, volume[40:72].decode('latin-1').strip()


@dataclass(frozen=True)
class Identity:
    game: str      # rac1 ... rac4
    serial: str    # the boot executable, 'SCUS_971.99'
    volume: str


def identify(image):
    """Which of the four games a disc is, by the executable SYSTEM.CNF boots, else by its volume name; None for others."""
    files, volume = root_files(image)
    serial = ''
    if 'SYSTEM.CNF' in files:
        sector, size = files['SYSTEM.CNF']
        boot = _BOOT.search(image.read(sector * SECTOR, min(size, SECTOR)))
        serial = boot.group(1).decode('latin-1').strip() if boot else ''
    game = SERIALS.get(serial) or VOLUMES.get(volume.upper())
    return Identity(game, serial, volume) if game else None


def identify_path(path):
    """``identify`` of a file; None when it is no readable disc image of one of the games."""
    try:
        image = Image(path)
    except OSError:
        return None
    try:
        return identify(image)
    except (ValueError, struct.error, OSError):
        return None
    finally:
        image.close()


def find_images(path):
    """[(image path, Identity)] of the games' discs a picked path holds: the image itself, or the images directly in a
    picked folder."""
    path = Path(path)
    if Path(extended(path)).is_file():
        candidates = [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    else:
        try:
            names = sorted(e.name for e in os.scandir(extended(path)) if e.is_file())
        except OSError:
            return []
        candidates = [path / n for n in names if n.lower().endswith(IMAGE_SUFFIXES)]
    found = [(c, identify_path(c)) for c in candidates]
    return [(c, identity) for c, identity in found if identity is not None]


@dataclass(frozen=True)
class LevelEntry:
    """One level of a disc: its number (the level header's own), and absolute (sector, sectors) ranges."""
    number: int
    ranges: dict
    header: bytes
    base: int = 0         # the level file's first sector
    scene: tuple = ()     # (header, first sector, sectors) of its scene file
    missions: tuple = ()  # Deadlocked: (mission number, sector, sectors) of the mission data
    chunks: tuple = ()    # (chunk number, sector, sectors) of the terrain and collision a large level streams


class Disc:
    """An opened disc of one of the four games: its image, its table of contents and its levels."""

    def __init__(self, path):
        self.image = Image(path)
        try:
            identity = identify(self.image)
            if identity is None:
                raise ValueError(f'{path} is not a PS2 Ratchet & Clank disc')
            self.identity, self.game = identity, identity.game
            self.toc, self.tables = b'', []   # tables: the later games' global WAD headers, in order
            self.levels = self._levels1() if self.game == 'rac1' else self._levels234()
        except BaseException:
            self.image.close()
            raise

    def close(self):
        self.image.close()

    # -- Ratchet & Clank ---------------------------------------------------------------------------

    def _levels1(self):
        toc = self.toc = self.image.read(TOC1_SECTOR * SECTOR, TOC1_SIZE)
        if struct.unpack_from('<II', toc) != (1, TOC1_SIZE):
            raise ValueError('unexpected Ratchet & Clank table of contents')
        levels = []
        for at in range(TOC1_LEVELS, TOC1_SIZE, 8):
            sector = struct.unpack_from('<I', toc, at)[0]
            if not sector:
                continue
            header = self.image.read(sector * SECTOR, LEVEL1_SIZE)
            number, size = struct.unpack_from('<ii', header)
            if size != LEVEL1_SIZE:
                raise ValueError(f'unexpected level header at sector {sector}')
            data, ntsc, _pal, occlusion = (struct.unpack_from('<II', header, 8 + 8 * i) for i in range(4))
            levels.append(LevelEntry(number, dict(data=data, gameplay=ntsc, occlusion=occlusion), header))
        return levels

    # -- the later games ---------------------------------------------------------------------------

    def _header(self, sector):
        at = (sector - TOC_SECTOR) * SECTOR
        if sector <= TOC_SECTOR or at + 8 > len(self.toc):
            return None
        size = struct.unpack_from('<i', self.toc, at)[0]
        return self.toc[at:at + size] if size in HEADER_KINDS and at + size <= len(self.toc) else None

    def _levels234(self):
        start = TOC_SECTOR * SECTOR
        self.toc = self.image.read(start, min(TOC_LIMIT, self.image.size - start))
        at = 0
        while True:   # the global headers, up to the first row that points at level headers
            if at + 24 > len(self.toc):
                raise ValueError('no level table in the table of contents')
            row = struct.unpack_from('<6i', self.toc, at)
            if (self._header(row[0]) is not None and self._header(row[2]) is not None
                    and (not row[4] or self._header(row[4]) is not None)):
                break
            size = row[0]
            if not size:   # zeros pad Up Your Arsenal's last global header
                at += 4
                continue
            if not 8 <= size <= 0x10000 or size % 4:
                raise ValueError('no level table in the table of contents')
            self.tables.append(self.toc[at:at + size])
            at += size
        levels, first = [], len(self.toc)
        for slot in range(MAX_LEVELS):
            row_at = at + slot * 24
            if row_at + 24 > first:
                break
            row = struct.unpack_from('<6i', self.toc, row_at)
            parts = {}
            for sector, count in zip(row[::2], row[1::2]):
                if not sector:
                    continue
                header = self._header(sector)
                if header is None:
                    raise ValueError(f'level slot {slot} points at an unknown header (sector {sector})')
                first = min(first, (sector - TOC_SECTOR) * SECTOR)
                parts[HEADER_KINDS[len(header)]] = (header, struct.unpack_from('<i', header, 4)[0], count)
            if LEVEL in parts:
                levels.append(self._level234(parts))
        return levels

    @staticmethod
    def _level234(parts):
        header, base, _count = parts[LEVEL]
        number = struct.unpack_from('<i', header, 8)[0]
        fields = (dict(data=0x10, gameplay=0x20, occlusion=0x28) if len(header) == 0x60
                  else dict(data=0x18, gameplay=0x58))
        ranges = {}
        for name, at in fields.items():
            sector, count = struct.unpack_from('<ii', header, at)
            if count > 0:
                ranges[name] = (base + sector, count)
        if 'data' not in ranges:
            raise ValueError(f'level {number} has no level data')
        missions = []
        if len(header) == 0xC68:
            for i in range(128):
                sector, count = struct.unpack_from('<ii', header, 0x460 + i * 8)
                if count > 0:
                    missions.append((i, base + sector, count))
        rows = struct.unpack_from('<6i', header, 0x30 if len(header) == 0x60 else 0x28)
        chunks = [(i, base + rows[i * 2], rows[i * 2 + 1]) for i in range(3) if rows[i * 2 + 1] > 0]
        return LevelEntry(number, ranges, header, base, parts.get(SCENE, ()), tuple(missions), tuple(chunks))

    def ranges(self, table, at, count, words=2):
        """The ``count`` rows of (sector, sectors, ...) pairs at ``at`` of a global table, sectors made absolute."""
        base = struct.unpack_from('<i', table, 4)[0]
        rows = [struct.unpack_from(f'<{words}i', table, at + i * words * 4) for i in range(count)]
        return [tuple(v + base if k % 2 == 0 else v for k, v in enumerate(row)) for row in rows]

    def level(self, number):
        for entry in self.levels:
            if entry.number == number:
                return entry
        raise KeyError(f'the disc has no level {number}')
