"""One level's files, opened from its archives on first use.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``ReLunacy.Engine/Loading/IO/FileManager.cs`` (``LoadFromPsarcFile``, ``LoadFixedFileSet``).

An old-engine level (Tools of Destruction, Quest for Booty) is recognised by its ``main.dat``. ``main.dat`` and
``vertices.dat`` are IGHW files read whole; ``textures.dat`` (RSX local memory: texels and some moby vertex buffers) and
``texstream.dat`` (the streamed top mips) are raw and read by range.
"""
from __future__ import annotations

import threading

from nwo.games.luna.ighw import Ighw
from nwo.games.luna.layout import level_folder
from nwo.games.luna.psarc import Psarc


class Level:
    def __init__(self, usrdir, name):
        self.name = name
        self.folder = level_folder(usrdir, name)
        self._archives = None
        self._files = {}
        self._lock = threading.Lock()

    @property
    def archives(self):
        with self._lock:
            if self._archives is None:
                paths = sorted(self.folder.glob('level_*.psarc'))
                archives = []
                try:
                    for path in paths:
                        archives.append(Psarc(path))
                except Exception:
                    for archive in archives:
                        archive.close()
                    raise
                self._archives = archives
            return self._archives

    def stat_key(self):
        """(name, size, mtime) of each archive: a level's files change only when these do."""
        rows = []
        for path in sorted(self.folder.glob('level_*.psarc')):
            stat = path.stat()
            rows.append((path.name, stat.st_size, int(stat.st_mtime)))
        return tuple(rows)

    def _find(self, name):
        for archive in self.archives:
            if archive.index(name) is not None:
                return archive
        return None

    def has(self, name):
        return self._find(name) is not None

    def size(self, name):
        archive = self._find(name)
        if archive is None:
            raise FileNotFoundError(f'{self.name}: {name} is in none of its archives')
        return archive.size(name)

    def read(self, name, start=0, length=None):
        archive = self._find(name)
        if archive is None:
            raise FileNotFoundError(f'{self.name}: {name} is in none of its archives')
        return archive.read(name, start, length)

    def ighw(self, name):
        with self._lock:
            file = self._files.get(name)
        if file is None:
            file = Ighw(self.read(name), f'{self.name}/{name}')
            with self._lock:
                file = self._files.setdefault(name, file)
        return file

    @property
    def main(self):
        return self.ighw('main.dat')

    @property
    def vertices(self):
        return self.ighw('vertices.dat')

    @property
    def old_engine(self):
        return self.has('main.dat')

    def release(self):
        """Drop the parsed files (main.dat and vertices.dat are tens of MB each); the archives stay open."""
        with self._lock:
            self._files.clear()

    def close(self):
        with self._lock:
            archives, self._archives = self._archives or [], None
            self._files.clear()
        for archive in archives:
            archive.close()
