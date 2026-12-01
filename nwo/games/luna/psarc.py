"""PSARC archives (PlayStation archive), read in place with block-level random access.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``ReLunacy.Engine/Loading/IO/PsarcRanges.cs``.

Layout (big-endian): a 32-byte header ``PSAR``, u16 major, u16 minor, 4-byte compression name, u32 toc length (header
included), u32 toc entry size, u32 entry count, u32 block size, u32 flags (bit 0: paths are case-insensitive). Each toc
entry is a 16-byte MD5 of the path, u32 first block, u40 uncompressed size and u40 file offset. The block-size table
follows the entries: 2, 3 or 4 bytes per block (as the block size needs), each the stored size of one block; 0 stores a
full block raw, and a block stored at its own uncompressed size is raw too. Entry 0 is the manifest: the other entries'
paths, newline separated, in entry order.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import struct
import threading
import zlib

from nwo.common import extended

HEADER = struct.Struct('>4sHH4sIIIII')
MAGIC = b'PSAR'


class PsarcError(ValueError):
    pass


def _table_width(block_size):
    return 2 if block_size <= 0x10000 else 3 if block_size <= 0x1000000 else 4


class Psarc:
    """One archive. ``names`` lists its paths; ``read(name, start, length)`` returns bytes of one file."""

    CACHE_BLOCKS = 64   # decompressed blocks kept per archive (64 KiB blocks: 4 MiB)

    def __init__(self, path):
        self.path = Path(path)
        self._file = open(extended(self.path), 'rb')
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        try:
            self._read_toc()
        except Exception:
            self._file.close()
            raise

    def _read_toc(self):
        head = self._file.read(HEADER.size)
        if len(head) < HEADER.size:
            raise PsarcError(f'{self.path.name}: too short for a PSARC header')
        magic, major, minor, compression, toc_length, entry_size, count, block_size, flags = HEADER.unpack(head)
        if magic != MAGIC:
            raise PsarcError(f'{self.path.name}: not a PSARC archive')
        self.version, self.compression, self.block_size, self.flags = (major, minor), compression, block_size, flags
        if compression not in (b'zlib', b'\0\0\0\0'):
            raise PsarcError(f'{self.path.name}: {compression.decode("ascii", "replace")} compression is not supported yet')
        if entry_size < 30 or not count or block_size <= 0 or toc_length < HEADER.size + count * entry_size:
            raise PsarcError(f'{self.path.name}: invalid PSARC table of contents')
        toc = self._file.read(toc_length - HEADER.size)
        self.entries = []
        for index in range(count):
            at = index * entry_size
            first_block = struct.unpack_from('>I', toc, at + 16)[0]
            size = int.from_bytes(toc[at + 20:at + 25], 'big')
            offset = int.from_bytes(toc[at + 25:at + 30], 'big')
            self.entries.append((first_block, size, offset))
        width = _table_width(block_size)
        table = toc[count * entry_size:]
        self.block_sizes = [int.from_bytes(table[i:i + width], 'big') for i in range(0, len(table) - width + 1, width)]
        manifest = self._read_entry(0, 0, self.entries[0][1])
        names = manifest.decode('utf-8', 'replace').split('\n')
        if names and names[-1] == '':
            names.pop()
        if len(names) != count - 1:
            raise PsarcError(f'{self.path.name}: manifest lists {len(names)} paths for {count - 1} entries')
        self.names = names
        fold = self.case_insensitive
        self._by_name = {(n.lower() if fold else n): i + 1 for i, n in enumerate(names)}

    @property
    def case_insensitive(self):
        return bool(self.flags & 1)

    def index(self, name):
        """Entry index of a path, or None. A name without a leading folder also matches a path ending in /name."""
        key = name.lower() if self.case_insensitive else name
        found = self._by_name.get(key)
        if found is None and '/' not in name.strip('/'):
            tail = '/' + key
            hits = [i for n, i in self._by_name.items() if n.endswith(tail)]
            found = hits[0] if len(hits) == 1 else None
        return found

    def size(self, name):
        index = self.index(name)
        if index is None:
            raise KeyError(name)
        return self.entries[index][1]

    def read(self, name, start=0, length=None):
        index = self.index(name)
        if index is None:
            raise KeyError(f'{name} is not in {self.path.name}')
        size = self.entries[index][1]
        if length is None:
            length = size - start
        if start < 0 or length < 0 or start + length > size:
            raise PsarcError(f'{name}: read [{start}, {start + length}) outside its {size} bytes')
        return self._read_entry(index, start, length)

    def _block(self, index, block, raw_size, file_offset):
        key = (index, block)
        with self._lock:
            data = self._cache.get(key)
            if data is not None:
                self._cache.move_to_end(key)
                return data
            first_block = self.entries[index][0]
            stored = self.block_sizes[first_block + block]
            stored = self.block_size if stored == 0 else stored
            self._file.seek(file_offset)
            data = self._file.read(stored)
        if len(data) != stored:
            raise PsarcError(f'{self.path.name}: block {first_block + block} runs past the end of the archive')
        if stored != raw_size:
            try:
                data = zlib.decompress(data)
            except zlib.error as error:
                raise PsarcError(f'{self.path.name}: block {first_block + block} does not inflate ({error})') from None
            if len(data) != raw_size:
                raise PsarcError(f'{self.path.name}: block {first_block + block} inflates to {len(data)} bytes, '
                                 f'expected {raw_size}')
        with self._lock:
            self._cache[key] = data
            while len(self._cache) > self.CACHE_BLOCKS:
                self._cache.popitem(last=False)
        return data

    def _read_entry(self, index, start, length):
        first_block, size, offset = self.entries[index]
        if not length:
            return b''
        bs = self.block_size
        first, last = start // bs, (start + length - 1) // bs
        # File offsets of the blocks before ``first``: the stored sizes add up from the entry's offset.
        cursor = offset
        for block in range(first):
            stored = self.block_sizes[first_block + block]
            cursor += bs if stored == 0 else stored
        parts = []
        for block in range(first, last + 1):
            raw_size = min(bs, size - block * bs)
            parts.append(self._block(index, block, raw_size, cursor))
            stored = self.block_sizes[first_block + block]
            cursor += bs if stored == 0 else stored
        data = b''.join(parts)
        skip = start - first * bs
        return data[skip:skip + length]

    def close(self):
        self._file.close()
        self._cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
