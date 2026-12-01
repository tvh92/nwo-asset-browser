"""IGHW containers, the section files of Insomniac's PS3 engine (main.dat, vertices.dat, gameplay.dat, ...).

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``ReLunacy.Engine/Loading/IO/IGFile.cs``.

Magic ``IGHW`` is big-endian, ``WHGI`` little-endian. Version 1.1: u32 section count, header length, file length and
one unknown word, the section table at 0x20. Version 0.2: u32 section count, the table at 0x10. Each table row is u32
id, offset (from the start of the file), count and length; bit 0x10000000 of the count is a flag (masked off). A
section of several records has count = records and length = record size; a blob has count 1 and length = bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

COUNT_FLAG = 0x10000000


@dataclass(frozen=True)
class Section:
    id: int
    offset: int
    count: int
    length: int
    flagged: bool

    @property
    def size(self):
        """Bytes the section covers: count * length for a record array (several records or the count flag), else length."""
        return self.count * self.length if (self.count > 1 or self.flagged) else self.length


class Ighw:
    """An IGHW file held in memory. ``sections`` maps id -> Section; ``endian`` is '>' or '<'."""

    def __init__(self, data, label='IGHW'):
        self.data = memoryview(data if isinstance(data, (bytes, bytearray, memoryview)) else bytes(data))
        self.label = label
        if len(self.data) < 0x10:
            raise ValueError(f'{label}: too short for an IGHW header')
        magic = bytes(self.data[:4])
        if magic == b'IGHW':
            self.endian = '>'
        elif magic == b'WHGI':
            self.endian = '<'
        else:
            raise ValueError(f'{label}: not an IGHW file')
        self.version = struct.unpack_from(self.endian + 'HH', self.data, 4)
        if self.version == (1, 1):
            count = self.u32(8)
            table = 0x20
        elif self.version == (0, 2):
            count = self.u32(8)
            table = 0x10
        else:
            raise ValueError(f'{label}: IGHW version {self.version[0]}.{self.version[1]} is not supported')
        if table + count * 16 > len(self.data):
            raise ValueError(f'{label}: section table runs past the file')
        self.sections = {}
        for row in range(count):
            sid, offset, raw_count, length = struct.unpack_from(self.endian + '4I', self.data, table + row * 16)
            self.sections[sid] = Section(sid, offset, raw_count & ~COUNT_FLAG, length, bool(raw_count & COUNT_FLAG))

    def __contains__(self, sid):
        return sid in self.sections

    def section(self, sid):
        try:
            return self.sections[sid]
        except KeyError:
            raise KeyError(f'{self.label}: no section 0x{sid:X}') from None

    def bytes(self, sid):
        s = self.section(sid)
        if s.offset + s.size > len(self.data):
            raise ValueError(f'{self.label}: section 0x{sid:X} runs past the file')
        return self.data[s.offset:s.offset + s.size]

    def records(self, sid, stride):
        """(offset of record i, count) of a record section whose stride must equal ``stride``."""
        s = self.section(sid)
        if s.length != stride:
            raise ValueError(f'{self.label}: section 0x{sid:X} stride 0x{s.length:X}, expected 0x{stride:X}')
        return s.offset, s.count

    def unpack(self, fmt, offset):
        return struct.unpack_from(self.endian + fmt, self.data, offset)

    def u32(self, offset):
        return struct.unpack_from(self.endian + 'I', self.data, offset)[0]

    def u16(self, offset):
        return struct.unpack_from(self.endian + 'H', self.data, offset)[0]

    def string(self, offset, limit=256):
        end = offset
        stop = min(len(self.data), offset + limit)
        while end < stop and self.data[end]:
            end += 1
        return bytes(self.data[offset:end]).decode('utf-8', 'replace')
