"""The fragment programs of Tools of Destruction's mobys, in the game's decrypted executable (``EBOOT.elf``).

A PS3 executable is encrypted (``EBOOT.BIN``); RPCS3 decrypts one on request and writes the ELF beside it. The program
wrapper and its translation are nwo.games.luna.programs. The table array is found by the shape ReLunacy
(https://github.com/VELD-Dev/ReLunacy, GPL-3.0; ``Loading/Shaders/TodTieShaders.cs``) found for the ties: fifteen pointers,
8 bytes apart, to 32-entry tables 0x80 apart. Which of them a moby reads is this project's own reading of the retail code
(NPUA80965): the selector at 0x00558F7C takes entry ``key + 32 * row`` from the seventh table (0x100C3B18), with the row 0
in the opaque pass (0x0055D190) and 1 in the blended and alpha-tested ones (0x0055DB0C, 0x0055F14C, 0x0055FC80), and writes
the moby's light block to the patch groups from 6 on.
"""
from __future__ import annotations

import struct

import numpy as np

from nwo.games.luna import programs

KEY_BITS = 0x1D             # parallax, reflection, normal map, detail map: the feature bits a table is indexed by
MOBY_TABLE = 6
TABLES, TABLE_SIZE = 15, 0x80


class MobyPrograms:
    """The two rows of a decrypted executable's moby table. Raises ProgramError when it holds none."""

    def __init__(self, data):
        self.data, self.segments = data, _segments(data)
        self.table = self._find()

    def _offset(self, address):
        for start, offset, size in self.segments:
            if start <= address < start + size:
                return offset + address - start
        return None

    def _word(self, address):
        at = self._offset(address)
        return struct.unpack_from('>I', self.data, at)[0] if at is not None and at + 4 <= len(self.data) else 0

    def _find(self):
        for _start, offset, size in self.segments:
            words = np.frombuffer(self.data, '>u4', size // 4, offset).astype(np.int64)
            span = 2 * (TABLES - 1)
            if len(words) <= span:
                continue
            first = words[:-span]
            hit = (first != 0) & (first % 4 == 0)
            for k in range(1, TABLES):
                hit &= words[2 * k:len(words) - span + 2 * k] == first + TABLE_SIZE * k
            for at in np.nonzero(hit)[0]:
                table = int(first[at]) + MOBY_TABLE * TABLE_SIZE
                try:
                    if self._read(table, 0, 0) and self._read(table, 0x0C, 1):
                        return table
                except programs.ProgramError:
                    continue
        raise programs.ProgramError('no moby shader table in the executable')

    def _read(self, table, key, row):
        at = self._offset(self._word(table + 4 * (key + 32 * row)))
        if at is None:
            return None
        wrapper = bytearray(self.data[at:at + 0x4000])
        wrapper[0:2] = b'\0\0'      # the size's high half is a register count here
        return programs.parse_program(bytes(wrapper))

    def program(self, features, blended):
        """The parsed program of a material's feature byte, or None when the table has none for it."""
        return self._read(self.table, features & KEY_BITS, int(blended))


def _segments(data):
    if len(data) < 0x40 or data[:6] != b'\x7fELF\x02\x02':
        raise programs.ProgramError('not a decrypted PS3 executable')
    table, = struct.unpack_from('>Q', data, 0x20)
    size, count = struct.unpack_from('>HH', data, 0x36)
    rows = []
    for k in range(count):
        if table + (k + 1) * size > len(data):
            break
        kind, _flags, offset, address, _physical, stored = struct.unpack_from('>IIQQQQ', data, table + k * size)
        if kind == 1 and stored and offset + stored <= len(data):
            rows.append((address, offset, stored))
    return rows


def find(usrdir):
    """The MobyPrograms of the first ``*.elf`` in USRDIR that holds the table, or None."""
    for path in sorted(usrdir.glob('*.elf')):
        try:
            return MobyPrograms(path.read_bytes())
        except (programs.ProgramError, OSError, struct.error):
            continue
    return None
