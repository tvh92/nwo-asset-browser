"""The PS2 games' "WAD" compression (LZO-like), shared by all four games.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/engine/compression.cpp``. A stream is a 16-byte header ("WAD", then its u32 size at +3) and packets: literal runs
(first byte below 0x10), three match forms, and up to three literals in the low bits of each match's second to last byte.
A far match of distance 0 is a no-op at length 1; at any other length it skips to the next 0x1000-byte boundary of the
packet data (the game refills its buffer there).
"""
from __future__ import annotations

import struct

MAGIC = b'WAD'
HEADER = 16
BLOCK = 0x1000


def compressed_size(data, at=0):
    """The stream's stored size with its header, or 0 when ``at`` holds no WAD stream."""
    if bytes(data[at:at + 3]) != MAGIC:
        return 0
    return struct.unpack_from('<I', data, at + 3)[0]


def decompress(data, at=0):
    """The decompressed bytes of the WAD stream at ``at``."""
    end = compressed_size(data, at)
    if not HEADER <= end <= len(data) - at:
        raise ValueError('not a WAD stream, or a truncated one')
    data = bytes(data[at:at + end])
    out, pos = bytearray(), HEADER
    try:
        while pos < end:
            flag = data[pos]
            if flag >= 0x40:   # little match, by far the most common
                low = data[pos + 1]
                pos += 2
                size, distance = (flag >> 5) + 1, low * 8 + ((flag >> 2) & 7) + 1
                literals = flag & 3
            elif flag >= 0x20:
                size = flag & 0x1F
                pos += 1
                if not size:
                    size = data[pos] + 0x1F
                    pos += 1
                size += 2
                low = data[pos]
                distance = data[pos + 1] * 64 + (low >> 2) + 1
                literals = low & 3
                pos += 2
            elif flag >= 0x10:
                size = flag & 7
                pos += 1
                if not size:
                    size = data[pos] + 7
                    pos += 1
                low = data[pos]
                distance = (flag & 8) * 0x800 + data[pos + 1] * 64 + (low >> 2)
                literals = low & 3
                pos += 2
                if distance:
                    distance += 0x4000
                    size += 2
                elif size == 1:
                    size = 0
                else:
                    pos = HEADER + (pos - HEADER + BLOCK - 1) // BLOCK * BLOCK
                    continue
            else:
                size = flag + 3 if flag else data[pos + 1] + 18
                pos += 1 if flag else 2
                if pos + size > end:
                    raise ValueError('WAD literal run past the end of the stream')
                out += data[pos:pos + size]
                pos += size
                continue
            if size:
                start = len(out) - distance
                if start < 0:
                    raise ValueError('WAD match before the start of the output')
                if distance >= size:
                    out += out[start:start + size]
                else:   # an overlapping copy repeats its last ``distance`` bytes
                    out += (out[start:] * (size // distance + 1))[:size]
            if literals:
                out += data[pos:pos + literals]
                pos += literals
    except IndexError:
        raise ValueError('truncated WAD stream') from None
    return bytes(out)


def unpack(data, at=0):
    """``data`` from ``at``, decompressed when it is a WAD stream."""
    return decompress(data, at) if bytes(data[at:at + 3]) == MAGIC else bytes(data[at:])
