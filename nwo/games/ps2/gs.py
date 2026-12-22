"""PS2 textures: 8-bit indexed pictures with 256-colour RGBA32 palettes (GS PSMT8, CSM1), decoded to RGBA8.

Written from Wrench (https://github.com/chaoticgd/wrench, GPL-3.0-or-later, by chaoticgd and contributors):
``src/core/texture.cpp`` (the palette's swapped index bits, the alpha range, Deadlocked's pixel order).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import struct

import numpy as np

PALETTE_BYTES = 1024
_INDEX = np.arange(256)
# The GS reads a CSM1 palette with index bits 3 and 4 swapped.
PALETTE_ORDER = (_INDEX & ~0x18) | ((_INDEX & 8) << 1) | ((_INDEX & 0x10) >> 1)


@dataclass(frozen=True)
class Picture:
    """A stored texture: its size, its index bytes, its palette bytes, and whether its pixels are in PSMT8 block order."""
    width: int
    height: int
    pixels: bytes
    palette: bytes
    swizzled: bool = False

    def rgba(self):
        """(height, width, 4) uint8; alpha 0x80 is opaque on the PS2 and becomes 255."""
        colours = np.frombuffer(self.palette, np.uint8).reshape(256, 4)[PALETTE_ORDER].astype(np.uint16)
        colours[:, 3] = np.minimum(255, (colours[:, 3] * 255 + 64) // 128)
        pixels = np.frombuffer(self.pixels, np.uint8)
        if self.swizzled:
            order = block_order(self.width, self.height)
            plain = np.empty_like(pixels)
            plain[order] = pixels
            pixels = plain
        return colours.astype(np.uint8)[pixels].reshape(self.height, self.width, 4)


@lru_cache(maxsize=64)
def block_order(width, height):
    """For each stored byte of a Deadlocked texture, the row-order pixel it is: the GS's PSMT8 block layout (Wrench's
    ``map_pixel_index_rac4``)."""
    i = np.arange(width * height, dtype=np.int64)
    pair = i // (width * 2)
    row = np.where(pair % 2 == 0, pair * 2, (pair - 1) * 2 + 1)
    column = (i % (width * 2)) // 32
    lane, quad, odd = i % 4, (i // 4) % 4, i % 2
    turn = (i // 16) % 2
    turn = np.where((pair // 2) % 2 == 1, 1 - turn, turn)
    lane = np.where(odd == 0, (lane + turn) % 4, (lane - turn + 4) % 4)
    x = quad + (lane + column * 4) * 4
    y = row + odd * 2
    at = x % width + y * width
    if len(np.unique(np.minimum(at, len(i) - 1))) != len(i):   # too small for whole blocks: stored in rows
        return i
    return at


def picture(width, height, pixels, palette, swizzled=False):
    if not (0 < width <= 1024 and 0 < height <= 1024):
        raise ValueError(f'unsupported texture size {width} x {height}')
    if len(pixels) != width * height or len(palette) != PALETTE_BYTES:
        raise ValueError('texture data past the end of its block')
    return Picture(width, height, bytes(pixels), bytes(palette), swizzled)


def pif(data, at, swizzled=False):
    """A PIF picture record: '2FIP', width and height at +8, format at +0x10 (0x13 PSMT8), palette at +0x20, pixels at
    +0x420. The records of the armour and gadget packs have no magic but the same layout."""
    width, height = struct.unpack_from('<2i', data, at + 8)
    if bytes(data[at:at + 4]) == b'2FIP' and struct.unpack_from('<i', data, at + 0x10)[0] not in (0x13, 0x94):
        raise ValueError('PIF picture is not 8-bit indexed')
    return picture(width, height, data[at + 0x420:at + 0x420 + max(width * height, 0)], data[at + 0x20:at + 0x420],
                   swizzled)


def pif_list(data, at=0, swizzled=False):
    """The pictures of a list: a count, then each record's offset from the count."""
    count = struct.unpack_from('<i', data, at)[0]
    if not 0 <= count <= 64:
        raise ValueError(f'unexpected picture count {count}')
    return [pif(data, at + offset, swizzled) for offset in struct.unpack_from(f'<{count}i', data, at + 4)]
