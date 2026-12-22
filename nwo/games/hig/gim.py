"""Sony's GIM pictures, as both platforms of the games use them: chunks of a tree; the first image and its palette are read."""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

MAGIC = b'MIG.00.1PSP\0'
ROOT, PICTURE, IMAGE, PALETTE = 2, 3, 4, 5
BITS = {0: 16, 1: 16, 2: 16, 3: 32, 4: 4, 5: 8}   # 5650, 5551, 4444, 8888, 4 and 8 bit indices


def _colours(data, kind):
    if kind == 3:
        return np.frombuffer(data, np.uint8, len(data) // 4 * 4).reshape(-1, 4)
    v = np.frombuffer(data, '<u2', len(data) // 2).astype(np.uint32)
    if kind == 0:
        parts = [(v & 31) * 255 // 31, (v >> 5 & 63) * 255 // 63, (v >> 11) * 255 // 31, np.full_like(v, 255)]
    elif kind == 1:
        parts = [(v & 31) * 255 // 31, (v >> 5 & 31) * 255 // 31, (v >> 10 & 31) * 255 // 31, (v >> 15) * 255]
    else:
        parts = [(v >> shift & 15) * 17 for shift in (0, 4, 8, 12)]
    return np.stack(parts, axis=1).astype(np.uint8)


@dataclass(frozen=True)
class Picture:
    width: int
    height: int
    stride: int      # bytes a row
    rows: int
    kind: int
    swizzled: bool   # in blocks of 16 bytes by 8 rows
    pixels: bytes
    palette_kind: int
    palette: bytes

    def rgba(self):
        """(height, width, 4) uint8, straight alpha."""
        raw = np.frombuffer(self.pixels, np.uint8, self.stride * self.rows)
        if self.swizzled:
            raw = raw.reshape(self.rows // 8, self.stride // 16, 8, 16).transpose(0, 2, 1, 3)
        raw = raw.reshape(self.rows, self.stride)
        if self.kind < 4:
            return _colours(raw.tobytes(), self.kind).reshape(self.rows, -1, 4)[:self.height, :self.width].copy()
        index = np.stack([raw & 15, raw >> 4], axis=2).reshape(self.rows, -1) if self.kind == 4 else raw
        index, palette = index[:self.height, :self.width], _colours(self.palette, self.palette_kind)
        if index.size and int(index.max()) >= len(palette):
            raise ValueError('a texel lies outside the palette')
        return palette[index]


def read(data):
    if data[:12] != MAGIC:
        raise ValueError('not a GIM picture')
    found, pending = {}, [(16, len(data))]
    while pending:
        at, end = pending.pop(0)
        while at + 16 <= end:
            kind, _z, size, following, body = struct.unpack_from('<2H3I', data, at)
            if size < 16 or at + size > len(data):
                raise ValueError('a GIM chunk passes the end of the file')
            if kind in (ROOT, PICTURE):
                pending.append((at + following, at + size))
            elif kind in (IMAGE, PALETTE) and kind not in found:
                form, order, width, height, _bits, pitch, tall = struct.unpack_from('<7H', data, at + body + 4)
                offset, = struct.unpack_from('<I', data, at + body + 28)
                found[kind] = (form, order, width, height, max(pitch, 1), max(tall, 1), data[at + body + offset:at + size])
            at += size
    if IMAGE not in found:
        raise ValueError('the GIM holds no image')
    form, order, width, height, pitch, tall, pixels = found[IMAGE]
    if form not in BITS or not width or not height or order > 1:
        raise ValueError(f'GIM image format {form}, order {order} is not supported')
    stride = -(-((width * BITS[form] + 7) // 8) // pitch) * pitch
    rows = -(-height // tall) * tall
    if order and (stride % 16 or rows % 8):
        raise ValueError('a GIM in block order has an odd size')
    if stride * rows > len(pixels):
        raise ValueError('the GIM image is cut short')
    if form >= 4 and PALETTE not in found:
        raise ValueError('an indexed GIM has no palette')
    kind, palette = (found[PALETTE][0], found[PALETTE][6]) if form >= 4 else (3, b'')
    if kind > 3:
        raise ValueError(f'GIM palette format {kind} is not supported')
    return Picture(width, height, stride, rows, form, bool(order), pixels[:stride * rows], kind, palette)
