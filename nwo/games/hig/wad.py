"""The games' WAD files ("HIG!"): the compression, the asset lists and the name hash.

Read from the functions the PS2 executable of Size Matters (SCUS_976.15) names: ``TJZIP_Decompress``, ``WAD_OffsetsToPointers``,
``WAD_FindAssetsBySignature`` and ``SIG_CalcCaseInsensitiveSignature``. The header (0xC0 bytes) holds the list heads (12 in version
6, Size Matters; 13 in version 7, Secret Agent Clank), a checksum, the version, both sizes and the path of the source file.
Offsets count from the header's start, as if the data behind it were unpacked in place.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
import struct
import zlib

HEADER, HASHES = 0xC0, 0x400
HEADS = {6: 12, 7: 13}      # version: list heads
ALIASES = {6: 20, 7: 21}    # version: the type of an asset whose bytes equal an earlier one's; it holds no data
ALIAS_BASE = HEADER + 4 * HASHES   # an alias counts its target's place from behind the header and the hash table


def unpack(data, size):
    """``TJZIP_Decompress``: runs of literals and matches; each match carries up to two literals, or none (3), or is followed
    by a run (0)."""
    out, at, end = bytearray(), 0, len(data)

    def run(at):
        count = data[at]
        at += 1
        if count:
            count += 2
        else:
            count = data[at] | data[at + 1] << 8
            at += 2
        if at + count > end:
            raise ValueError('a literal run passes the end of the data')
        out.extend(data[at:at + count])
        return at + count
    try:
        at = run(at)
        while at < end:
            a, b = data[at], data[at + 1]
            at += 2
            if a < 0xC0:
                length, distance, literals = (a >> 5) + 4, (a << 6) & 0x300 | b, a & 3
            elif a < 0xE0:
                length, distance, literals = (a & 31) + 4, (b << 6) & 0x3F00 | data[at], b & 3
                at += 1
            else:
                high, c, length = (a & 16) << 10, data[at], (a & 15) + 3
                at += 1
                if length > 3:
                    distance, literals = high | (b & 0xFC) << 6 | c, b & 3
                else:
                    d = data[at]
                    at += 1
                    if b:
                        length, distance, literals = b + 18, high | (c & 0xFC) << 6 | d, c & 3
                    else:
                        e, f = data[at], data[at + 1]
                        at += 2
                        length, distance, literals = c << 8 | d, high | (e & 0xFC) << 6 | f, e & 3
            start = len(out) - distance
            if not distance or start < 0:
                raise ValueError('a match starts before the data')
            if distance >= length:
                out += out[start:start + length]
            else:
                out += (out[start:] * (length // distance + 1))[:length]
            if literals == 0 and at < end:
                at = run(at)
            elif literals != 3:
                out += data[at:at + literals]
                at += literals
    except IndexError:
        raise ValueError('the compressed data is cut short') from None
    if len(out) != size:
        raise ValueError(f'unpacks to {len(out)} bytes, not the {size} its header gives')
    return bytes(out)


def signature(path):
    """The name hash of an asset: CRC-32 of its path below the ART folder, in capitals with single backslashes."""
    return zlib.crc32(re.sub(r'[\\/]+', lambda _m: '\\', path).upper().encode('latin-1'))


def below_art(name):
    """An asset name without its folders up to ART (``CHARACTERS\\Luna\\DATA\\LunaMaster.mb.ps2.gde``)."""
    parts = re.split(r'[\\/]+', name)
    upper = [p.upper() for p in parts]
    return '\\'.join(parts[upper.index('ART') + 1:]) if 'ART' in upper else '\\'.join(parts[-3:])


@dataclass(frozen=True)
class Asset:
    name: str        # the full path on the studio's machines, cut at 95 characters
    signature: int
    type: int
    offset: int      # of its data
    size: int


def header(data):
    """dict(heads, checksum, version, unpacked, packed, source) of a WAD's first 0xC0 bytes."""
    if len(data) < HEADER or data[:4] != b'HIG!':
        raise ValueError('not a HIG! WAD')
    words = struct.unpack_from('<18I', data)
    version = next((v for v, n in HEADS.items() if words[n + 2] == v), None)
    if version is None:
        raise ValueError('a HIG! WAD of an unknown version')
    count = HEADS[version]
    source = data[4 * (count + 5):HEADER].split(b'\0')[0].decode('latin-1')
    return dict(heads=words[1:1 + count], checksum=words[count + 1], version=version, unpacked=words[count + 3],
                packed=words[count + 4], source=source)


class Wad:
    def __init__(self, data):
        self.header = head = header(data)
        body = unpack(data[HEADER:HEADER + head['packed']], head['unpacked'])
        if zlib.crc32(body, 0xFFFFFFFF) != head['checksum']:   # the game starts the sum at 0 and stores its complement
            raise ValueError('the unpacked data does not match its checksum')
        self.data, self.assets, places, aliases = data[:HEADER] + body, [], {}, []
        for head_offset in head['heads']:
            at, seen = head_offset, set()
            while at:
                if at in seen or at + HEADER > len(self.data):
                    raise ValueError('an asset list does not end')
                seen.add(at)
                name = self.data[at + 4:at + 0x64].split(b'\0')[0].decode('latin-1')
                kind, size, _hash_next, following = struct.unpack_from('<4I', self.data, at + 0x64)
                if at + HEADER + size > len(self.data):
                    raise ValueError(f'{name} passes the end of the file')
                if kind == ALIASES[head['version']]:
                    aliases.append((len(self.assets), struct.unpack_from('<I', self.data, at + 0x84)[0] + ALIAS_BASE))
                places[at] = len(self.assets)
                self.assets.append(Asset(name, struct.unpack_from('<I', self.data, at)[0], kind, at + HEADER, size))
                at = following
        for i, target in aliases:
            if target not in places or self.assets[places[target]].type == ALIASES[head['version']]:
                raise ValueError(f'{self.assets[i].name} stands for an asset that is not there')
            self.assets[i] = replace(self.assets[places[target]], name=self.assets[i].name, signature=self.assets[i].signature)

    def bytes(self, asset):
        return self.data[asset.offset:asset.offset + asset.size]


def pack_entries(data):
    """The files of a PAK ("PAKK"), which stores no names."""
    if data[:4] != b'PAKK':
        raise ValueError('not a PAK file')
    count, = struct.unpack_from('<I', data, 12)
    rows = [struct.unpack_from('<2I', data, 16 + 8 * i) for i in range(count)]
    if any(at + size > len(data) for at, size in rows):
        raise ValueError('a PAK entry passes the end of the file')
    return [data[at:at + size] for at, size in rows]
