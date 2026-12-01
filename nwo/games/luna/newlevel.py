"""New-engine (A Crack in Time and later) level files: assetlookup.dat and the asset payloads it points at.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Readers/NewEngineAssetLookup.cs``, ``Loading/Objects/AssetPointer.cs``,
``Loading/TextureShaderLoader.cs`` (``LoadTextureTable``, ``LoadShadersNew``, ``ReadNewEngineTextureBindings``),
``Loading/Shaders/ShaderMetadata.cs`` (``ShaderMetadataNew``), ``Loading/Shaders/ShaderReference.cs`` and
``Loading/IO/InsomniacCrc32.cs``.

assetlookup.dat is an IGHW of pointer tables, each a run of 0x10-byte records (u64 id, u32 offset, u32 length) into one
payload file: 0x1D100 materials (shaders.dat), 0x1D180 textures below the top mip (textures.dat), 0x1D1C0 top mips
(highmips.dat), 0x1D300 ties (ties.dat), 0x1D600 mobys (mobys.dat), 0x1D700 animsets (animsets.dat). Section 0x1D140
holds 4 bytes of texture metadata per texture, parallel to 0x1D180 and 0x1D1C0. Each payload is its own IGHW.

A material (0x1D100 payload): section 0x5000 (0x80 bytes) has six int32 local texture numbers (albedo, normal,
"expensive", detail and two auxiliary slots; -1 for none), +0x20 the feature byte, +0x21 the rendering mode, +0x22 the
shader class and +0x23 the flags (bit 0x02 double-sided); section 0x5D00 (0x40 bytes) its name pointer (+0x08), six u32
texture ids (+0x10) and six source path pointers (+0x28). Its local textures are the parallel sections 0x5A00 (u64 keys,
the id in the high 32 bits) and 0x5200 (0x20-byte RSX descriptors). A binding finds its texture by id, the low 32 bits
of a texture's 64-bit id; failing that by the CRC-32 (reflected 0xEDB88320, initial 0xFFFFFFFF, no final inversion) of
its source path, the high 32 bits of the texture id.
"""
from __future__ import annotations

import threading
import zlib

from nwo.games.luna import texture as texture_mod
from nwo.games.luna.ighw import Ighw

MATERIALS, TEXTURE_META, TEXTURES, HIGH_MIPS = 0x1D100, 0x1D140, 0x1D180, 0x1D1C0
TIES, MOBYS, ANIMSETS = 0x1D300, 0x1D600, 0x1D700
FILES = {MATERIALS: 'shaders.dat', TEXTURES: 'textures.dat', HIGH_MIPS: 'highmips.dat', TIES: 'ties.dat',
         MOBYS: 'mobys.dat', ANIMSETS: 'animsets.dat'}
SLOTS = ('albedo', 'normal', 'expensive', 'detail', 'auxiliary_a', 'auxiliary_b')
MODES = {0: 'opaque', 1: 'blended', 2: 'additive', 3: 'blended (late)', 4: 'cutout', 5: 'cutout', 6: 'sorted blend'}


def path_crc(text):
    """The game's CRC-32 of a texture source path (no final inversion)."""
    return zlib.crc32(text.encode('utf-8')) ^ 0xFFFFFFFF


class NewLevel:
    """assetlookup.dat and the payloads of one new-engine level (``Level`` reads the archives)."""

    def __init__(self, level):
        self.level, self.name = level, level.name
        self._lookup, self._lock, self._tables = None, threading.Lock(), {}

    @property
    def lookup(self):
        if self._lookup is None:
            self._lookup = self.level.ighw('assetlookup.dat')
        return self._lookup

    def pointers(self, sid):
        """[(u64 id, offset, length)] of one pointer table."""
        with self._lock:
            rows = self._tables.get(sid)
        if rows is None:
            lookup = self.lookup
            if sid not in lookup:
                rows = []
            else:
                section = lookup.section(sid)
                if section.length % 16:
                    raise ValueError(f'{self.name}: assetlookup section 0x{sid:X} is not whole 0x10-byte pointers')
                rows = [lookup.unpack('QII', section.offset + 16 * i) for i in range(section.length // 16)]
            with self._lock:
                self._tables[sid] = rows
        return rows

    def payload(self, sid, index):
        _id, offset, length = self.pointers(sid)[index]
        if not length:
            raise ValueError(f'{self.name}: asset {index} of table 0x{sid:X} is empty')
        return self.level.read(FILES[sid], offset, length)

    def asset(self, sid, index):
        return Ighw(self.payload(sid, index), f'{self.name} 0x{sid:X}[{index}]')

    def index_of(self, sid, asset_id):
        with self._lock:
            key = ('by_id', sid)
            table = self._tables.get(key)
        if table is None:
            table = {row[0]: i for i, row in enumerate(self.pointers(sid))}
            with self._lock:
                self._tables[key] = table
        return table.get(asset_id)

    # -- textures ---------------------------------------------------------------------------------------

    def texture_meta(self):
        """[(format byte, mips, log2 width, log2 height)] per texture (section 0x1D140)."""
        with self._lock:
            rows = self._tables.get(TEXTURE_META)
        if rows is None:
            lookup = self.lookup
            section = lookup.section(TEXTURE_META) if TEXTURE_META in lookup else None
            data = bytes(lookup.data[section.offset:section.offset + section.length]) if section else b''
            rows = [tuple(data[i:i + 4]) for i in range(0, len(data) - 3, 4)]
            with self._lock:
                self._tables[TEXTURE_META] = rows
        return rows

    def texture_lookup(self):
        """({low 32 bits of a texture id: ordinal}, {high 32 bits (the source path CRC): ordinal})."""
        with self._lock:
            found = self._tables.get('texture_ids')
        if found is None:
            by_id, by_crc = {}, {}
            for ordinal, (asset_id, _offset, _length) in enumerate(self.pointers(HIGH_MIPS)):
                by_id.setdefault(asset_id & 0xFFFFFFFF, ordinal)
                by_crc.setdefault(asset_id >> 32, ordinal)
            found = (by_id, by_crc)
            with self._lock:
                self._tables['texture_ids'] = found
        return found

    def texture(self, ordinal, binding=None):
        """The viewer's texture dict of texture ``ordinal`` (its top mip), with a binding descriptor's registers."""
        meta = self.texture_meta()[ordinal]
        desc = texture_mod.new_descriptor(meta, binding, ordinal)
        high = self.pointers(HIGH_MIPS)[ordinal] if ordinal < len(self.pointers(HIGH_MIPS)) else (0, 0, 0)
        size = texture_mod.mip_bytes(desc.format, desc.width, desc.height) \
            if desc.format in texture_mod.BLOCK_BYTES or desc.format in texture_mod.PIXEL_BYTES else 0
        if high[2]:
            payload, stored = self.level.read('highmips.dat', high[1], min(high[2], size or high[2])), 'highmips.dat'
        else:
            low = self.pointers(TEXTURES)[ordinal]
            payload, stored = self.level.read('textures.dat', low[1], min(low[2], size or low[2])), 'textures.dat'
        return texture_mod.decode_new(desc, payload, stored)

    # -- materials --------------------------------------------------------------------------------------

    def material(self, index):
        """A material's name, mode, flags and per-slot (source path, texture ordinal or None, binding Descriptor)."""
        file = self.asset(MATERIALS, index)
        record = file.section(0x5000).offset
        locals_ = file.unpack('6i', record)
        features, mode, klass, flags = file.unpack('BBBB', record + 0x20)
        reference = file.section(0x5D00).offset if 0x5D00 in file else None
        name, sources, ids = '', [''] * 6, [0] * 6
        if reference is not None:
            name = file.string(file.u32(reference + 8), 512) if file.u32(reference + 8) else ''
            ids = list(file.unpack('6I', reference + 0x10))
            sources = [file.string(p, 512) if p else '' for p in file.unpack('6I', reference + 0x28)]
        keys, descriptors = [], []
        if 0x5A00 in file and 0x5200 in file:
            count = min(file.section(0x5A00).count, file.section(0x5200).count)
            keys = [file.unpack('Q', file.section(0x5A00).offset + 8 * i)[0] >> 32 for i in range(count)]
            base = file.section(0x5200).offset
            descriptors = [texture_mod.unpack_descriptor(bytes(file.data[base + 0x20 * i:base + 0x20 * (i + 1)]), i)
                           for i in range(count)]
        by_id, by_crc = self.texture_lookup()
        slots = {}
        for slot, local, source, slot_id in zip(SLOTS, locals_, sources, ids):
            if local < 0 or local >= len(keys):
                if source:
                    slots[slot] = (source, by_crc.get(path_crc(source)), None)
                continue
            ordinal = by_id.get(keys[local])
            if ordinal is None and source:
                ordinal = by_crc.get(path_crc(source))
            slots[slot] = (source, ordinal, descriptors[local])
        return dict(index=index, name=name, mode=mode, mode_name=MODES.get(mode, f'mode {mode}'), klass=klass,
                    flags=flags, features=features, double_sided=bool(flags & 0x02), slots=slots)
