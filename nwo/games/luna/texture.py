"""Old-engine (Tools of Destruction, Quest for Booty) textures: RSX descriptors in main.dat and their texels.

Ported from ReLunacy (https://github.com/VELD-Dev/ReLunacy, GPL-3.0), by NefariousTechSupport, VELD-Dev and
contributors: ``Loading/Textures/TextureMetadataOld.cs``, ``Loading/Textures/Texture.cs`` (``ReadTexture``,
``ReadOldLinearWithNativePitch``, ``Deswizzle``/``MortonSwizzle``), ``Loading/Textures/TexstreamReference.cs``,
``Loading/Textures/RsxTextureChannelRemap.cs`` and ``Loading/TextureShaderLoader.cs`` (``LoadTexturesOld``).

A texture is one 0x20-byte record of main.dat section 0x5200: u32 offset (top bit masked), u16 mip count, u16 format
word, then the RSX registers ADDRESS, CONTROL0, CONTROL1 and FILTER, u16 width, u16 height and CONTROL3 (pitch in its low
20 bits). The format word's high byte is the CELL_GCM format (0x20 = linear, 0x40 = unsigned remap); its low two bits
are the memory: 1 = RSX local (textures.dat), 2 = main (main.dat section 0x9650). Materials name a texture by the main.dat
offset of its record. Section 0x9800 (0x10 per record: u32 offset, u16 allocation in 0x80 blocks, u16 texture ordinal)
streams a texture's next larger mip (twice the width and height) from texstream.dat.

Pixels: block-compressed (DXT1/3/5) and linear data are stored as rows (linear with CONTROL3's pitch); the other
formats are Morton-swizzled. Physical channels are A, R, G, B; CONTROL1 maps them to the logical channels the shader
reads (identity 0xAAE4). The ADDRESS register's gamma mask marks the channels the sampler decodes from sRGB.

New engine (A Crack in Time and later, ReLunacy ``TextureMetadataNew.cs`` and ``LoadTextureTable``): assetlookup.dat
section 0x1D140 holds 4 bytes per texture (format, mip count, log2 width, log2 height), 0x1D1C0 its top mip in
highmips.dat and 0x1D180 the mips below it in textures.dat (u64 id, u32 offset, u32 length each); a texture with an
empty high-mip entry keeps its whole chain in textures.dat. The format byte is the CELL_GCM code with 0x80 (swizzled)
or 0xA0 (linear) or bare (0x01-0x0B, read as 0x80 | code); DXT is stored as blocks either way. The RSX registers
(remap, gamma, wrap) are not in the texture's own record: each material keeps a copy of the 0x20-byte descriptor of
every texture it binds (section 0x5200 of its IGHW), and a texture is decoded with the binding's registers.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

DESCRIPTORS, TEXSTREAM_REFS, RESIDENT_TEXELS = 0x5200, 0x9800, 0x9650
DESCRIPTOR_SIZE, TEXSTREAM_REF_SIZE, ALLOCATION_UNIT = 0x20, 0x10, 0x80
FORMATS = {0x81: 'B8', 0x82: 'A1R5G5B5', 0x83: 'A4R4G4B4', 0x84: 'R5G6B5', 0x85: 'A8R8G8B8',
           0x86: 'DXT1', 0x87: 'DXT3', 0x88: 'DXT5', 0x8B: 'G8B8'}
BLOCK_BYTES = {'DXT1': 8, 'DXT3': 16, 'DXT5': 16}
PIXEL_BYTES = {'B8': 1, 'A1R5G5B5': 2, 'A4R4G4B4': 2, 'R5G6B5': 2, 'A8R8G8B8': 4, 'G8B8': 2}
# DXGI format codes of the viewer's texture dicts (viewer.textures.FORMAT_NAMES): (linear, sRGB).
DXGI = {'DXT1': (71, 72), 'DXT3': (74, 75), 'DXT5': (77, 78), 'rgba': (28, 29)}
IDENTITY_REMAP = 0xAAE4


@dataclass(frozen=True)
class Descriptor:
    ordinal: int          # position in section 0x5200
    record: int           # main.dat offset of the record (the id materials use)
    offset: int
    mips: int
    format_word: int
    address: int
    control0: int
    control1: int
    filter: int
    width: int
    height: int
    control3: int

    @property
    def format_byte(self):
        return self.format_word >> 8

    @property
    def format(self):
        return FORMATS.get(self.format_byte & ~0x60, f'0x{self.format_byte & ~0x60:02X}')

    @property
    def linear(self):
        return bool(self.format_byte & 0x20)

    @property
    def location(self):
        return {1: 'local', 2: 'main'}.get(self.format_word & 3, 'invalid')

    @property
    def cubemap(self):
        return bool((self.format_word >> 2) & 1)

    @property
    def pitch(self):
        return self.control3 & 0xFFFFF

    @property
    def gamma_argb(self):
        """The ADDRESS gamma mask (RGBA order in the register) as an A,R,G,B bit mask (bits 0..3)."""
        rgba = (self.address >> 20) & 0xF
        return ((rgba << 1) & 0xF) | (rgba >> 3)

    @property
    def srgb(self):
        """True when the sampler decodes all of R, G and B from sRGB (A is never gamma-decoded)."""
        return (self.gamma_argb & 0b1110) == 0b1110

    @property
    def remap(self):
        """[(control, source)] for the logical A, R, G, B outputs: control 0 zero, 1 one, 2 the physical channel."""
        raw = self.control1 & 0xFFFF
        return [((raw >> (8 + 2 * k)) & 3, (raw >> (2 * k)) & 3) for k in range(4)]


def descriptors(main):
    """Every 0x5200 descriptor of a level's main.dat, in order."""
    if DESCRIPTORS not in main:
        return []
    start, count = main.records(DESCRIPTORS, DESCRIPTOR_SIZE)
    rows = []
    for ordinal in range(count):
        at = start + ordinal * DESCRIPTOR_SIZE
        offset, mips, word, address, c0, c1, flt, width, height, c3 = main.unpack('IHHIIIIHHI', at)
        rows.append(Descriptor(ordinal, at, offset & 0x7FFFFFFF, max(1, mips), word, address, c0, c1, flt, width,
                               height, c3))
    return rows


def stream_refs(main):
    """{texture ordinal: (texstream offset, allocated bytes)} from section 0x9800 (first record per texture)."""
    if TEXSTREAM_REFS not in main:
        return {}
    start, count = main.records(TEXSTREAM_REFS, TEXSTREAM_REF_SIZE)
    refs = {}
    for row in range(count):
        offset, blocks, ordinal = main.unpack('IHH', start + row * TEXSTREAM_REF_SIZE)
        refs.setdefault(ordinal, (offset, blocks * ALLOCATION_UNIT))
    return refs


def mip_bytes(fmt, width, height):
    if fmt in BLOCK_BYTES:
        return max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * BLOCK_BYTES[fmt]
    if fmt in PIXEL_BYTES:
        return width * height * PIXEL_BYTES[fmt]
    raise ValueError(f'Texture format {fmt} is not supported')


def morton_order(width, height):
    """Destination pixel index of each swizzled source pixel (ReLunacy's MortonSwizzle, vectorised)."""
    index = np.arange(width * height, dtype=np.int64)
    x = np.zeros_like(index)
    y = np.zeros_like(index)
    w, h, bit_x, bit_y = width, height, 1, 1
    while w > 1 or h > 1:
        if w > 1:
            x += bit_x * (index & 1)
            index >>= 1
            bit_x <<= 1
            w >>= 1
        if h > 1:
            y += bit_y * (index & 1)
            index >>= 1
            bit_y <<= 1
            h >>= 1
    return y * width + x


def deswizzle(data, width, height, pixel_bytes):
    src = np.frombuffer(data, np.uint8, width * height * pixel_bytes).reshape(-1, pixel_bytes)
    out = np.empty_like(src)
    out[morton_order(width, height)] = src
    return out.tobytes()


def unpitch(data, row_bytes, rows, pitch):
    if pitch in (0, row_bytes):
        return bytes(data[:row_bytes * rows])
    if pitch < row_bytes:
        raise ValueError(f'Linear texture pitch 0x{pitch:X} is smaller than its row 0x{row_bytes:X}')
    return b''.join(bytes(data[r * pitch:r * pitch + row_bytes]) for r in range(rows))


def linear_rows(fmt, width, height):
    """(bytes per row, rows) of one mip stored as rows: block rows for DXT, pixel rows otherwise."""
    if fmt in BLOCK_BYTES:
        return max(1, (width + 3) // 4) * BLOCK_BYTES[fmt], max(1, (height + 3) // 4)
    return width * PIXEL_BYTES[fmt], height


def physical_argb(fmt, data, width, height):
    """(n, 4) uint8 physical A, R, G, B channels of an uncompressed top mip."""
    n = width * height
    if fmt == 'A8R8G8B8':
        return np.frombuffer(data, np.uint8, n * 4).reshape(n, 4).copy()
    if fmt == 'B8':
        v = np.frombuffer(data, np.uint8, n)
        return np.stack([v, v, v, v], axis=1)
    if fmt == 'G8B8':
        pair = np.frombuffer(data, np.uint8, n * 2).reshape(n, 2)
        return np.stack([pair[:, 0], pair[:, 1], pair[:, 0], pair[:, 1]], axis=1)
    word = np.frombuffer(data, '>u2', n).astype(np.uint32)

    def bits(shift, count):
        value = (word >> shift) & ((1 << count) - 1)
        return ((value * 255 + ((1 << count) - 1) // 2) // ((1 << count) - 1)).astype(np.uint8)
    if fmt == 'A1R5G5B5':
        return np.stack([bits(15, 1), bits(10, 5), bits(5, 5), bits(0, 5)], axis=1)
    if fmt == 'R5G6B5':
        return np.stack([np.full(n, 255, np.uint8), bits(11, 5), bits(5, 6), bits(0, 5)], axis=1)
    if fmt == 'A4R4G4B4':
        return np.stack([bits(12, 4), bits(8, 4), bits(4, 4), bits(0, 4)], axis=1)
    raise ValueError(f'Texture format {fmt} is not supported')


def block_argb(fmt, data, width, height):
    """(n, 4) uint8 physical A, R, G, B channels of a DXT top mip (decoded by Pillow's DDS reader)."""
    from nwo.viewer.textures import to_image
    code = DXGI[fmt][0]
    image = to_image(dict(format=code, width=width, height=height, pixels=data, slices=[data])).convert('RGBA')
    rgba = np.frombuffer(image.tobytes(), np.uint8).reshape(-1, 4)
    return rgba[:, [3, 0, 1, 2]].copy()


def remapped_rgba(argb, remap):
    """Logical RGBA8 bytes after the CONTROL1 component map."""
    logical = np.empty_like(argb)
    for out, (control, source) in enumerate(remap):
        if control == 0:
            logical[:, out] = 0
        elif control == 1:
            logical[:, out] = 255
        else:
            logical[:, out] = argb[:, source]
    return logical[:, [1, 2, 3, 0]].tobytes()


def stored_payload(desc, read, size, linear):
    """The top mip's bytes in row order (``read(offset, length)`` reads its memory)."""
    fmt, width, height = desc.format, desc.width, desc.height
    if linear and desc.pitch and desc.pitch != linear_rows(fmt, width, height)[0]:
        row, rows = linear_rows(fmt, width, height)
        raw = read(desc.offset, (rows - 1) * desc.pitch + row)
        return unpitch(raw, row, rows, desc.pitch)
    return read(desc.offset, size)


def new_descriptor(meta, binding=None, ordinal=0):
    """A Descriptor of a new-engine texture: its 4-byte metadata (format, mips, log2 width, log2 height) with the RSX
    registers of a material's binding descriptor (identity remap, no gamma and wrap repeat without one)."""
    fmt, mips, log_w, log_h = meta
    if fmt < 0x80:
        fmt |= 0x80
    address, control0, control1, filt, control3 = 0x00010101, 0, IDENTITY_REMAP, 0, 0
    if binding is not None:
        address, control0, control1, filt = binding.address, binding.control0, binding.control1, binding.filter
    return Descriptor(ordinal, 0, 0, max(1, mips), (fmt << 8) | 1, address, control0, control1, filt, 1 << log_w,
                      1 << log_h, control3)


def decode_new(desc, payload, stored='highmips.dat'):
    """The viewer's texture dict of a new-engine texture from its top mip bytes."""
    fmt = desc.format
    if fmt not in BLOCK_BYTES and fmt not in PIXEL_BYTES:
        raise ValueError(f'Texture format {fmt} is not supported')
    size = mip_bytes(fmt, desc.width, desc.height)
    if len(payload) < size:
        raise ValueError(f'Texture payload holds {len(payload)} bytes, {size} needed')
    return _convert(desc, payload, desc.width, desc.height, desc.linear or fmt in BLOCK_BYTES, size, stored, [])


def decode(desc, level_read, texstream=True):
    """The viewer's texture dict for one descriptor.

    ``level_read(name, offset, length)`` reads a level file ('textures.dat', 'main.dat', 'texstream.dat');
    ``texstream`` holds (offset, allocation) of its streamed top mip, or None/False."""
    fmt = desc.format
    if fmt not in BLOCK_BYTES and fmt not in PIXEL_BYTES:
        raise ValueError(f'Texture format {fmt} is not supported')
    notes = []
    if texstream:
        offset, allocation = texstream
        width, height = desc.width * 2, desc.height * 2
        size = mip_bytes(fmt, width, height)
        if size > allocation:
            raise ValueError(f'Streamed top mip needs {size} bytes, texstream allocates {allocation}')
        payload = level_read('texstream.dat', offset, size)
        linear = desc.linear
        stored = 'texstream.dat'
    else:
        width, height = desc.width, desc.height
        size = mip_bytes(fmt, width, height)
        if desc.location == 'local':
            def read(offset, length):
                return level_read('textures.dat', offset, length)
        elif desc.location == 'main':
            def read(offset, length):
                return level_read('main.dat#9650', offset, length)
        else:
            raise ValueError(f'Texture memory location {desc.format_word & 3} is not valid')
        linear = desc.linear
        payload = stored_payload(desc, read, size, linear)
        stored = 'textures.dat' if desc.location == 'local' else 'main.dat 0x9650'
    if len(payload) < size:
        raise ValueError(f'Texture payload holds {len(payload)} bytes, {size} needed')
    return _convert(desc, payload, width, height, linear, size, stored, notes)


def _convert(desc, payload, width, height, linear, size, stored, notes):
    """The viewer's texture dict of a top mip's bytes (``linear``: stored as rows, not swizzled)."""
    fmt = desc.format
    if desc.cubemap:
        notes.append('Cube map: the first face is shown.')
    srgb = desc.srgb
    if fmt in BLOCK_BYTES and (desc.control1 & 0xFFFF) == IDENTITY_REMAP:
        code = DXGI[fmt][1 if srgb else 0]
        pixels = bytes(payload[:size])
    elif fmt in BLOCK_BYTES:
        # A remapped block texture (DXT5 normal maps keep X in alpha: R <- A, B = 1) is decoded to RGBA8 so the
        # logical channels the shader reads are the ones stored.
        pixels = remapped_rgba(block_argb(fmt, bytes(payload[:size]), width, height), desc.remap)
        code = DXGI['rgba'][1 if srgb else 0]
    else:
        data = bytes(payload[:size])
        if not linear:
            data = deswizzle(data, width, height, PIXEL_BYTES[fmt])
        pixels = remapped_rgba(physical_argb(fmt, data, width, height), desc.remap)
        code = DXGI['rgba'][1 if srgb else 0]
        if fmt in ('B8', 'G8B8'):
            notes.append(f'{fmt}: the physical channel placement before the remap is not confirmed.')
    gamma = desc.gamma_argb
    if gamma & 0b1110 and not srgb:
        notes.append(f'Partial sRGB gamma mask 0x{gamma:X} (A,R,G,B bits) read as linear.')
    return dict(width=width, height=height, format=code, pixels=pixels, slices=[pixels], array_size=1,
                full_size=(width, height), srgb=srgb, rsx_format=fmt, stored=stored, notes=notes,
                sampler=dict(wrap_s=desc.address & 0xF, wrap_t=(desc.address >> 8) & 0xF))


def header(desc, streamed):
    """The Textures tab's header facts of a descriptor."""
    width, height = (desc.width * 2, desc.height * 2) if streamed else (desc.width, desc.height)
    return dict(format=desc.format, rsx_format=desc.format, width=width, height=height, sd_width=desc.width,
                sd_height=desc.height, hd_width=desc.width * 2 if streamed else 0,
                hd_height=desc.height * 2 if streamed else 0, mips=desc.mips, linear=desc.linear,
                location=desc.location, srgb=desc.srgb, cubemap=desc.cubemap, array_size=1)


def resident_reader(main):
    """read(offset, length) over main.dat section 0x9650 (RSX main-memory texels)."""
    section = main.section(RESIDENT_TEXELS) if RESIDENT_TEXELS in main else None

    def read(offset, length):
        if section is None:
            raise ValueError('Texture in main memory, but main.dat has no section 0x9650')
        if offset + length > section.size:
            raise ValueError('Texture runs past main.dat section 0x9650')
        return bytes(main.data[section.offset + offset:section.offset + offset + length])
    return read


def unpack_descriptor(raw, ordinal=0, record=0):
    """A Descriptor from 32 big-endian bytes (tests and tools)."""
    offset, mips, word, address, c0, c1, flt, width, height, c3 = struct.unpack('>IHHIIIIHHI', raw)
    return Descriptor(ordinal, record, offset & 0x7FFFFFFF, max(1, mips), word, address, c0, c1, flt, width, height, c3)
