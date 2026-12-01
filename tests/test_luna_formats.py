"""PS3 Luna-engine readers on hand-built bytes: PSARC, IGHW, PARAM.SFO, vertex and texture decoding."""
import hashlib
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from nwo.games.luna import geometry, texture
from nwo.games.luna.ighw import Ighw
from nwo.games.luna.layout import locate, read_sfo
from nwo.games.luna.psarc import Psarc, PsarcError


def build_psarc(files, block_size=0x10000, compress=True, flags=0):
    """PSARC bytes holding {path: data}, entry 0 being the manifest."""
    names = list(files)
    payloads = ['\n'.join(names).encode()] + [files[n] for n in names]
    width = 2 if block_size <= 0x10000 else 3 if block_size <= 0x1000000 else 4
    entry_size = 30
    blocks, entries, body = [], [], b''
    for data in payloads:
        first = len(blocks)
        offset = len(body)
        for start in range(0, max(len(data), 1), block_size):
            raw = data[start:start + block_size]
            packed = zlib.compress(raw) if compress else raw
            if not compress or len(packed) >= len(raw):
                packed = raw
            body += packed
            blocks.append(0 if len(packed) == block_size else len(packed))
        entries.append((first, len(data), offset))
    toc_length = 32 + len(entries) * entry_size + len(blocks) * width
    toc = b''
    for first, size, offset in entries:
        toc += hashlib.md5(b'x').digest() + struct.pack('>I', first) + size.to_bytes(5, 'big') + \
            (offset + toc_length).to_bytes(5, 'big')
    toc += b''.join(b.to_bytes(width, 'big') for b in blocks)
    header = struct.pack('>4sHH4sIIIII', b'PSAR', 1, 3, b'zlib', toc_length, entry_size, len(entries), block_size, flags)
    return header + toc + body


def build_ighw(sections, version=(1, 1), endian='>'):
    """IGHW bytes with {id: (data, count, length)}; data is placed after the table."""
    table_at = 0x20 if version == (1, 1) else 0x10
    data_at = table_at + 16 * len(sections)
    rows, body = b'', b''
    for sid, (data, count, length) in sections.items():
        rows += struct.pack(endian + '4I', sid, data_at + len(body), count, length)
        body += data
    magic = b'IGHW' if endian == '>' else b'WHGI'
    header = magic + struct.pack(endian + 'HH', *version) + struct.pack(endian + 'I', len(sections))
    header = header.ljust(table_at, b'\0')
    return header + rows + body


class PsarcTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _archive(self, files, **kwargs):
        path = Path(self.tmp.name) / f'a{len(list(Path(self.tmp.name).iterdir()))}.psarc'
        path.write_bytes(build_psarc(files, **kwargs))
        archive = Psarc(path)
        self.addCleanup(archive.close)
        return archive

    def test_reads_whole_files_and_ranges_across_blocks(self):
        data = bytes(range(256)) * 700   # 179,200 bytes: three 64 KiB blocks
        archive = self._archive({'/built/levels/x/main.dat': data, '/a.txt': b'hello'})
        self.assertEqual(archive.names, ['/built/levels/x/main.dat', '/a.txt'])
        self.assertEqual(archive.read('/built/levels/x/main.dat'), data)
        self.assertEqual(archive.read('main.dat', 65530, 20), data[65530:65550])   # a bare name finds its path
        self.assertEqual(archive.read('/a.txt'), b'hello')

    def test_raw_blocks_and_wider_block_tables(self):
        data = np.random.default_rng(1).integers(0, 256, 300_000, np.uint8).tobytes()   # does not compress
        for block_size in (0x10000, 0x20000):
            archive = self._archive({'/r.bin': data}, block_size=block_size)
            self.assertEqual(archive.read('/r.bin', 123_456, 99_999), data[123_456:123_456 + 99_999])

    def test_bad_magic_and_out_of_range_reads_are_refused(self):
        bad = Path(self.tmp.name) / 'bad.psarc'
        bad.write_bytes(b'NOPE' + b'\0' * 64)
        with self.assertRaises(PsarcError):
            Psarc(bad)
        archive = self._archive({'/a': b'abc'})
        with self.assertRaises(PsarcError):
            archive.read('/a', 2, 5)
        with self.assertRaises(KeyError):
            archive.read('/missing')


class IghwTests(unittest.TestCase):
    def test_versions_and_byte_orders(self):
        for version in ((1, 1), (0, 2)):
            for endian in ('>', '<'):
                records = struct.pack(endian + '4I', 1, 2, 3, 4)
                blob = build_ighw({0x5200: (records, 0x10000002, 8), 0x9650: (b'xyz', 1, 3)}, version, endian)
                file = Ighw(blob)
                self.assertEqual(file.endian, endian)
                section = file.section(0x5200)
                self.assertEqual((section.count, section.length, section.flagged), (2, 8, True))
                self.assertEqual(file.unpack('4I', section.offset), (1, 2, 3, 4))
                self.assertEqual(bytes(file.bytes(0x9650)), b'xyz')
                self.assertEqual(file.records(0x5200, 8), (section.offset, 2))
                with self.assertRaises(ValueError):
                    file.records(0x5200, 16)

    def test_not_an_ighw_file(self):
        with self.assertRaises(ValueError):
            Ighw(b'IGHX' + b'\0' * 60)


class LayoutTests(unittest.TestCase):
    def test_param_sfo_and_title_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'dev_hdd0' / 'game' / 'NPUA80965'
            (root / 'USRDIR' / 'packed' / 'levels' / 'cobalia').mkdir(parents=True)
            (root / 'USRDIR' / 'packed' / 'levels' / 'cobalia' / 'level_cached.psarc').write_bytes(b'')
            (root / 'PARAM.SFO').write_bytes(build_sfo({'TITLE': 'Ratchet and Clank® Future: Tools of Destruction™',
                                                        'TITLE_ID': 'NPUA80965'}))
            self.assertEqual(read_sfo(root / 'PARAM.SFO')['TITLE_ID'], 'NPUA80965')
            for picked in (root, root / 'USRDIR'):
                title = locate(picked)
                self.assertEqual((title.title_id, title.levels), ('NPUA80965', ('cobalia',)))
                self.assertEqual(title.title, 'Ratchet and Clank Future: Tools of Destruction')
            self.assertIsNone(locate(Path(tmp)))


def build_sfo(values):
    keys = b''.join(k.encode() + b'\0' for k in values)
    data, rows, key_at = b'', b'', 0
    for key, value in values.items():
        raw = value.encode() + b'\0'
        rows += struct.pack('<HHIII', key_at, 0x0204, len(raw), len(raw), len(data))
        key_at += len(key) + 1
        data += raw
    key_table = 20 + len(rows)
    data_table = key_table + len(keys)
    return b'\0PSF' + struct.pack('<IIII', 0x101, key_table, data_table, len(values)) + rows + keys + data


class VertexTests(unittest.TestCase):
    def test_packed_vectors_are_signed_11_11_10(self):
        def word(x, y, z):
            return (x & 0x7FF) | ((y & 0x7FF) << 11) | ((z & 0x3FF) << 22)
        v = geometry.packed_vectors([word(1023, 0, 0), word(0, -1023, 0), word(0, 0, 511), word(0, 0, -511)])
        np.testing.assert_allclose(v, [[1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])

    def test_vertex_records_are_big_endian(self):
        raw = struct.pack('>3hh2eII', 100, -200, 300, 7, 0.25, 0.5, 0, 0)
        record = np.frombuffer(raw, geometry.FORMAT0)
        self.assertEqual(record['xyz'].tolist(), [[100, -200, 300]])
        np.testing.assert_allclose(geometry.uvs_of(record), [[0.25, 0.5]])

    def test_triangle_lists_are_checked(self):
        self.assertEqual(geometry.triangles([0, 1, 2], 3, 'm').tolist(), [[0, 1, 2]])
        for bad in ([0, 1], [0, 1, 3]):
            with self.assertRaises(ValueError):
                geometry.triangles(bad, 3, 'm')


class TextureTests(unittest.TestCase):
    def test_morton_order_inverts_the_rsx_swizzle(self):
        # 4x2: x and y bits interleave from the low bit while both sides last, then the wider side's bits follow.
        np.testing.assert_array_equal(texture.morton_order(4, 2), [0, 1, 4, 5, 2, 3, 6, 7])
        swizzled = bytes([0, 1, 4, 5, 2, 3, 6, 7])
        self.assertEqual(texture.deswizzle(swizzled, 4, 2, 1), bytes(range(8)))

    def test_sixteen_bit_formats_and_the_control1_remap(self):
        argb = texture.physical_argb('A1R5G5B5', struct.pack('>H', 0b1_11111_00000_10000), 1, 1)
        self.assertEqual(argb.tolist(), [[255, 255, 0, 132]])
        identity = texture.unpack_descriptor(struct.pack('>IHHIIIIHHI', 0, 1, 0x8501, 0, 0, 0xAAE4, 0, 1, 1, 0)).remap
        self.assertEqual(texture.remapped_rgba(np.array([[10, 20, 30, 40]], np.uint8), identity), bytes([20, 30, 40, 10]))
        # 0x6AE0, a DXT5 normal map's map: R <- A, G <- G, B = 1, A <- A.
        normal = texture.unpack_descriptor(struct.pack('>IHHIIIIHHI', 0, 1, 0x8801, 0, 0, 0x6AE0, 0, 4, 4, 0)).remap
        self.assertEqual(texture.remapped_rgba(np.array([[200, 1, 120, 9]], np.uint8), normal), bytes([200, 120, 255, 200]))

    def test_descriptor_fields(self):
        raw = struct.pack('>IHHIIIIHHI', 0x80001000, 9, (0x86 << 8) | 1, 0x00100000 | (1 << 20), 0, 0xA9E4, 0, 256, 128, 0)
        desc = texture.unpack_descriptor(raw)
        self.assertEqual((desc.offset, desc.format, desc.location, desc.linear), (0x1000, 'DXT1', 'local', False))
        self.assertEqual(texture.mip_bytes('DXT1', 256, 128), 64 * 32 * 8)
        self.assertFalse(desc.srgb)

    def test_decode_reads_the_streamed_top_mip_at_twice_the_size(self):
        desc = texture.unpack_descriptor(struct.pack('>IHHIIIIHHI', 0, 1, (0x85 << 8) | 1, 0, 0, 0xAAE4, 0, 1, 1, 0))
        stored = {'textures.dat': bytes([255, 1, 2, 3]), 'texstream.dat': bytes([255, 9, 9, 9]) * 4}

        def level_read(name, offset, length):
            return stored[name][offset:offset + length]
        self.assertEqual(texture.decode(desc, level_read, None)['pixels'], bytes([1, 2, 3, 255]))
        hd = texture.decode(desc, level_read, (0, 0x80))
        self.assertEqual((hd['width'], hd['height'], hd['pixels'][:4]), (2, 2, bytes([9, 9, 9, 255])))
        with self.assertRaises(ValueError):
            texture.decode(desc, level_read, (0, 8))   # the allocation is too small for the mip


if __name__ == '__main__':
    unittest.main()
