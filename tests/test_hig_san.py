"""Secret Agent Clank on PS2: the cooked scenes, clips and level scripts on built data.

The real disc (SAC_PS2_ISO) is read by the disc tests of ``test_hig_game``, ``test_hig_anim`` and ``test_hig_levels``.
"""
import struct
from types import SimpleNamespace
import unittest

import numpy as np

from nwo.games.hig import san, san_anim, san_level, san_scene


def unpack(operation, address, values, form):
    data = np.asarray(values).astype(form).tobytes()
    return struct.pack('<I', operation << 24 | len(values) << 16 | address) + data.ljust(-(-len(data) // 4) * 4, b'\0')


def part(data, palette=None):
    return san.SubMesh(0, 0, 0, len(data), palette)


CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]


class SceneTests(unittest.TestCase):
    def test_names_are_hashed_in_capitals(self):
        self.assertEqual(san.name_hash('ab'), 65 * 31 + 66)
        self.assertEqual(san.name_hash('Clank'), san.name_hash('CLANK'))

    def test_a_chunk_counts_its_own_size(self):
        data = b'AAAA' + struct.pack('<I', 6) + b'xy' + b'BBBB' + struct.pack('<I', 4)
        self.assertEqual(list(san.chunks(data, 0, len(data))), [('AAAA', 8, 10), ('BBBB', 18, 18)])
        with self.assertRaises(ValueError):
            list(san.chunks(data[:-4] + struct.pack('<I', 5), 0, len(data)))

    def test_other_files_raise(self):
        for data in (b'', b'FORM', b'FORM' + struct.pack('<I', 99) + b'PLAT'):
            with self.assertRaises(ValueError):
                san.read(data)

    def test_pictures(self):
        palette = bytes((255, 0, 0, 127, 0, 255, 0, 0)).ljust(64, b'\0')
        self.assertEqual(san.Picture('a', 2, 1, 4, b'\x10', palette).rgba().tolist(), [[[255, 0, 0, 255], [0, 255, 0, 0]]])
        palette = np.zeros((256, 4), np.uint8)
        palette[:, 0] = np.arange(256)
        shown = san.Picture('a', 4, 1, 8, bytes((0, 8, 16, 24)), palette.tobytes()).rgba()
        self.assertEqual(shown[0, :, 0].tolist(), [0, 16, 8, 24])   # the second and third row of eight are swapped

    def test_a_coloured_strip(self):
        uvs = [(4096, 1), (0, 4097), (0, 1), (0, 4096)]              # the fourth vertex draws nothing
        data = unpack(0x6C, 0, [(0, 0, 0, 0)], '<f4') + unpack(0x65, 2, uvs, '<i2')
        data += unpack(0x6E, 3, [(128, 64, 0, 128)] * 4, 'u1') + unpack(0x68, 4, CORNERS, '<f4')
        found = san.decode(data, part(data))
        self.assertEqual(found['faces'].tolist(), [[0, 1, 2]])
        np.testing.assert_allclose(found['positions'], CORNERS)
        np.testing.assert_allclose(found['uvs'][:2], [(1, 0), (0, 1)])
        np.testing.assert_allclose(found['colours'][0], (1, 0.5, 0, 1))
        self.assertIsNone(found['normals'])

    def test_a_skinned_strip(self):
        uvs = [(0, 0, 127 << 8), (0, 0, 127 << 8 | 4), (0, 0, 0)]    # a weight above four times the place in the palette
        extra = [(0, 0, 32767, 0), (0, 0, 32767, 0), (0, 0, 32767, 4)]
        data = unpack(0x6C, 0, [(0, 0, 0, 0)], '<f4') + unpack(0x69, 2, uvs, '<i2')
        data += unpack(0x6D, 3, extra, '<i2') + unpack(0x68, 4, CORNERS[:3], '<f4')
        found = san.decode(data, part(data, (7, 9)))
        self.assertEqual(found['faces'].tolist(), [[0, 1, 2]])
        self.assertEqual(found['joints'][:, :2].tolist(), [[7, 0], [9, 0], [0, 9]])
        np.testing.assert_allclose(found['weights'].sum(1), 256)
        np.testing.assert_allclose(found['normals'], [(0, 0, 1)] * 3)
        with self.assertRaisesRegex(ValueError, 'outside its palette'):
            san.decode(data, part(data, (7,)))

    def test_unknown_packets_raise(self):
        for data in (struct.pack('<I', 0x4A << 24), struct.pack('<I', 0x7F << 24 | 1 << 16), b''):
            with self.assertRaises(ValueError):
                san.decode(data, part(data))


class ClipTests(unittest.TestCase):
    BONES = (san.Bone('root', san.name_hash('root'), -1, np.eye(4)), san.Bone('arm', san.name_hash('arm'), 0, np.eye(4)))

    @staticmethod
    def build(kind, bone, what, keys, seconds=0.1):
        row = struct.pack('<5I', kind, 0, san.name_hash(bone), what, len(keys))
        return struct.pack('<BI2I', 1, 1, kind, len(keys)) + struct.pack('<IfI', 0, seconds, 1) + row + b''.join(keys)

    def test_positions_are_mixed_and_the_rest_keeps_the_bind_pose(self):
        data = self.build(san_anim.VECTOR, 'arm', san_anim.POSITION, [struct.pack('<4f', 0, 0, 0, 0), struct.pack('<4f', 0.1, 3, 0, 0)])
        turn, place, scale = san_anim.pose(data, san_anim.read(data), self.BONES, san_anim.rest(self.BONES))
        np.testing.assert_allclose(place[:, 1, 0], [0, 1, 2, 3], atol=1e-5)
        np.testing.assert_allclose(place[:, 0], 0)
        np.testing.assert_allclose(np.abs(turn[..., 3]), 1)
        np.testing.assert_allclose(scale, 1)

    def test_a_rotation_stores_three_of_its_four_values(self):
        half = round((0.5 + 1) / 2 * 65535)
        data = self.build(san_anim.QUATERNION, 'root', san_anim.ROTATION, [struct.pack('<4H', 0, half, half, half)])
        clip = san_anim.read(data)
        np.testing.assert_allclose(san_anim.keys(data, clip.streams[0])[1], [(0.5,) * 4], atol=1e-4)

    def test_damaged_clips_raise(self):
        data = self.build(san_anim.VECTOR, 'arm', san_anim.POSITION, [struct.pack('<4f', 0, 0, 0, 0)])
        for bad in (data[:-4], b'\x02' + data[1:], self.build(99, 'arm', san_anim.POSITION, [])):
            with self.assertRaises(ValueError):
                san_anim.read(bad)

    def test_the_table_gives_lengths_and_loops(self):
        row = bytearray(san_anim.RECORD)
        struct.pack_into('<fB', row, 0x28, 1.5, san_anim.LOOPS)
        self.assertEqual(san_anim.table(struct.pack('<3I', san_anim.FIRST, 0, 1) + row), [(1.5, True)])


class LevelTests(unittest.TestCase):
    @staticmethod
    def build_script(**values):
        """A script whose root holds one Fog element."""
        kinds = {int: (san_level.WHOLE, '<i'), float: (san_level.REAL, '<f'), tuple: (san_level.COLOUR, '4B')}
        root, child = san_level.HEAD, san_level.HEAD + 28
        below, names = child + 28, child + 32
        at, rows, body, types = names + 8 * len(values), b'', b'', 0
        for i, (name, value) in enumerate(values.items()):
            kind, form = kinds[type(value)]
            rows += struct.pack('<2I', san.name_hash(name), at + len(body))
            body += struct.pack(form, *(value if kind == san_level.COLOUR else (value,)))
            types |= kind << 4 * i
        return (b'XMLB'.ljust(root, b'\0') + struct.pack('<3I2H3I', san.name_hash('Level'), 0, 0, 1, 0, below, 0, 0) +
                struct.pack('<3I2H3I', san.name_hash('Fog'), 0, 0, 0, len(values), 0, names, types) + struct.pack('<I', child) + rows + body)

    def test_fog(self):
        values = dict(enable=1, NumPlanes=4, nearz=10.0, farz=50.0, color=(255, 0, 0, 64))
        found = san_level.fog(san_level.script(self.build_script(**values)))
        self.assertEqual(found, dict(colour=(1, 0, 0), near=10, far=50, planes=(4, 0.75)))
        for change in (dict(enable=0), dict(NumPlanes=0), dict(farz=5.0)):
            self.assertIsNone(san_level.fog(san_level.script(self.build_script(**{**values, **change}))))
        with self.assertRaises(ValueError):
            san_level.script(b'<xml>')
        shell = san_scene.haze(found)
        np.testing.assert_allclose(shell['colours'][0], (1, 0, 0, 1 - 0.75 ** 4))   # what four planes hide of the sky

    def test_a_program_names_the_models_of_its_classes(self):
        names, table = b'\0\0\0\0Crate\0\0\0', b''
        for kind, place in ((0x11111111, 4), (0x22222222, 0)):
            table += struct.pack('<4I', kind, 0, place, 0).ljust(san_level.ROW, b'\0')
        found = san_level.forms(names + table, {0x11111111, 0x22222222})
        self.assertEqual((found[0x11111111][:2], found[0x22222222][0]), (['Crate', ''], ''))
        with self.assertRaises(ValueError):
            san_level.forms(names + table, {0x11111111, 0x33333333})
        self.assertEqual(san_level.wad_name(b'\0Levels/L01/A.mb.wad\0Levels/l01/a.mb.wad'), 'levels/l01/a.mb.wad')
        with self.assertRaises(ValueError):
            san_level.wad_name(b'')

    def test_blend_modes_are_the_shared_ones(self):
        modes = [san_scene._Loader.blending(None, dict(blend=blend), None, None)['vertex_lit'] for blend in range(5)]
        self.assertEqual([m['blend'] for m in modes], [0, 0, 0, 1, 2])
        self.assertEqual([m['opaque'] for m in modes], [True, True, False, False, False])

    def test_only_what_the_level_starts_with_is_placed(self):
        rows = [SimpleNamespace(number=n, flags=flags, parent=parent) for n, flags, parent in ((1, 1, 0), (2, 0, 0), (3, 1, 1), (4, 1, 2))]
        self.assertEqual([row.number for row in san_level.shown(rows)], [1, 3])

    def test_light(self):
        scene = SimpleNamespace(lights=[SimpleNamespace(number=1, kind=san.AMBIENT, colour=(255, 0, 0, 255), intensity=0.5),
                                        SimpleNamespace(number=2, kind=san.DIRECTIONAL, colour=(255,) * 4, intensity=1.0)],
                                light_places=[SimpleNamespace(definition=n, flags=1, matrix=np.eye(4)) for n in (1, 2)])
        lights = san_level.light(scene)
        np.testing.assert_allclose(san_level.lit(np.array([(0.0, 0, 1), (0, 0, -1)]), np.eye(4) * 3, lights), [(1.25, 1, 1), (0.25, 0, 0)])


if __name__ == '__main__':
    unittest.main()
