"""The PS2 games: the formats on built data, detection through the game seam, and reads of the real discs.

The real-disc tests read RAC1_ISO, RAC2_ISO, RAC3_ISO and RAC4_ISO (disc images of Ratchet & Clank, Going Commando, Up Your
Arsenal and Deadlocked) and skip without them. They decode one level's classes; ``python -m nwo.games.ps2.inspect`` checks a
whole disc.
"""
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nwo import games
from nwo.games.ps2 import disc, gs, level, mesh, moby, static, wad

ISOS = {game: os.environ.get(f'{game.upper()}_ISO', '') for game in ('rac1', 'rac2', 'rac3', 'rac4')}


def build_iso(path, serial, volume='TEST'):
    """An ISO 9660 image with nothing but a SYSTEM.CNF that boots ``serial``."""
    cnf = f'BOOT2 = cdrom0:\\{serial};1\r\nVER = 1.00\r\n'.encode()
    name = b'SYSTEM.CNF;1'
    record = bytearray(33 + len(name) + (len(name) + 1) % 2)
    record[0] = len(record)
    struct.pack_into('<I', record, 2, 19)
    struct.pack_into('<I', record, 10, len(cnf))
    record[32] = len(name)
    record[33:33 + len(name)] = name
    sector = bytearray(2048)
    sector[:6] = b'\x01CD001'
    sector[40:72] = volume.encode().ljust(32)
    struct.pack_into('<I', sector, 156 + 2, 18)
    struct.pack_into('<I', sector, 156 + 10, 2048)
    path.write_bytes(bytes(16 * 2048) + bytes(sector) + bytes(2048) + bytes(record).ljust(2048, b'\0') + cnf.ljust(2048, b'\0'))


def packed(body):
    return b'WAD' + struct.pack('<I', 16 + len(body)) + bytes(9) + body


class WadTests(unittest.TestCase):
    def test_literals_and_an_overlapping_match(self):
        # 4 literals (flag 1), then a little match: size 4, distance 2, no literals after it.
        self.assertEqual(wad.unpack(packed(bytes([1]) + b'abcd' + bytes([0x40 | 1 << 5 | 1 << 2, 0]))), b'abcdcdcd')

    def test_a_match_carries_up_to_three_literals(self):
        self.assertEqual(wad.unpack(packed(bytes([1]) + b'abcd' + bytes([0x40 | 3 << 2 | 2, 0]) + b'xy')), b'abcdabcxy')

    def test_padding_skips_to_the_next_block(self):
        body = bytes([1]) + b'abcd' + bytes([0x12, 0, 0])
        self.assertEqual(wad.unpack(packed(body.ljust(0x1000, b'\xEE') + bytes([1]) + b'efgh')), b'abcdefgh')

    def test_plain_data_passes_and_bad_streams_raise(self):
        self.assertEqual(wad.unpack(b'plain'), b'plain')
        with self.assertRaises(ValueError):
            wad.unpack(packed(bytes([0x40, 9])))   # a match before the start
        with self.assertRaises(ValueError):
            wad.unpack(packed(b'\x01abcd')[:-2])   # truncated


class PictureTests(unittest.TestCase):
    def test_palette_order_and_alpha(self):
        palette = bytearray(1024)
        palette[16 * 4:16 * 4 + 4] = bytes([10, 20, 30, 0x80])   # index 8 reads entry 16
        rgba = gs.picture(2, 1, bytes([8, 0]), bytes(palette)).rgba()
        self.assertEqual(rgba[0, 0].tolist(), [10, 20, 30, 255])
        self.assertEqual(rgba[0, 1].tolist(), [0, 0, 0, 0])

    def test_block_order_is_a_permutation(self):
        for size in ((32, 32), (64, 32), (128, 128)):
            order = gs.block_order(*size)
            self.assertEqual(sorted(order.tolist()), list(range(size[0] * size[1])))
            self.assertNotEqual(order.tolist(), sorted(order.tolist()))


class ClassTests(unittest.TestCase):
    @staticmethod
    def skeleton_class(later, words):
        """A two-joint class whose child is turned a quarter about Z and sits at (0, 1024, 0) of its parent."""
        head = bytearray(0x48)
        head[8] = 2
        struct.pack_into('<2i', head, 0x14, 0x48, 0x48 + 128)
        struct.pack_into('<f', head, 0x24, 1.0)
        bind = np.array([[0, -1, 0, 0], [1, 0, 0, 1024], [0, 0, 1, 0], [0, 0, 0, 1]], np.float64)
        rows = [np.eye(4), np.linalg.inv(bind)]
        stored = b''.join((m[:3] if later else m.T).astype('<f4').tobytes() for m in rows).ljust(128, b'\0')
        common = struct.pack('<3fI', 0, 0, 0, words[0]) + struct.pack('<3fI', 0, 1024, 0, words[1])
        return bytes(head) + stored + common

    def test_both_skeleton_layouts_give_the_same_binds(self):
        first = moby.skeleton(self.skeleton_class(False, (0, moby.SCRATCHPAD)), 'rac1')
        later = moby.skeleton(self.skeleton_class(True, (moby.NO_PARENT, 0)), 'rac4')
        left_over = moby.skeleton(self.skeleton_class(False, (0, moby.SCRATCHPAD)), 'rac4')   # Deadlocked class 4232
        for found in (first, later, left_over):
            self.assertEqual([j['parent'] for j in found['joints']], [-1, 0])
            np.testing.assert_allclose(found['binds'][1][:3, 3], mesh.to_y_up([(0, 1, 0)])[0], atol=1e-6)
            np.testing.assert_allclose(found['binds'][1], first['binds'][1], atol=1e-6)

    def test_axes_are_a_rotation(self):
        self.assertAlmostEqual(np.linalg.det(mesh.to_y_up(np.eye(3))), 1.0)
        self.assertEqual(mesh.to_y_up([(0, 0, 1)])[0].tolist(), [0, 1, 0])

    def test_short_classes_raise(self):
        for read in (lambda: moby.header(b'\0' * 8), lambda: static.tie(b'\0' * 8, 'rac1'), lambda: static.shrub(b'\0' * 8, 'rac1')):
            with self.assertRaises(ValueError):
                read()

    def test_copies_of_a_picture_are_alike_within_its_quantisation(self):
        from nwo.games.ps2.source import alike, signature

        def flat(value):
            return signature(gs.picture(32, 32, bytes(1024), bytes([value, value, value, 0x80]) * 256))
        self.assertTrue(alike([flat(100), None], [flat(108), None]))
        self.assertFalse(alike([flat(100)], [flat(180)]))
        self.assertFalse(alike([flat(100), None], [flat(100), flat(100)]))


class SeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_the_boot_file_picks_the_game(self):
        for serial, game in (('SCUS_971.99', games.RAC1), ('SCES_516.07', games.RAC2), ('SCUS_973.53', games.RAC3),
                             ('SCUS_974.65', games.RAC4)):
            image = self.root / serial / 'game.iso'
            image.parent.mkdir()
            build_iso(image, serial)
            self.assertIs(games.detect(image), game)
            self.assertIs(games.detect(image.parent), game)

    def test_a_folder_of_several_discs_asks_for_one(self):
        build_iso(self.root / 'one.iso', 'SCUS_971.99')
        build_iso(self.root / 'three.iso', 'SCUS_973.53')
        with self.assertRaisesRegex(ValueError, 'more than one disc image'):
            games.detect(self.root)
        self.assertIs(games.detect(self.root / 'three.iso'), games.RAC3)

    def test_other_discs_and_files_are_not_these_games(self):
        build_iso(self.root / 'other.iso', 'SLUS_000.01')
        (self.root / 'junk.iso').write_bytes(b'junk')
        for name in ('other.iso', 'junk.iso'):
            self.assertIsNone(disc.identify_path(self.root / name))
            with self.assertRaises(ValueError):
                games.detect(self.root / name)

    def test_the_output_of_an_image_is_not_beside_it(self):
        build_iso(self.root / 'one.iso', 'SCUS_971.99')
        self.assertNotIn(self.root, games.RAC1.default_output(self.root / 'one.iso').parents)

    def test_records(self):
        for game in (games.RAC1, games.RAC2, games.RAC3, games.RAC4):
            self.assertEqual(game.capabilities, {'models', 'textures', 'export', 'animation', 'levels', 'merge_normals', 'vertex_light'})
            self.assertTrue(game.has_animation_library())
            self.assertIn('PS2 preview', game.material_rules(None, [dict(path='materials/untextured')])
                          ['materials/untextured']['native_limitations'][0])


class DiscTests(unittest.TestCase):
    LEVELS = {'rac1': 19, 'rac2': 27, 'rac3': 51, 'rac4': 47}

    def check(self, game):
        if not Path(ISOS[game] or '\0').is_file():
            self.skipTest(f'{game.upper()}_ISO is not set')
        opened = disc.Disc(ISOS[game])
        self.addCleanup(opened.close)
        self.assertEqual((opened.game, len(opened.levels)), (game, self.LEVELS[game]))
        core = level.Level(opened, opened.levels[1].number)
        ratchet = next(core.block(start) for number, start, _w, _s in core.classes('moby') if start > 0 and moby.header(
            core.block(start))['joints'] > 20)
        skeleton = moby.skeleton(ratchet, game)
        rest = [np.linalg.inv(skeleton['binds'][j['parent']]) @ skeleton['binds'][j['index']] for j in skeleton['joints']
                if j['parent'] >= 0]
        off = [np.abs(m[:3, 3] - skeleton['rest'][j['index']]).max() for m, j in zip(
            rest, [j for j in skeleton['joints'] if j['parent'] >= 0])]
        self.assertLess(np.median(off), 1e-3)
        for kind in ('moby', 'tie', 'shrub'):
            rows = [row for row in core.classes(kind) if row[1] > 0]
            self.assertTrue(rows)
            for _number, start, _word, _slots in rows[:25]:
                if kind == 'moby':
                    moby.parts(core.block(start), game)
                else:
                    self.assertTrue(getattr(static, kind)(core.block(start), game)[0])
            self.assertTrue(any(core.texture(kind, i) is not None for i in range(core.texture_count(kind))))

    def test_ratchet_and_clank(self):
        self.check('rac1')

    def test_going_commando(self):
        self.check('rac2')

    def test_the_glass_of_the_maktar_resorts_pads_glows(self):
        if not Path(ISOS['rac2'] or '\0').is_file():
            self.skipTest('RAC2_ISO is not set')
        opened = disc.Disc(ISOS['rac2'])
        self.addCleanup(opened.close)
        core = level.Level(opened, 2)
        starts = {number: start for number, start, _w, _s in core.classes('moby') if start > 0}
        glass, marker = ([part for part in moby.parts(core.block(starts[number]), 'rac2')[0] if part['role'] == 'body'][0] for number in (3093, 2735))
        self.assertTrue(glass['glow'][0].any())
        self.assertTrue(any(glass['glow'][1]))
        self.assertNotIn('glow', marker)

    def test_up_your_arsenal(self):
        self.check('rac3')

    def test_deadlocked(self):
        self.check('rac4')


if __name__ == '__main__':
    unittest.main()
