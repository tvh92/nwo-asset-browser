"""OpenGOAL's level files (FR3) and their draw modes, on built data and on the files of an install.

The real-file tests read JAK1_OPENGOAL, the data folder of Jak 1 in an OpenGOAL install (<install>/active/jak1/data), and skip
without it.
"""
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from nwo.games.jak import draw_mode, fr3

DATA = os.environ.get('JAK1_OPENGOAL')
R = fr3.RESTART
MODE = 0x1 | 2 << 1 | 1 << 6 | 1 << 7 | 0x26 << 8 | 2 << 16 | 1 << 18 | 1 << 19 | 1 << 28 | 1 << 29   # an ordinary cut-out surface

try:
    zstd = fr3._zstd()
except ImportError:
    zstd = None


def count(n):
    return struct.pack('<Q', n)


def vector(dtype, *rows):
    return count(len(rows)) + np.array(list(rows), dtype).tobytes()


def text(value):
    return count(len(value)) + value.encode()


def colours(n):
    """n colours of which palette p, colour c is (p, c, 7, 128)."""
    blocks = b''.join(bytes((p, 4 * b + c, 7, 128)) for b in range((n + 3) // 4) for p in range(8) for c in range(4))
    return count(len(blocks)) + blocks + struct.pack('<I', n)


BVH = struct.pack('<4H?', 1, 2, 0, 1, True) + vector(fr3.VIS_NODE, ((0, 0, 0, 9), 1, 0, 1, 0))


def strip_draw(runs, plain, groups, tris, texture=0):
    return struct.pack('<Ii', MODE, texture) + vector(fr3.RUN, *runs) + vector('<u4', *plain) + vector(fr3.VIS_GROUP, *groups) \
        + struct.pack('<I', tris)


def tfrag():
    draw = strip_draw([(0, 4)], [1, 2, 3, R], [(5, 2, 0, 0), (4, 1, 1, 0)], 3)
    vertices = [((0, 0, 0), 0, (1024, -512), 0), ((65535, 0, 0), 0, (0, 0), 1), ((0, 0, 65535), 0, (0, 0), 2), ((1, 2, 3), 1, (0, 0), 4)]
    return struct.pack('<I', 1) + count(1) + draw + vector(fr3.TFRAG_VERTEX, *vertices) \
        + count(2) + struct.pack('<6H', 300, 300, 300, 301, 300, 299) + colours(5) + BVH + b'\1'


def matrix(*place, turn=False, scale=1.0):
    out = np.eye(4) * scale
    if turn:
        out[:2, :2] = [[0, scale], [-scale, 0]]   # x to y
    out[3] = *place, 1
    return out.tolist()


def tie():
    plain, shine = strip_draw([(0, 3)], [], [(4, 1, 0, 1)], 1), strip_draw([(3, 3)], [], [(4, 1, 0, 1)], 1, texture=-2)
    wind = struct.pack('<Ii', MODE, 0) + vector('<u4', 6, 7, 8, R, 6, 7, 8, 6, R) + vector(fr3.WIND_GROUP, (4, 1, 0), (5, 0, 0)) \
        + struct.pack('<I', 3)
    piece = [((1, 0, 0), (0.5, 2), (100, 0, 0), (1, 2, 3, 4)), ((0, 1, 0), (0, 0), (0, 50, 0), (0, 0, 0, 0)), ((0, 0, 0), (0, 0), (0, 0, -127), (0, 0, 0, 0))]
    return count(2) + plain + shine + struct.pack('<10I', 0, 1, 1, 1, 1, 1, 1, 2, 2, 2) + count(1) + wind \
        + vector(fr3.WIND_INSTANCE, (matrix(5, 0, 0), 3, 0.5), (matrix(6, 0, 0), 4, 0.25)) + vector('<u2', *range(9)) \
        + count(1) + np.array(matrix(10, 20, 30, turn=True, scale=2), '<f4').tobytes() \
        + vector(fr3.TIE_GROUP, (0, 0, 3, 1), (0, 0, 3, 0), (-1, 0, 3, 0)) + vector(fr3.TIE_VERTEX, *piece) + colours(9) + BVH \
        + b'\1\0' + count(1) + text('hut')


def shrub():
    draw = struct.pack('<5IH', MODE, 0, 1, 4, 4, 0)
    return colours(3) + vector('<u4', 0, 1, 2, R, 3, 4, 5, R) + count(1) + np.array(matrix(1, 2, 3), '<f4').tobytes() \
        + vector(fr3.SHRUB_GROUP, (0, 0, 3, 2), (0, 0, 3, 1)) \
        + vector(fr3.SHRUB_VERTEX, ((0, 0, 0), (4096, 0), (9, 8, 7)), ((1, 0, 0), (0, 0), (0, 0, 0)), ((0, 1, 0), (0, 0), (0, 0, 0))) \
        + struct.pack('<I', 6) + count(1) + draw + b'\0' + count(0)


def merc():
    def draw(first, n, no_strip=False, texture=0):
        return struct.pack('<IiBIII?', MODE, texture, fr3.NO_EYE, first, n, 1, no_strip)
    zero = (0.0,)
    vertices = [(place, *zero, (0, 0, 1), *zero, (1, 0, 0), *zero, (0, 0), (128,) * 4, (1, 0, 0)) for place in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0))]
    effect = count(2) + draw(0, 9) + draw(9, 3, no_strip=True) + count(0) + count(0) + vector(fr3.MERC_VERTEX) + vector('<u2') + vector('u1') \
        + struct.pack('<I', 0) + count(1) + bytes(32) + vector('<u4', R, 0) + struct.pack('<II??', MODE, 0, True, False)
    # A strip that faces the normals, one that faces away, a list.
    return count(1) + text('crate-lod0') + count(1) + effect + struct.pack('<IIIff', 2, 3, 0, 1.0, 1.0) \
        + vector('<u4', 0, 1, 2, 3, R, 0, 2, 1, R, 0, 2, 1) + vector(fr3.MERC_VERTEX, *vertices)


def level(version=44, end=None):
    texture = struct.pack('<HHI', 2, 1, 0x50003) + count(2) + bytes((1, 2, 3, 128, 4, 5, 6, 0)) + text('grass') + text('vi1-pris') + b'\1'
    paletted = struct.pack('<HHI', 1, 2, 7) + vector('u1', 3, 4) + bytes(range(256)) * 4 + text('flag') + text('page') + count(1) + text('ctyport')
    hfrag = vector(fr3.HFRAG_VERTEX) + count(0) + vector(fr3.HFRAG_CORNER) + count(0) + colours(0) + struct.pack('<4i2I', *[0] * 6)
    collision = vector(fr3.COLLISION_VERTEX, *[((i, 0, 0), 0, (0, 32767, 0), 0, 5) for i in range(3)])
    return b''.join([struct.pack('<H', version), text('village'), count(1), texture, count(1), paletted, count(1), tfrag(), count(0), count(0),
                     count(1), tie(), count(0), count(0), count(0), count(1), shrub(), hfrag, collision, merc(),
                     struct.pack('<H', version if end is None else end)])


class DrawModeTests(unittest.TestCase):
    def test_fields(self):
        mode = draw_mode.decode(MODE)
        self.assertTrue(mode.depth_write and mode.depth_enabled and mode.filtered and mode.texture_alpha and mode.alpha_test_enabled and mode.fog)
        self.assertFalse(mode.clamp_s or mode.clamp_t or mode.blend_enabled or mode.decal)
        self.assertEqual((mode.depth_test, mode.alpha_test, mode.alpha_ref, mode.alpha_fail),
                         (draw_mode.DepthTest.GEQUAL, draw_mode.AlphaTest.GEQUAL, 0x26, draw_mode.AlphaFail.KEEP))

    def test_every_bit_has_one_field(self):
        base = draw_mode.decode(1 << 18)
        for bit, name in {0: 'depth_write', 5: 'clamp_s', 6: 'filtered', 7: 'texture_alpha', 19: 'depth_enabled', 20: 'blend_enabled',
                          23: 'clamp_t', 28: 'decal', 29: 'fog'}.items():
            mode = draw_mode.decode(1 << 18 | 1 << bit)
            changed = [key for key in vars(base) if key != 'value' and getattr(mode, key) != getattr(base, key)]
            self.assertEqual(changed, [name], bit)
        self.assertEqual(draw_mode.decode(5 << 24).blend, draw_mode.Blend.ZERO_SRC_SRC_DST)
        self.assertEqual(draw_mode.decode(1 << 21).alpha_fail, draw_mode.AlphaFail.FB_ONLY)

    def test_modes_with_bits_never_set(self):
        self.assertIsNone(draw_mode.decode(0xFFFFFFFF))
        shine = draw_mode.decode(0xFFFBFFFD)   # an environment map's: its alpha test is off and its field means nothing
        self.assertEqual((shine.alpha_test, shine.blend, shine.decal), (draw_mode.AlphaTest.ALWAYS, draw_mode.Blend.SRC_0_DST_DST, False))
        with self.assertRaises(ValueError):
            draw_mode.decode(1 << 18 | 3 << 16)


class TriangleTests(unittest.TestCase):
    def test_strips_face_one_way_and_restart(self):
        found, last = fr3.triangles([0, 1, 2, 3, R, 4, 5, R, R, 6, 7, 8, 9])
        self.assertEqual(found.tolist(), [[0, 1, 2], [2, 1, 3], [6, 7, 8], [8, 7, 9]])
        self.assertEqual(last.tolist(), [2, 3, 11, 12])

    def test_lists(self):
        self.assertEqual(fr3.triangles([0, 1, 2, 3, 4, 5, 6], strips=False)[0].tolist(), [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(fr3.triangles([0, 1, R, 2, 3, 4], strips=False)[0].tolist(), [[2, 3, 4]])

    def test_too_short(self):
        for indices in ([], [R], [1, 2]):
            for strips in (True, False):
                self.assertEqual(fr3.triangles(indices, strips)[0].shape, (0, 3))


class LevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.level = fr3.parse(level())

    def test_textures(self):
        texture, paletted = self.level.textures[0], self.level.index_textures[0]
        self.assertEqual((self.level.name, texture.name, texture.page, texture.id, texture.pool), ('village', 'grass', 'vi1-pris', 0x50003, True))
        self.assertEqual(texture.pixels.tolist(), [[[1, 2, 3, 128], [4, 5, 6, 0]]])
        self.assertEqual((paletted.name, paletted.pixels.tolist(), paletted.levels), ('flag', [[3], [4]], ['ctyport']))

    def test_terrain(self):
        tree = self.level.tfrag[0][0]
        vertices = tree.vertices()
        self.assertEqual((tree.kind, tree.bvh.only_children, tree.bvh.nodes['sphere'][0, 3]), ('trans', True, 9))
        # Clusters are 40 m wide and count from -12000 m.
        np.testing.assert_allclose(vertices.position[:3] / fr3.METRE, [[0, 0, 0], [40, 0, 0], [0, 0, 40]], atol=1e-3)
        np.testing.assert_allclose(vertices.position[3] / fr3.METRE, [40, 0, -40], atol=2e-3)
        self.assertEqual(vertices.uv[0].tolist(), [1, -0.5])
        found, group = tree.triangles(tree.draws[0])
        self.assertEqual((found.tolist(), group.tolist()), ([[0, 1, 2], [2, 1, 3], [1, 2, 3]], [0, 0, 1]))

    def test_colours_by_palette(self):
        colour = self.level.tfrag[0][0].colours
        self.assertEqual(colour.shape, (8, 5, 4))
        self.assertEqual((colour[0, 0].tolist(), colour[7, 4].tolist(), colour[2, 3].tolist()), ([0, 0, 7, 128], [7, 4, 7, 128], [2, 3, 7, 128]))

    def test_pieces(self):
        tree = self.level.tie[0][0]
        vertices = tree.vertices()
        self.assertEqual(vertices.position[[0, 1, 2, 3, 6]].tolist(), [[10, 22, 30], [8, 20, 30], [10, 20, 30], [10, 22, 30], [1, 0, 0]])
        self.assertEqual((vertices.colour.tolist(), vertices.uv[0].tolist(), vertices.rgba[0].tolist()), (list(range(9)), [0.5, 2], [1, 2, 3, 4]))
        # Turned without the matrix's scale, times 4 as 10-bit integers; none in the second group; doubled where not placed.
        np.testing.assert_allclose(vertices.normal[[0, 1, 2, 3, 6]] * 511, [[0, 400, 0], [-200, 0, 0], [0, 0, -508], [0, 0, 0], [200, 0, 0]], atol=1.01)
        self.assertEqual([len(tree.category(name)) for name in fr3.TIE_CATEGORIES], [1, 0, 0, 0, 0, 0, 1, 0, 0])
        self.assertEqual((tree.category('normal-envmap-second')[0].texture, tree.names), (-2, ['hut']))

    def test_pieces_in_the_wind(self):
        tree = self.level.tie[0][0]
        found, instance = tree.wind_draws[0].triangles()
        self.assertEqual((found.tolist(), instance.tolist()), ([[6, 7, 8], [6, 7, 8], [8, 7, 6]], [1, 0, 0]))
        self.assertEqual(tree.wind_instances['stiffness'].tolist(), [0.5, 0.25])

    def test_foliage(self):
        tree = self.level.shrub[0]
        vertices = tree.vertices()
        self.assertEqual((vertices.position[4].tolist(), vertices.colour.tolist()), ([2, 2, 3], [2, 2, 2, 1, 1, 1]))
        self.assertEqual((vertices.uv[0].tolist(), vertices.rgba[0].tolist()), ([1, 0], [9, 8, 7]))
        self.assertEqual(tree.triangles(tree.draws[0]).tolist(), [[3, 4, 5]])

    def test_characters_face_their_normals(self):
        merc, model = self.level.merc, self.level.merc.models[0]
        strips, lists = model.effects[0].draws
        self.assertEqual((model.name, model.max_bones, model.effects[0].envmap, model.effects[0].has_moving), ('crate-lod0', 3, True, False))
        self.assertEqual(merc.triangles(strips).tolist(), [[0, 1, 2], [2, 1, 3], [2, 0, 1]])
        self.assertEqual(merc.triangles(lists).tolist(), [[0, 2, 1]])

    def test_collision(self):
        self.assertEqual((self.level.collision['position'][2].tolist(), self.level.collision['pat'].tolist()), ([2, 0, 0], [5] * 3))

    def test_other_versions_are_named(self):
        with self.assertRaisesRegex(fr3.UnsupportedVersion, 'version 45; supported: 44'):
            fr3.parse(level(version=45))
        with self.assertRaisesRegex(ValueError, 'does not end with its version'):
            fr3.parse(level(end=43))

    def test_every_cut_is_noticed(self):
        data = level()
        for end in range(len(data)):
            with self.assertRaises(ValueError, msg=end):
                fr3.parse(data[:end])
        with self.assertRaises(ValueError):
            fr3.parse(data + b'\0')


class FileTests(unittest.TestCase):
    @unittest.skipUnless(zstd, 'no zstd')
    def test_load(self):
        data = level()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'VI1.fr3'
            path.write_bytes(count(len(data)) + zstd.compress(data))
            self.assertEqual(fr3.load(path).name, 'village')
            for damaged in (count(len(data) + 1) + zstd.compress(data), count(len(data) - 1) + zstd.compress(data),
                            count(len(data)) + zstd.compress(data)[:-9], count(4) + b'none', b'x'):
                path.write_bytes(damaged)
                with self.assertRaisesRegex(ValueError, 'VI1.fr3'):
                    fr3.load(path)

    def test_the_backport_stands_in(self):
        backport = mock.Mock()
        with mock.patch.dict('sys.modules', {'compression': None, 'backports': mock.Mock(zstd=backport), 'backports.zstd': backport}):
            self.assertIs(fr3._zstd(), backport)
        with mock.patch.dict('sys.modules', {'compression': None, 'backports': None}):
            with self.assertRaisesRegex(ImportError, 'backports.zstd'):
                fr3._zstd()


@unittest.skipUnless(DATA and zstd, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = sorted((Path(DATA) / 'out/jak1/fr3').glob('*.fr3'))

    def test_every_file(self):
        """Read to the last byte; every draw has the triangles it counts, over vertices and colours that exist."""
        self.assertEqual(len(self.files), 26)
        for path in self.files:
            with self.subTest(path.name):
                level = fr3.load(path)
                for tree in [tree for trees in level.tfrag + level.tie for tree in trees]:
                    self.background(tree, tree.triangles, level)
                    for draw in getattr(tree, 'wind_draws', ()):
                        self.assertEqual(len(draw.triangles()[0]), draw.triangle_count)
                for tree in level.shrub:
                    self.background(tree, lambda draw, tree=tree: (tree.triangles(draw), None), level)
                for effect in [effect for model in level.merc.models for effect in model.effects]:
                    self.character(level.merc, effect)

    def background(self, tree, triangles, level):
        vertices = tree.vertices()
        self.assertTrue(np.isfinite(vertices.position).all() and (vertices.normal is None or np.isfinite(vertices.normal).all()))
        self.assertLess(vertices.colour.max(initial=0), max(tree.colours.shape[1], 1))
        for draw in tree.draws:
            found = triangles(draw)[0]
            self.assertEqual(len(found), draw.triangle_count)
            self.assertLess(found.max(initial=0), len(vertices.position))
            self.assertLess(draw.texture, len(level.textures))
            draw_mode.decode(draw.mode)

    def character(self, merc, effect):
        total = 0
        for draw in effect.draws:
            total += len(merc.triangles(draw))
            self.assertEqual(len(merc.triangles(draw)), draw.triangle_count)
            draw_mode.decode(draw.mode)
        if effect.has_moving:
            halves = sum(len(merc.triangles(d, effect.vertices)) for d in effect.moving) + sum(len(merc.triangles(d)) for d in effect.fixed)
            self.assertEqual(halves, total)

    def test_village1_has_the_triangles_of_the_extractors_glb(self):
        """The counts of OpenGOAL's own export; Research/jak/probes/compare_glb.py compares the triangles themselves."""
        level = fr3.load(Path(DATA) / 'out/jak1/fr3/village1.fr3')
        terrain = {tree.kind: sum(draw.triangle_count for draw in tree.draws) for tree in level.tfrag[0]}
        self.assertEqual(terrain, {'normal': 62284, 'trans': 80, 'lowres': 1900, 'dirt': 140})
        pieces = [sum(len(tree.triangles(draw)[0]) for name in fr3.TIE_CATEGORIES[:6] for draw in tree.category(name)) for tree in level.tie[0]]
        self.assertEqual(pieces, [255739, 82720, 29760])
        self.assertEqual([sum(len(d.triangles()[0]) for d in tree.wind_draws) for tree in level.tie[0]], [0, 3024, 33800])
        self.assertEqual([sum(len(tree.triangles(d)) for d in tree.draws) for tree in level.shrub], [101419])


if __name__ == '__main__':
    unittest.main()
