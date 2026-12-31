"""The sky and the sea of Jak and Daxter's levels (nwo.games.jak.sky, ocean), on built tables and pictures."""
from pathlib import Path
import os
import tempfile
import types
import unittest

import numpy as np

from nwo.games.jak import goal, ocean, sky
from nwo.levels import vertex_lit

DATA = os.environ.get('JAK1_OPENGOAL')
CELLS = ocean.CELLS
# Of the masks 0 leaves all open, 1 closes the first bit and 2 the first four columns.
MASKS = ('', ':dword #x1', ':dword #x0f0f0f0f0f0f0f0f')


def items(kind, rows):
    return f"(new 'static 'inline-array {kind} {len(rows)} " + ' '.join(f"(new 'static '{kind} {row})" for row in rows) + ')'


def numbers(kind, values):
    return f"(new 'static 'array {kind} {len(values)} " + ' '.join(values) + ')'


def write_sea(folder):
    """A sea open everywhere but in cell (0, 0), in the first part of cell (0, 2) and in half the tiles of the first part of cell (0, 1)."""
    trans = [':parent 0 :child 0'] * CELLS ** 2
    trans[1], trans[2] = ':parent 0 :child 1', ':parent 1 :child 0'
    colours = [':r #x40 :g #x80 :b 64 :a #x80'] * (CELLS + 1) * (CELLS + 4)
    colours[0] = ':a #x80'
    parts = {
        'ocean-spheres': f":spheres {items('sphere', [':x 0.0 :w 4096.0'] * 36)}",
        'ocean-colors': f":colors {items('rgba', colours)}",
        'ocean-mid-masks': f":data {items('ocean-mid-mask', MASKS)}",
        'ocean-mid-indices': ':data ' + numbers('uint16', ['#x1'] + ['#x0'] * 34 + ['#xffff']),
        'ocean-trans-indices': f":data {items('ocean-trans-index', trans)}",
        'ocean-near-indices': f":data {items('ocean-near-index', ['', ':data ' + numbers('uint16', ['#x2'] + ['#x0'] * 15)])}"}
    text = []
    for name in ('*sea*', ocean.SUNKEN):
        text.append(f"(define {name} (new 'static 'ocean-map :start-corner (new 'static 'vector :x 0.0 :z 409600.0 :w 1.0) "
                    ":far-color (new 'static 'vector :x 1.5 :y 45.0 :z 56.0)))")
        for part, body in parts.items():
            text += [f"(define {name}-{part} (new 'static '{part} {body}))", f'(set! (-> {name} {part}) {name}-{part})']
    waves = ['#x0'] * 256 + ['#x0a0a0a0a'] * 256 + ['0'] * (62 * 256)
    path = Path(folder) / 'engine/gfx/ocean'
    path.mkdir(parents=True)
    (path / 'ocean-tables.gc').write_text('\n'.join(text), encoding='utf-8')
    (path / 'ocean-frames.gc').write_text(f"(define *ocean-wave-frames* {numbers('uint32', waves)})", encoding='utf-8')


class SeaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        write_sea(cls.tmp.name)

    def setUp(self):
        light = types.SimpleNamespace(ambient=(1.0, 1.0, 1.0), lights=(((0.0, 1.0, 0.0), (0.5, 0.0, 0.0)),), shine=(0.1, 0.2, 0.3))
        self.sea = ocean.Sea(self.tmp.name, '*sea*', light, [np.full((8, 8, 4), (100, 100, 100, 128), np.uint8)] * 2)
        self.map = self.sea.maps['*sea*']

    def test_the_masks_and_colours_of_a_map(self):
        found = self.map
        self.assertEqual(found.corner, (0.0, 100.0))
        self.assertEqual(np.argwhere(~found.cells[:40, :40]).tolist(), [[0, 0]])
        self.assertFalse(found.cells[40:, 40:].any())      # a block without a mask
        self.assertEqual(np.argwhere(~found.parts).tolist(), [[0, 8]])
        self.assertEqual(np.argwhere(~found.tiles.all((2, 3))).tolist(), [[0, 4]])
        self.assertEqual(found.tiles[0, 4, 5].tolist(), [False] * 4 + [True] * 4)
        self.assertEqual((found.colours[0, 0].tolist(), found.colours[0, 1].tolist()), ([0, 0, 0], [64, 128, 64]))
        np.testing.assert_allclose(found.far, (1.5, 45, 56))

    def test_colours_reach_the_corners_without_sea(self):
        ocean.spread_colours(self.map)
        self.assertTrue((self.map.colours == (64, 128, 64)).all())

    def test_parts_without_sea_are_filled_where_the_level_has_no_ground_under_it(self):
        ground = np.array([[(200, -3, 101), (200, -3, 110), (210, -3, 101)]], float)
        above = ground + (0, 3.5, 0)
        whole, edge = ocean.uncovered(self.map, above)
        self.assertEqual(np.argwhere(whole[:150, :150]).tolist(), [[r, c] for r in range(4) for c in ([0, 1, 2, 3, 8] if r == 0 else range(4))])
        self.assertEqual(np.argwhere(edge).tolist(), [[0, 4]])
        self.assertFalse(ocean.uncovered(self.map, ground)[0][0, 8])
        self.assertFalse(ocean.uncovered(self.map, ground + (0, 3, 0))[0][0, 8])         # it lies in the surface, as the swamp's tar
        self.assertFalse(ocean.uncovered(self.map, ground - (100, 0, 0))[1].any())

    def test_no_hole_is_left_around_the_camera(self):
        self.sea.fill, self.sea.edge = ocean.uncovered(self.map, np.zeros((1, 3, 3)))
        eye = np.array((97.0, 2.0, 110.0))
        found, level, flat, near, edge = self.sea.shown(eye)
        self.assertFalse((flat & near).any())
        self.assertTrue((flat | near)[:150, :150].all())
        self.assertTrue(near[0, 3] and near[0, 4])         # what is filled has waves beside those of the game
        heights = self.sea.heights(0)
        shape = ocean.near_tiles(found, near, eye, level, heights, edge)
        self.assertEqual(len(shape['tris']), near.sum() * 64 * 2)
        game = ocean.near_tiles(found, near & found.parts & (np.arange(192) >= 4), eye, level, heights)
        self.assertLess(game['colours'][:, 3].min(), 0.6)
        added = shape['colours'][shape['tris'][(shape['positions'][shape['tris']][:, :, 0] <= 96).all(1)]]
        self.assertTrue((added[..., 3] == 1).all())        # nothing lies under it, so it covers all ...
        self.assertLessEqual(added[..., :3].max(), 1.0)    # ... and is not lightened for what shows through

    def test_the_place_of_the_camera_picks_the_sea(self):
        self.assertEqual(self.sea.at((0, 5, 0)), (self.map, 0.0))
        self.assertEqual(self.sea.at((ocean.SWAMP[0], 5, ocean.SWAMP[1]))[1], -1.0)
        under = self.sea.shown(np.array((0.0, -150.0, 0.0)))
        self.assertIs(under[0], self.sea.maps[ocean.SUNKEN])
        self.assertEqual((under[1], under[4]), (-24.0, None))

    def test_waves_move_between_their_frames(self):
        between = ocean.FRAME_TICKS / 60 / 2
        for seconds, height in ((0, 0), (between, 5), (between * 2, 10), (between * 2 * ocean.FRAMES, 0)):
            np.testing.assert_allclose(self.sea.heights(seconds), height * ocean.HEIGHT, atol=1e-2)

    def test_the_picture_of_a_still_sea(self):
        # Light 1 and half a light from above in red, whose share the game halves; 128 is a whole.
        picture = self.sea.picture(np.zeros((32, 32)), (0, -0.2, 0.98))
        self.assertEqual(picture.shape, (128, 128, 4))
        self.assertEqual(np.unique(picture.reshape(-1, 4), axis=0).tolist(), [[75, 100, 100, 255]])


class SkyTests(unittest.TestCase):
    def level(self, *names):
        return types.SimpleNamespace(textures=[types.SimpleNamespace(name=name, pixels=np.full((4, 4, 4), i * 10, np.uint8)) for i, name in enumerate(names)])

    def test_the_textures_of_a_level(self):
        names = [f'village1-sky-{i}' for i in range(8)]
        skies, clouds = sky.textures(self.level(*names[::-1], 'other', 'village1-clouds'))
        self.assertEqual([picture[0, 0, 0] for picture in skies], [70, 60, 50, 40, 30, 20, 10, 0])
        self.assertEqual(clouds[0, 0, 0], 90)
        with self.assertRaisesRegex(KeyError, 'sky textures'):
            sky.textures(self.level('other'))

    def test_the_roof_mixes_its_textures_and_repeats_the_edge(self):
        first, second = np.zeros((2, 2, 4), np.uint8), np.full((2, 2, 4), 200, np.uint8)
        first[0, 0] = 100
        mixed = sky.roof_picture([first, second], (0.75, 0.25)).pixels
        self.assertEqual(mixed.shape, (4, 4, 4))
        self.assertEqual(mixed[..., 0].tolist(), [[125, 125, 50, 50]] * 2 + [[50] * 4] * 2)
        self.assertTrue((mixed[..., 3] == 255).all())

    def test_a_cloud_layer_fades_to_the_horizon_and_slides(self):
        layer = sky.cloud_layer(0.0, 0.0, (64, 64, 64), (16, 32), 1)
        self.assertEqual(layer['colours'][:, 3].tolist(), [0] * 4 + [1] * 8)
        self.assertEqual(layer['faces'][1].shape, (18, 3))
        np.testing.assert_allclose(layer['slide'](1), (16 * 60 / 65536, 32 * 60 / 65536))

    def test_the_sun_stands_overhead_at_noon_and_is_gone_at_night(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (('gfx/mood/mood-tables.gc', ''), ('level/level-info.gc', ''), ('gfx/sky/sky.gc', '(sky-set-orbit *sky-parms* 0 12.0 0.0 0.0 1000.0)')):
                path = Path(folder) / 'engine' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding='utf-8')
            moods = goal.Moods(folder)
        place, colour, alpha = moods._sun({'sun-fade': '0.5'}, 12.0, (128, 64, 0))
        np.testing.assert_allclose(place, (0, 1000, 0), atol=1e-6)
        self.assertEqual((colour, alpha), ((1.0, 0.5, 0.0), 0.5))
        np.testing.assert_allclose(moods._sun({'sun-fade': '1'}, 18.0, (0, 0, 0))[0], (0, 0, -1000), atol=1e-6)
        self.assertIsNone(moods._sun({'sun-fade': '1'}, 22.0, (0, 0, 0)))
        self.assertIsNone(moods._sun({}, 12.0, (0, 0, 0)))

    def test_a_sprite_may_be_wider_than_high(self):
        stars = dict(positions=np.zeros((1, 3)), sizes=np.array([(4.0, 2.0)]), angles=np.zeros(1), colours=np.ones((1, 4)), textures=np.array([0]))
        shell = vertex_lit.star_quads(stars, [None], (1, 0, 0), (0, 1, 0))
        np.testing.assert_allclose(np.abs(np.array(shell['positions'])), [(2, 1, 0)] * 4)


@unittest.skipUnless(DATA, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    def test_every_sea_of_the_install(self):
        folder = Path(DATA) / 'goal_src/jak1'
        tables, moods = ocean.read_tables(folder), goal.Moods(folder)
        names = {info['ocean'] for info in moods.levels.values() if str(info.get('ocean')).startswith('*')}
        self.assertEqual(names, {'*ocean-map-village1*', '*ocean-map-village2*', ocean.SUNKEN})
        for name in names:
            found = ocean.read_map(tables, name)
            self.assertEqual((found.tiles.shape, found.colours.shape), ((192, 192, 8, 8), (49, 49, 3)), name)
            self.assertTrue(found.cells.any(), name)
        self.assertGreater(np.ptp(ocean.read_waves(folder)), 0)


if __name__ == '__main__':
    unittest.main()
