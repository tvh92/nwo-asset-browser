"""All levels of Jak and Daxter as one world (nwo.games.jak.one_world) and its surroundings (nwo.levels.jak_world), on built data."""
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from nwo.games.jak import art, goal, ocean, one_world, source
from nwo.levels import jak_draw, jak_pools, jak_world

DATA = os.environ.get('JAK1_OPENGOAL')
VILLAGE = '*ocean-map-village1*'


def place(name, low, high, sky=True, sea=None, red=0.0, **more):
    fog = dict(colour=(red, 0.0, 0.0), near=10.0 * red, far=100.0, near_keep=1.0, far_keep=0.0)
    return one_world.Place(name, goal.Light((1.0,) + (0.0,) * 7, fog, sky, ocean=sea), np.array([[low, high]], float), **more)


class SurroundingsTests(unittest.TestCase):
    def setUp(self):
        self.around = one_world.Surroundings()
        self.around.places += [place('beach', (0, 0, 0), (100, 50, 100), sea=VILLAGE), place('canyon', (100, 0, 0), (200, 50, 100), red=1.0),
                               place('cave', (100, -60, 0), (200, -20, 100), sky=False)]

    def go(self, *eye, seconds=0.0, still=True):
        self.around.move(np.array(eye, float), seconds, still)
        return self.around.current.name

    def test_the_level_whose_boxes_are_nearest(self):
        self.assertEqual(self.go(50, 10, 50), 'beach')
        self.assertEqual(self.go(105, 10, 50), 'beach')          # the other must be clearly nearer
        self.assertEqual(self.go(115, 10, 50), 'canyon')
        self.assertEqual(self.go(95, 10, 50), 'canyon')
        self.assertEqual(self.go(150, 900, 50), 'canyon')        # far above any box

    def test_an_enclosed_level_only_from_inside(self):
        self.assertEqual(self.go(150, -70, 250), 'canyon')       # nearer to the cave, but not in it
        self.assertEqual(self.go(150, -40, 50), 'cave')
        self.assertEqual(self.go(150, -72, 50), 'cave')
        self.assertEqual(self.go(150, -90, 50), 'canyon')

    def test_fades_as_long_as_the_game(self):
        self.go(50, 10, 50, still=False)
        self.assertEqual(self.around.shares, {'beach': 1.0})     # the first at once
        self.go(150, 10, 50, seconds=1.0, still=False)
        self.assertAlmostEqual(self.around.shares['canyon'], one_world.RAMP)
        self.assertAlmostEqual(self.around.fog()['colour'][0], one_world.RAMP)
        self.assertAlmostEqual(self.around.fog()['near'], 10 * one_world.RAMP)
        self.go(150, -40, 50, seconds=2.0, still=False)          # on to a third before it is over
        self.assertEqual(len(self.around.shares), 3)
        self.assertAlmostEqual(sum(self.around.shares.values()), 1)
        self.go(150, -40, 50, seconds=9.0, still=False)
        self.assertEqual(self.around.shares, {'cave': 1.0})
        self.go(50, 10, 50, seconds=9.0)                         # a clock that stands still
        self.assertEqual(self.around.shares, {'beach': 1.0})

    def test_no_sea_in_a_level_without_one(self):
        lit = []
        self.around.seas[VILLAGE] = sea = SimpleNamespace(light=lit.append)
        for eye, found in (((50, 10, 50), sea), ((150, 10, 50), None), ((150, -40, 50), None)):
            self.go(*eye)
            self.assertIs(self.around.sea(), found)
        self.assertEqual(len(lit), 1)

    def test_what_is_left_out_from_afar(self):
        self.go(50, 10, 50)
        self.assertEqual(self.around.resting(np.array((50.0, 10, 50))), frozenset())
        far = self.around.resting(np.array((-2000.0, 10, 50)))
        self.assertIn(('terrain', 'cave'), far)
        self.assertIn(('shrubs', 'canyon'), far)
        self.assertNotIn(('terrain', 'canyon'), far)
        self.assertIn(('enemies', 'canyon'), far)
        self.assertFalse({name for _zone, name in far} & {'beach'})      # the camera's own

    def test_from_inside_no_far_level_is_drawn(self):
        self.go(150, -40, 50)
        self.around.places.append(place('mountain', (5000, 0, 0), (5100, 50, 100)))
        self.assertIn(('terrain', 'mountain'), self.around.resting(np.array((150.0, -40, 50))))


class SkyTests(unittest.TestCase):
    def shell(self, blend=0):
        return dict(colours=np.ones((1, 4), np.float32), blend=blend, turn=None, fog=None)

    def test_two_skies_in_one(self):
        sun = dict(stars=lambda _seconds: dict(colours=np.ones((1, 4)), textures=np.array([2])), fog=None)
        a, b = [self.shell(), self.shell(1), sun, self.shell()], [self.shell(), self.shell(1), self.shell()]
        found = jak_world.mixed([(a, 0, 0.25), (b, 4, 0.75)])
        self.assertEqual(len(found), 7)
        alpha = [shell['colours'][0, 3] if 'colours' in shell else None for shell in found]
        np.testing.assert_allclose([value for value in alpha if value is not None], (1, 0.75, 0.25, 0.75, 1, 0.75))
        self.assertIsNone(alpha[4])
        self.assertEqual(found[4]['stars'](0)['colours'][0, 3], 0.25)
        self.assertEqual(jak_world.mixed([(b, 4, 1.0)])[0]['colours'][0, 3], 1)

    def test_under_the_horizon_is_the_fog(self):
        shell = self.shell()
        self.assertEqual(jak_world._under(shell, dict(colour=(0.5, 0.25, 0)))['colours'].tolist(), [[0.5, 0.25, 0, 1]])
        self.assertIs(jak_world._under(shell, None), shell)

    def test_out_of_a_cave_the_sky_comes_over_the_background(self):
        self.assertAlmostEqual(jak_world.mixed([([self.shell(), self.shell()], 0, 0.3)])[0]['colours'][0, 3], 0.3, places=6)


class PoolTests(unittest.TestCase):
    def test_a_far_pool_stands_still_in_the_one_world_only(self):
        calls = []
        pool = SimpleNamespace(distance=lambda eye: eye, surface=lambda _eye, seconds: calls.append(seconds) or [np.zeros((1, 3))] * 3)
        for around, count in ((None, 3), (object(), 1)):
            calls.clear()
            view = SimpleNamespace(world=dict(around=around))
            for seconds in range(3):
                jak_pools.surface(view, pool, 1000.0, seconds)
            self.assertEqual(len(calls), count)
            jak_pools.surface(view, pool, 1.0, 5)
            self.assertEqual(calls[-1], 5)


class DrawTests(unittest.TestCase):
    def view(self, **flags):
        light = dict(texture=1, vertices=3, soft=False)
        models = [dict(path=f'{zone}/beach/0', rows=light, batch_spheres={(0, 2): (x, 0.0, 0.0, 1.0)}) for zone, x in (('ties', 0.0), ('shrubs', 50.0))]
        drawn = [(('m', 2), model, (0, 2), [(7, 1, False, ())]) for model in models]
        return SimpleNamespace(_materials=dict(m=dict(vertex_lit=flags))), drawn

    def test_only_what_is_in_the_picture(self):
        found = jak_draw.Ready(*self.view(soft=True))
        self.assertEqual([len(which) for _soft, which in found.passes], [2, 2])
        everywhere, ahead = np.zeros((0, 4)), np.array(((1.0, 0, 0, -10),))
        self.assertEqual(found.seen(everywhere).tolist(), [True, True])
        self.assertEqual(found.seen(ahead).tolist(), [False, True])
        self.assertEqual(found.seen(everywhere, {('shrubs', 'beach')}).tolist(), [True, False])
        self.assertEqual(found.seen(everywhere, smallest=(np.zeros(3), 0.1)).tolist(), [True, False])

    def test_a_draw_without_a_sphere_is_always_drawn(self):
        view, drawn = self.view()
        drawn[0][1]['batch_spheres'] = None
        self.assertEqual(jak_draw.Ready(view, drawn).seen(np.array(((1.0, 0, 0, -1000),)), smallest=(np.zeros(3), 0.1)).tolist(), [True, False])

    def test_other_models_are_left_to_the_other_way(self):
        with self.assertRaises(ValueError):
            jak_draw.Ready(*self.view(metal=True))


class BoxTests(unittest.TestCase):
    def test_the_boxes_of_a_level(self):
        body = bytearray(300)
        struct.pack_into('<I', body, 148, 200)
        struct.pack_into('<i', body, 200, 1)
        struct.pack_into('<8f', body, 212, 0, 4096, 8192, 1, 4096, 8192, 12288, 1)
        data = struct.pack('<IIHxxI', art.NO_LINK, 0, art.LINK_DATA, len(body)) + bytes(body)
        self.assertEqual(art.boxes(data).tolist(), [[[0, 1, 2], [1, 2, 3]]])
        with self.assertRaises(ValueError):
            art.boxes(b'none')


@unittest.skipUnless(DATA, 'JAK1_OPENGOAL is not set')
class InstallTests(unittest.TestCase):
    def test_the_levels_of_the_world(self):
        with tempfile.TemporaryDirectory() as folder:
            found = source.JakSource(Path(DATA), Path(folder), cache_dir=Path(folder))
            self.addCleanup(found.close)
            stems = one_world.stems(found)
            self.assertEqual((stems[0], len(stems)), ('village1', 21))
            self.assertFalse(set(stems) & set(one_world.LEFT_OUT))
            tables = ocean.read_tables(found.moods.folder)
            self.assertTrue(set(one_world.SEAS) <= set(tables))
            for stem in stems:
                self.assertIsNotNone(found.moods.light(found.level(stem).name).fog, stem)


if __name__ == '__main__':
    unittest.main()
