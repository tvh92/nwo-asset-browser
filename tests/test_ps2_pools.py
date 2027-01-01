"""The liquids of Up Your Arsenal: pools along a path and the sea without an end."""
import math
import os
import unittest
from pathlib import Path

import numpy as np

from nwo.games.ps2 import disc, level, pools


def pool(**more):
    points = np.array([[0.0, 0, 5], [0, 10, 5], [20, 0, 5], [20, 10, 5]])
    own = dict(points=points, middle=np.array([10.0, 5]), paired=True, count=4, speed=1.0, wander=0.0, veer=0.0, angle=0.0, flow=np.zeros(2), spin=0.0,
               ticks=0.0, centre=np.array([10.0, 5]), stretch=np.ones(2), base=pools.faded((1, 2, 3, 128), 4, 0), tint=pools.faded((9, 8, 7, 64), 4, 0),
               solid=pools.SOLID, bob=0, phase=0.0, rate=0.0, flat='flat', textures=['t'] * 4)
    return dict(own, **more)


def sea(**more):
    own = dict(near=(10, 20, 30, 128), middle=(50, 60, 70, 128), inner=(1, 2, 3, 200), outer=(1, 2, 3, 40), paired=True, count=4, cell=32.0, level=50.0, under=-64.0,
               ahead=600.0, bob=0.0, solid=pools.SOLID, heights=(), speed=0.0, wander=0.0, veer=0.0, flow=np.zeros(2), hides=[], flat='flat', textures=['t'] * 4)
    return dict(own, **more)


class PoolTests(unittest.TestCase):
    def test_a_pair_is_drawn_as_one_layer_masked_by_the_other(self):
        frame = pools.Pools([pool()]).frame(None, None)
        self.assertEqual([(key, blend, first, count) for key, blend, _clamp, _keep, first, count in frame['runs']],
                         [('flat', pools.FLAT, 0, 6), ('t', pools.MASKED, 6, 6), ('t', pools.MASKED, 12, 6)])
        self.assertEqual(frame['uvs'].shape, (18, 4))
        np.testing.assert_allclose(frame['uvs'][6], [-10 * 5 / 80, -5 * 5 / 80, -10 * 4 / 80, -5 * 4 / 80])     # the second layer's place, then the first's
        self.assertEqual(frame['colours'][6].tolist(), [9, 8, 7, 64])

    def test_the_layers_drift_each_its_own_way(self):
        drift = pools.Drift(pool())
        drift.step(60)
        np.testing.assert_allclose(drift.places, np.array(pools.DRIFTS[1]) % 1.0, atol=1e-9)

    def test_what_strays_turns_on_after_each_layer(self):
        drift = pools.Drift(pool(speed=0.0, wander=1.0, veer=0.1))
        drift.step(1)
        x, y = pools.DRIFTS[1][1]
        np.testing.assert_allclose(drift.places[1], [x * math.cos(0.2) % 1, -y * math.sin(0.2) % 1])
        self.assertAlmostEqual(drift.angle, 0.4)

    def test_a_pool_bobs_above_its_path(self):
        one = pools.Pools([pool(bob=4, rate=math.radians(1))])
        one.level_time = 1.5
        self.assertAlmostEqual(float(one.frame(None, None)['positions'][:, 1].min()), 5 + 4 * 2, 4)

    def test_the_ends_of_a_stream_fade(self):
        self.assertEqual(pools.faded((0, 0, 0, 100), 12, 2)[:, 3].tolist(), [0, 0, 50, 50, 100, 100, 100, 100, 50, 50, 0, 0])


class SlimeTests(unittest.TestCase):
    def test_it_rises_until_ratchet_drowns_and_starts_again(self):
        one = dict(points=pools.slime(), climbs=True)
        heights = [pools.Pools.points(one, tick)[:, 2] for tick in (0, 300, pools.DROWNED)]
        self.assertEqual(len(heights[0]), 32)
        np.testing.assert_allclose(heights[1][:24] - heights[0][:24], 4.0)
        np.testing.assert_allclose(heights[2], heights[0])
        self.assertEqual(pools.Pools.points(one, 500)[-1, 2], pools.LEAST)       # its fall ends where it did


class SeaTests(unittest.TestCase):
    def test_the_waves_go_by_the_height_of_the_camera(self):
        one = pools.Sea(sea())
        self.assertEqual([len(one.frame((0, 0, z), (1, 0, 0))['runs']) for z in (55, 70, 200)], [3, 2, 1])

    def test_it_is_not_drawn_from_below_its_floor_or_in_its_boxes(self):
        box = np.array([[5.0, 0, 0], [0, 5, 0], [0, 0, 5], [0, 0, 60]])
        one = pools.Sea(sea(hides=[box]))
        self.assertIsNone(one.height((0, 0, 60)))
        self.assertIsNone(one.height((0, 0, -70)))
        self.assertAlmostEqual(one.height((20, 0, 60)), 50.0)

    def test_the_waves_stay_where_they_are_as_the_camera_goes(self):
        one, rate = pools.Sea(sea()), pools.TILES[1][1] * 1.5 / (5 * 32)
        one.step(0, (0, 0, 60), (1, 0, 0))
        before = one.drift.places[1].copy()
        one.step(0, (3, 0, 60), (1, 0, 0))
        np.testing.assert_allclose((one.drift.places[1] - before) % 1.0, [3 * rate, 0], atol=1e-9)


def rolling(**more):
    own = dict(index=0, texture='flat', mirror='sky', pace=3.0, steep=0.005, lengths=(3.0, 12.0), way=250.0, spread=0.75, mix=0.25, tile=8.0, flow=0.0, speed=0.0,
               colour=(100, 60, 20), blend=0x4064, shine=(128, 128, 128), cover=0x8064, fog=dict(colour=(0, 0, 0), near=10.0, far=400.0, near_keep=1.0, far_keep=0.0),
               contrast=1.0, level=50.0, heights=(), hides=[])
    return dict(own, **more)


class RollingSeaTests(unittest.TestCase):
    def test_the_normals_are_those_of_the_waves(self):
        one, spots, full, step = pools.RollingSea(rolling()), np.random.default_rng(1).random((50, 2)) * 40, np.ones((50, 2)), 1e-5
        one.step(77, None, None)
        height, normals = one.waves(spots, full)
        for axis in (0, 1):
            np.testing.assert_allclose(-(one.waves(spots + step * np.eye(2)[axis], full)[0] - height) / step, normals[:, axis], atol=1e-4)
        self.assertLessEqual(np.abs(height).max(), one.most)

    def test_still_water_mirrors_the_view(self):
        one = pools.RollingSea(rolling())
        _flat, light, place = one.look(np.array([[0.0, 0], [10, 0]]), np.zeros((2, 2)), np.array([0.0, 0, 60]), np.array([1.0, 0]))
        self.assertEqual(light.tolist(), [1, 1])
        np.testing.assert_allclose(place, [[0, 0], [10 / (2 * 10 + 2 * math.sqrt(200)), 0]])

    def test_the_points_fill_the_view(self):
        one, eye = pools.RollingSea(rolling()), np.array([5.0, 6, 62])
        for down in (0.1, 0.5, 1.2):
            (spots, ahead), forward = one.grid(eye, (math.cos(down), 0, -math.sin(down))), np.array([math.cos(down), 0, -math.sin(down)])
            self.assertEqual((len(spots), ahead.tolist()), (len(one.rows), [1, 0]))
            corner = np.append(spots[0, 0] - eye[:2], 50 + one.most - 62)       # from the eye, at the lower corner of the picture
            high = np.array([math.sin(down), 0, math.cos(down)])
            self.assertAlmostEqual(corner @ high / (corner @ forward), -one.sees[1])
            self.assertLess(-one.sees[0] * (corner @ forward), 0)
            self.assertGreaterEqual(abs(corner[1]) / (corner @ forward), one.sees[0])
        self.assertIsNone(one.grid(eye, (0.5, 0, 0.8)))

    def test_the_reflection_comes_first_and_the_texture_over_it(self):
        frame = pools.RollingSea(rolling()).frame((0, 0, 60), (1, 0, -0.2))
        self.assertEqual([run[:2] for run in frame['runs']], [('sky', 0x8064), ('flat', 0x4064)])
        self.assertEqual(frame['runs'][1][3], 0)        # writes depth
        self.assertEqual(len(frame['positions']), sum(run[5] for run in frame['runs']))
        self.assertEqual(pools.RollingSea(rolling()).frame((0, 0, 49), (1, 0, -0.2))['runs'], [])


class DiscTests(unittest.TestCase):
    def setUp(self):
        path = os.environ.get('RAC3_ISO', '')
        if not Path(path or '\0').is_file():
            self.skipTest('RAC3_ISO is not set')
        self.disc = disc.Disc(path)
        self.addCleanup(self.disc.close)

    def test_the_sewers(self):
        found, pictures = pools.made(level.Level(self.disc, 28))
        self.assertEqual([type(one) for one in found], [pools.Sea, pools.Pools])
        self.assertEqual(sum(len(one.all) for one in found[1:]), 13)
        for one in found:
            one.step(2, (540, 330, 960), (1, 0, 0))
            frame = one.frame((540, 330, 960), (1, 0, 0))
            self.assertTrue(np.isfinite(frame['positions']).all() and {run[0] for run in frame['runs']} <= set(pictures))

    def test_the_rolling_sea(self):
        found, pictures = pools.made(level.Level(self.disc, 9))
        found = [one for one in found if isinstance(one, pools.RollingSea)]
        self.assertEqual(len(found), 2)       # one of them for the other part of the level
        drawn = [one.frame((400, 300, 105), (1, 0, -0.3))['runs'] for one in found]
        self.assertTrue({run[0] for runs in drawn for run in runs} <= set(pictures))
        self.assertAlmostEqual(found[0].most, 0.13, 2)

    def test_levels_without_any(self):
        self.assertEqual(pools.made(level.Level(self.disc, 1)), ([], {}))
        self.assertEqual(pools.seas(level.Level(self.disc, 5)), ([], {}))


if __name__ == '__main__':
    unittest.main()
