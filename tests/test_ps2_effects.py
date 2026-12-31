"""The hand-written liquids and rain of Ratchet & Clank on built data, and what two levels of the real disc give them.

The real-disc tests read RAC1_ISO, and RAC2_ISO for Going Commando's seas and weather, and skip without them.
"""
import math
import os
from pathlib import Path
import struct
import types
import unittest
import unittest.mock

import numpy as np

from nwo.games.ps2 import ambient, effects, emitters, lamps, liquids, particles, weather
from nwo.levels import live_effects

ISO, ISO_2 = os.environ.get('RAC1_ISO', ''), os.environ.get('RAC2_ISO', '')
NONE = [-1] * 8


def tile(index, x=0.0, neighbours=NONE, **values):
    return dict(dict(index=index, position=[x, 0.0, 5.0], mask=0xFFFF, neighbours=neighbours, flat=0, odds=1e9, radius=1.0,
                     scroll=[0, 0, -0.0016, -0.0016, 1.57, -1.57, 0.02, -0.031, 0.03], amount=0.0,
                     layers=[('a', 0x4464), ('b', 0x1C64)], heights=np.zeros((2, 16, 16), np.float32)), **values)


def pools(*tiles):
    return effects.Water(dict(tiles=list(tiles), scale=0.9, clock=0.1, light=[-0.577, 0.0, -0.577]))


def collision(height=2.0):
    """One cell, x 0-4, y 0-4, z 0-4, with a level quad at ``height``."""
    pack = lambda x, y, z: (int(x * 16) & 0x3FF) | (int(y * 16) & 0x3FF) << 10 | (int(z * 64) & 0xFFF) << 20
    corners = [pack(x, y, height - 2) for x, y in ((-2, -2), (-2, 2), (2, 2), (2, -2))]
    leaf = struct.pack('<HBB4I', 1, 4, 1, *corners) + bytes([0, 1, 2, 0x1F, 3])
    root = struct.pack('<hHH2x', 0, 1, 8 // 4)
    slab, row = struct.pack('<hHI', 0, 1, 16), struct.pack('<hHI', 0, 1, 32 << 8 | 2)
    return effects.Collision(struct.pack('<16i', 0x40, *[0] * 15) + root + slab + row + bytes(8) + leaf.ljust(32, b'\0'))


class WaterTests(unittest.TestCase):
    def test_the_viewer_leaves_a_pool_its_own_clock(self):
        """Other effects are told the level's time; a pool's ``clock`` is the share of a wave's step a tick makes."""
        from nwo.games.ps2 import glows
        shown, water, own = live_effects.Effects(), pools(tile(0)), glows.Glows([])
        shown.made = [water, own]
        view = types.SimpleNamespace(game_time=lambda: 7.0, _eye=(0.0, 0.0, 20.0), _yaw=0.0, _pitch=0.0, show_actors=True,
                                     zone_visible={}, _zones=())
        with unittest.mock.patch.object(live_effects, 'hidden', return_value=False):
            shown.compute(view)
        self.assertEqual((water.clock, own.level_time), (0.1, 7.0))

    def test_still_water_stays_flat(self):
        self.assertEqual(np.abs(pools(tile(0)).shown).max(), 0)

    def test_a_wave_crosses_to_the_next_tile(self):
        both = pools(tile(4, 0.0, [-1, -1, -1, 9, -1, -1, -1, -1]), tile(9, 16.0, [-1, 4, -1, -1, -1, -1, -1, -1]))
        effects.splash(both.now, both.shown, 0, 15.0, 8.0, 1.0, -0.1)
        self.assertEqual(np.abs(both.now[1]).max(), 0)
        both.step(16, None, None)
        self.assertGreater(np.abs(both.now[1]).max(), 0.001)
        height = both.surface((0, 0, 20))[0].reshape(2, 17, 17, 3)
        self.assertTrue(np.allclose(height[0, :, 16], height[1, :, 0]))   # no gap between the two

    def test_a_step_takes_eight_ticks(self):
        water = pools(tile(0))
        effects.splash(water.now, water.shown, 0, 8.0, 8.0, 1.0, -0.1)
        states = []
        for _ in range(24):
            before = water.now
            water.tick()
            states.append(water.now is not before)
        self.assertEqual(np.diff(np.flatnonzero(states)).tolist(), [8] * (sum(states) - 1))

    def test_an_edge_held_flat_does_not_move(self):
        water = pools(tile(0, flat=8, heights=np.full((2, 16, 16), 0.1, np.float32)))
        z = water.surface((0, 0, 20))[0].reshape(17, 17, 3)[..., 2]
        self.assertTrue((z[:, 0] == 5.0).all())
        self.assertFalse((z[:, 1] == 5.0).all())

    def test_a_tile_can_rise_and_sink(self):
        water = pools(tile(0, bob=(5.0, 2.0, 0.0, math.pi / 60)))   # half a turn a second
        turned = lambda: water.surface((0, 0, 20))[0][:, 2].mean()
        start = turned()
        water.step(60, None, None)
        self.assertAlmostEqual(abs(turned() - start), 4.0, places=1)

    def test_the_first_drops_do_not_add_up(self):
        heights = np.zeros((1, 16, 16))
        for _ in range(2):
            effects.stir(heights, 0, 8.0, 8.0, 2.0, 0.2)
        self.assertAlmostEqual(heights.max(), 0.2)
        self.assertGreater(np.abs(pools(tile(0, stirred=True)).shown).max(), 0.01)

    def test_only_the_shown_parts_are_drawn_in_both_layers(self):
        water = pools(tile(0, mask=0b101), tile(1, 16.0, mask=0))
        made = water.frame(np.array([8.0, 8.0, 20.0]), None)
        self.assertEqual([run[:2] + run[4:] for run in made['runs']], [('a', 0x4464, 0, 192), ('b', 0x1C64, 192, 192)])
        self.assertEqual(len(made['positions']), 384)
        self.assertTrue(np.allclose(made['positions'][:, 1], 5.0))   # the viewer's up
        self.assertEqual(made['positions'][:, 0].min(), -8.0)


def strip(**values):
    vertices = np.array([[0, 0, 1, 3], [0, 1, 1, 3], [1, 0, 1, 3], [1, 1, 1, 3]], np.float32)
    return dict(dict(vertices=vertices, uvs=np.zeros((4, 2)), colour=(1, 2, 3, 0), passes=[('a', 0x3064), ('b', 0x3064)],
                     moves=[[0.0, 0.01], [0.02, 0.0]], sway=0.0, turn=1, swell=False), **values)


class SurfaceTests(unittest.TestCase):
    def test_strips_follow_each_other(self):
        self.assertEqual(effects.strips([4, 3]).tolist(), [0, 1, 2, 1, 2, 3, 4, 5, 6])

    def test_two_textures_run_over_a_strip_without_a_seam(self):
        water = effects.Strips([strip()])
        water.step(150, None, None)
        frame = water.frame(None, None)
        self.assertEqual([r[0] for r in frame['runs']], ['a', 'b'])
        self.assertTrue(np.allclose(frame['uvs'][:6], (0, 0.5)) and np.allclose(frame['uvs'][6:] % 1, (0, 0)))
        self.assertTrue(np.allclose(frame['positions'][:, 1], 3))   # the viewer's height: the second one while nothing swells

    def test_a_strip_swells_and_sways(self):
        water = effects.Strips([strip(swell=True, sway=0.25)])
        water.step(48, None, None)                                  # a quarter of the 64 ticks past the middle
        frame = water.frame(None, None)
        self.assertTrue(np.allclose(frame['positions'][:, 1], 1))
        self.assertTrue(np.allclose(np.linalg.norm(frame['uvs'][:6] - (0, 0.48), axis=1), 0.25))
        self.assertTrue(np.allclose(frame['uvs'][:6] - (0, 0.48), -(frame['uvs'][6:] - (0.96, 0))))

    def test_a_pass_of_a_fall_goes_with_the_distance(self):
        layer = dict(keep=effects.NO_DEPTH, start=(0.0, 0.4), rate=(0.0, 1.0))
        fall = effects.Sheets([dict(vertices=np.zeros((3, 3)), uvs=np.zeros((3, 2)), colours=np.zeros((3, 4), np.uint8), counts=[3],
                                    fade=((0, 0, 0), 20.0, 84.0), passes=[dict(layer, texture='a', blend=0x4044, fades=False),
                                                                         dict(layer, texture='b', blend=0x4068, fades=True)])])
        fall.step(6, None, None)
        blends = lambda away: [run[1] for run in fall.frame((away, 0, 0), None)['runs']]
        self.assertEqual((blends(10), blends(52), blends(90)), ([0x4044, 0x3F68], [0x4044, 0x1F68], [0x4044]))
        self.assertTrue(np.allclose(fall.frame((0, 0, 0), None)['uvs'], (0, 0.5)))

    def sea(self, **values):
        triangle = np.array([[0.0, 0, 0], [100, 0, 0], [200, 0, 0]])
        return effects.Seas([dict(dict(vertices=triangle, uvs=[np.zeros((3, 2))], colours=np.full((3, 4), 128, np.uint8), frames=['a', 'b', 'c'],
                                       ticks=30, fixed=[1.0], speeds=[0.0], bob=0.0, hides=[], solid=False,
                                       fog=dict(colour=(1, 2, 3), near=0.0, far=200.0, near_keep=1.0, far_keep=0.0)), **values)])

    def test_a_sea_mixes_two_textures_and_its_fog(self):
        for fixed in (1.0, 0.25):
            sea = self.sea(fixed=[fixed])
            sea.step(40, None, None)                                # a third of the way from the second texture to the third
            frame = sea.frame((0, 0, 0), (1, 0, 0))
            self.assertEqual([run[0] for run in frame['runs']], ['b', 'c', None])
            self.assertEqual({run[3] for run in frame['runs']}, {0 if fixed == 1 else effects.NO_DEPTH})
            first, second, fog = frame['colours'].reshape(3, 3, 4)[..., 3] / 128
            behind = (1 - first) * (1 - second) * (1 - fog)
            self.assertTrue(np.allclose(behind, 1 - fixed, atol=0.01))
            self.assertTrue(np.allclose(fog, np.array([0, 0.5, 1]) * fixed, atol=0.01))
            self.assertTrue(np.allclose(second * (1 - fog), np.array([1, 0.5, 0]) * fixed / 3, atol=0.01))
            self.assertEqual(frame['colours'][6].tolist()[:3], [1, 2, 3])

    def test_a_sea_is_hidden_from_inside_its_boxes(self):
        sea = self.sea(hides=[np.array([[2.0, 0, 0], [0, 2, 0], [0, 0, 2], [10, 10, 10]])])
        self.assertEqual(len(sea.frame((11.0, 10.0, 9.0), (1, 0, 0))['positions']), 0)
        self.assertEqual(len(sea.frame((13.0, 10.0, 10.0), (1, 0, 0))['positions']), 9)

    def test_an_ocean_sinks_for_a_race(self):
        sea = effects.Ocean(dict(level=100.0, race=76.0, under=0.0, near=(0,) * 4, middle=(9,) * 4, sky=(99,) * 4, inner=(100,) * 4, outer=(0,) * 4,
                                 cell=50.0, rise=50.0, ahead=600.0, high=100.0, flat='f', waves=[('a', 2.0, (0, 0)), ('b', 3.0, (0, 0))]))
        for height, stands in ((120.0, 100.0), (94.0, 76.0)):
            frame = sea.frame((0.0, 0.0, height), (1.0, 0.0, 0.0))
            self.assertAlmostEqual(float(frame['positions'][:, 1].max()), stands, delta=0.3)

    def test_an_ocean_lies_around_the_camera(self):
        sea = effects.Ocean(dict(level=10.0, under=5.0, near=(0,) * 4, middle=(9,) * 4, sky=(99,) * 4, inner=(100,) * 4, outer=(0,) * 4, cell=50.0,
                                 rise=0.0, ahead=600.0, high=64.0, flat='f', waves=[('a', 2.0, (0.0, 0.0)), ('b', 3.0, (0.0, 0.04))]))
        sea.step(1, (1000.0, 0.0, 20.0), (1.0, 0.0, 0.0))
        frame = sea.frame((1000.0, 0.0, 20.0), (1.0, 0.0, 0.0))
        self.assertEqual([(r[0], r[5]) for r in frame['runs']], [('f', 36), ('a', 96), ('b', 96)])
        self.assertTrue(np.allclose(frame['positions'][36:, 1], 10, atol=0.26))
        self.assertAlmostEqual(frame['positions'][:36, 2].max(), 1600, places=2)   # 600 ahead
        self.assertEqual(len(sea.frame((1000.0, 0.0, 4.0), (1.0, 0.0, 0.0))['positions']), 0)
        self.assertEqual(len(sea.frame((1000.0, 0.0, 90.0), (0.0, 0.0, -1.0))['runs']), 1)   # looked at from high above


class OpenSeaTests(unittest.TestCase):
    BOX = np.array([[10.0, 0, 0], [0, 10, 0], [0, 0, 10], [100, 0, 20]])

    def sea(self, **values):
        return effects.OpenSea({**dict(level=10.0, under=5.0, near=(0,) * 4, middle=(9,) * 4, sky=(99,) * 4, inner=(100,) * 4, outer=(0,) * 4,
                                       cell=50.0, rise=0.0, ahead=600.0, bob=0.1, wide=1, near_side=87.0, haze=False, solid=16,
                                       deep=effects.NO_DEPTH, lift=0.05, hides=[], lower=[], heights=(), flat='f',
                                       waves=[('a', 2.0, (0.04, 0.04)), ('b', 3.0, (0.0, -0.04))]), **values})

    def test_it_lies_around_the_camera(self):
        sea = self.sea()
        sea.time = 180                                    # half way: at its middle height
        frame = sea.frame((1000.0, 0.0, 20.0), (1.0, 0.0, 0.0))
        self.assertEqual([(r[0], r[3], r[5]) for r in frame['runs']], [('f', 16, 30), ('a', effects.NO_DEPTH, 96), ('b', effects.NO_DEPTH, 96)])
        self.assertAlmostEqual(frame['positions'][:30, 2].max(), 1600, places=2)   # 600 ahead
        heights = [frame['positions'][a:b, 1].mean() for a, b in ((0, 30), (30, 126), (126, 222))]
        self.assertTrue(np.allclose(np.diff(heights), 0.05, atol=1e-4))
        self.assertAlmostEqual(heights[0], 10.0, places=2)

    def test_its_waves_do_not_weaken_with_height(self):
        low, high = (self.sea().frame((0.0, 0.0, z), (1.0, 0.0, 0.0))['colours'] for z in (20.0, 400.0))
        self.assertTrue(np.array_equal(low, high))

    def test_its_waves_rise_with_the_camera(self):
        for height, lift in ((20.0, 0.125), (1010.0, 1.0)):
            frame = self.sea(lift=None, bob=0.0).frame((0.0, 0.0, height), (1.0, 0.0, 0.0))
            self.assertAlmostEqual(float(frame['positions'][30:, 1].max()), 10 + lift, places=3)

    def test_a_band_stands_behind_it(self):
        frame = self.sea(haze=True).frame((0.0, 0.0, 60.0), (1.0, 0.0, 0.0))
        self.assertEqual([r[5] for r in frame['runs']], [30, 6, 96, 96])
        self.assertAlmostEqual(float(frame['positions'][30:36, 1].max()), 60.0, places=3)

    def test_where_it_shows(self):
        self.assertIsNone(self.sea().stands((0.0, 0.0, 4.0)))
        self.assertIsNone(self.sea(hides=[self.BOX]).stands((100.0, 0.0, 20.0)))
        self.assertEqual(self.sea(lower=[(self.BOX, 3.0)]).stands((100.0, 0.0, 20.0)), 3.0)
        parts = self.sea(heights=((0.0, 100.0), (300.0, 400.0)))
        self.assertEqual(parts.stands((0.0, 0.0, 150.0)), 10.0)
        self.assertIsNone(parts.stands((0.0, 0.0, 290.0)))


class SettingsTests(unittest.TestCase):
    def test_neighbours(self):
        places = [(0.0, 0.0), (16.0, 0.0), (0.0, 16.0), (16.0, 16.0)]
        self.assertEqual(liquids._neighbours(places)[0].tolist(), [-1, -1, 2, 1, -1, -1, -1, 3])
        self.assertEqual(liquids._neighbours(places)[3].tolist(), [1, 2, -1, -1, 0, -1, -1, -1])
        self.assertEqual(liquids._neighbours(places, slip=True)[3].tolist(), [1, 2, -1, -1, -1, 0, -1, -1])   # as Rilgar's code errs

    def test_another_build_is_refused(self):
        level = types.SimpleNamespace(game='rac1', number=1, section=lambda _name: bytes(64))
        self.assertTrue(liquids.supported(level))
        with self.assertRaises(ValueError):
            liquids.Program(level)
        self.assertEqual(liquids.drawn(level), ())

    def test_objects_have_their_settings(self):
        row = bytearray(0x78)
        struct.pack_into('<i', row, 0x18, 1400)
        struct.pack_into('<6f', row, 0x30, 1, 2, 3, 0, 0, 0.5)
        struct.pack_into('<i', row, 0x58, 1)
        gameplay = bytearray(0x80) + struct.pack('<4i', 1, 0, 0, 0) + row + struct.pack('<4i', 0, 4, 4, 8) + b'....settings'
        struct.pack_into('<i', gameplay, 0x44, 0x80)
        struct.pack_into('<2i', gameplay, 0x54, 0x108, 0x118)
        thing, = liquids.objects(bytes(gameplay))
        self.assertEqual((thing['number'], thing['position'], thing['settings']), (1400, (1.0, 2.0, 3.0), b'settings'))


class CollisionTests(unittest.TestCase):
    def test_a_line_down_meets_the_face(self):
        self.assertAlmostEqual(collision().highest(1.0, 3.0, 3.5, 0.5), 2.0)

    def test_a_line_that_ends_above_or_lies_beside_meets_nothing(self):
        self.assertIsNone(collision().highest(1.0, 3.0, 3.5, 2.5))
        self.assertIsNone(collision().highest(9.0, 3.0, 3.5, 0.5))


class RainTests(unittest.TestCase):
    def rain(self, ground=255, **values):
        rows = bytes([ground]) * (512 * 512)
        return effects.Rain(dict(stride=512, low=0.0, high=100.0, rows=rows, streaks=[0, 1], splashes=list(range(2, 12))), **values)

    def test_it_falls_around_the_camera_down_to_the_ground(self):
        rain = self.rain()
        rain.step(1, (200.0, 200.0, 4.0), (0.0, 1.0, 0.0))
        drops = rain.drops
        self.assertGreater(len(drops['far']), 100)
        self.assertTrue((drops['speed'][:, 2] < 0).all())
        self.assertLess(np.abs(drops['position'][:, :2] - 200).max(), 60)
        self.assertGreater(drops['position'][:, 2].min(), -0.5)

    def test_it_is_there_at_once_where_the_camera_is_put(self):
        rain = self.rain()
        rain.step(1, (100.0, 100.0, 4.0), (0.0, 1.0, 0.0))
        rain.step(1, (400.0, 400.0, 4.0), (0.0, 1.0, 0.0))
        self.assertGreater(len(rain.drops['far']), 100)
        self.assertGreater(rain.drops['position'][:, 0].min(), 300)

    def test_none_falls_under_a_roof(self):
        rain = self.rain(ground=0)
        rain.step(1, (100.0, 100.0, 4.0), (0.0, 1.0, 0.0))
        self.assertEqual(len(rain.drops['far']), 0)
        self.assertEqual(len(rain.frame(None, None)['particles']['kind']), 0)

    def test_a_drop_splashes_where_the_ground_is(self):
        rain = self.rain(ground=250, collision=collision())   # the map gives 1.96, the face lies at 2
        rain._splashes(np.array([2.0, 2.0, 4.0]), np.array([[1.0, 1.0, 14.0]]))
        self.assertAlmostEqual(rain.splashes['position'][0, 2], 2.1)
        particles = rain.frame(None, None)['particles']
        self.assertEqual((particles['texture'].tolist(), particles['blend'].tolist()), ([2], [0x48]))


class LaterWeatherTests(unittest.TestCase):
    """Going Commando's."""
    UP, AHEAD = np.array([100.0, 100.0, 12.0]), np.array([1.0, 0.0, 0.0])

    def ground(self, cell=40):
        head = struct.pack('<4f4i4f4f', 50.0, 40.0, 2.0, 1e4, *[0] * 4, *[0.0] * 4, 0.5, 0.25, 0.125, 0.0)
        return weather.Heights(head + bytes([cell]) * 256 ** 2)

    def settings(self, **values):
        return {**dict(ground=self.ground(), streaks=[1, 2], splashes=list(range(3, 12)), ring=50, parts=(), open=False), **values}

    def test_the_height_map(self):
        ground = self.ground()
        cells = np.full((256, 256), 255, np.uint8)
        cells[8, 4] = 16
        ground.map = cells
        points = np.array([[52.1, 42.1, 0], [51.9, 42.1, 0], [49.0, 42.1, 0], [178.1, 42.1, 0]])
        self.assertEqual(ground(points).tolist(), [4.0, weather.NOWHERE, weather.NOWHERE, weather.NOWHERE])
        ground.off = True
        self.assertEqual(ground(points[:1]).tolist(), [weather.NOWHERE])

    def test_drops_make_rings_on_water_and_splashes_elsewhere(self):
        for kind, water in ((3, True), (0x21, False), (0x83, False)):
            rain = weather.Rain(self.settings(), types.SimpleNamespace(first=lambda *_a, kind=kind: (7.0, kind)))
            rain.step(60, self.UP, self.AHEAD)
            self.assertEqual((len(rain.rings['life']) > 50, len(rain.splashes['life']) > 50), (water, not water))
            rain.sea = types.SimpleNamespace(height=lambda _eye: 9.0)
            drawn = rain.frame(self.UP, self.AHEAD)['particles']
            self.assertEqual(len({len(value) for value in drawn.values()}), 1)
            rings = drawn['kind'] == 1
            self.assertEqual(rings.sum(), len(rain.rings['life']))
            if water:
                np.testing.assert_allclose(drawn['position'][rings, 1], 9.02, rtol=1e-6)
                self.assertLessEqual(drawn['colour'][rings, 3].max(), 0x19)

    def test_it_rains_in_the_part_of_the_level_the_map_is_of(self):
        rain = weather.Rain(self.settings(parts=((0.0, 20.0), (100.0, 200.0))))
        rain.step(90, self.UP + (0, 0, 120), self.AHEAD)
        self.assertEqual(len(rain.drops['far']), 0)
        rain.step(90, self.UP, self.AHEAD)
        self.assertGreater(len(rain.drops['far']), 100)

    def test_snow_falls_slowly_and_makes_no_splash(self):
        snow = weather.Snow(self.settings(), types.SimpleNamespace(first=lambda *_a: (7.0, 1)))
        snow.step(200, self.UP, self.AHEAD)
        drawn = snow.frame(self.UP, self.AHEAD)['particles']
        self.assertGreater(len(drawn['kind']), 50)
        self.assertEqual({int(v) for v in drawn['texture']}, {1, 2})
        self.assertGreater(snow.drops['speed'][:, 2].min(), -0.12)
        self.assertEqual({len(value) for value in snow.drops.values()}, {len(drawn['kind'])})
        self.assertEqual((len(snow.splashes['life']), len(snow.rings['life'])), (0, 0))

    def test_flakes_go_along_with_the_camera_and_keep_out_of_boxes(self):
        settings = dict(textures=[4, 5], speeds=(1.5, 2.5), boxes=[])
        flurry = weather.Flurry(settings)
        flurry.step(1, self.UP, self.AHEAD)
        self.assertTrue(100 < len(flurry.flakes['alpha']) < 300)
        before = flurry.flakes['position'].mean(axis=0)
        flurry.step(10, self.UP + (8, 0, 0), self.AHEAD)
        self.assertGreater(flurry.flakes['position'].mean(axis=0)[0] - before[0], 6)
        everywhere = np.array([[99.0, 0, 0], [0, 99, 0], [0, 0, 99], self.UP])
        flurry = weather.Flurry(dict(settings, boxes=[everywhere]))
        flurry.step(1, self.UP, self.AHEAD)
        self.assertEqual(len(flurry.frame(self.UP, self.AHEAD)['particles']['kind']), 0)


class VatTests(unittest.TestCase):
    def vat(self, **values):
        return effects.Vats([dict(dict(corners=[(0, 0), (7, 0), (7, 14), (0, 14)], level=10.0, rise=0.0, ticks=100, high=20, low=30, wave=0.5,
                                       turns=(0.06, 0.05, 0.003), shade=250.0, tile=0.6, sway=0.05, still=(True, True), texture='a', bubble=None), **values)])

    def test_its_points_lie_between_the_corners(self):
        made = self.vat(wave=0.0)
        np.testing.assert_allclose(made.places[0][[0, 7, 9, 63]], [(0, 0), (7, 0), (1, 2), (7, 14)], atol=1e-9)
        frame = made.frame(None, None)
        self.assertEqual((len(frame['positions']), frame['runs']), (294, [('a', 0x88, (0, 0), 0, 0, 294)]))
        self.assertTrue(np.allclose(frame['positions'][:, 1], 10.0))

    def test_it_waves_but_at_the_edges(self):
        made = self.vat()
        off = made.heights(0, 40).reshape(8, 8) - 10
        self.assertEqual(np.abs(np.concatenate([off[0], off[7], off[:, 0], off[:, 7]])).max(), 0.0)
        self.assertGreater(np.abs(off[1:7, 1:7]).max(), 0.3)
        loose = self.vat(still=(False, False)).heights(0, 40).reshape(8, 8) - 10
        self.assertNotEqual(loose[0, 1], 0.0)

    def test_it_rises_stays_and_sinks(self):
        s = self.vat(rise=12.0).all[0]
        self.assertEqual([effects.Vats.stands(s, t)[0] for t in (0, 50, 100, 119, 170, 220, 249)], [0, 6, 12, 12, 6, 0, 0])
        for t in (30, 80, 140, 200):                      # the speed is the way a tick goes
            self.assertAlmostEqual(effects.Vats.stands(s, t)[1], effects.Vats.stands(s, t + 0.5)[0] - effects.Vats.stands(s, t - 0.5)[0], places=6)

    def test_a_bubble_fades_and_shrinks_as_it_rises(self):
        p = particles.Rows(np.zeros((1, 16), '<u4'))
        p.colour[:], p.life[:], p.size[:], p.f[:, 11], p.f[:, 12] = 0x40808080, 64, 6400.0, -0.5, -100.0
        p.b[:, 0x34], p.b[:, 0x35] = 255, 3
        for _ in range(3):
            self.assertFalse(particles.UPDATES[98](p, None).any())
        self.assertEqual((int(p.b[0, 7]), int(p.spin[0]), float(p.size[0]), float(p.position[0, 2])), (61, 9, 6100.0, 1.5))


class LampTests(unittest.TestCase):
    def test_a_halo_shows_from_the_front_and_pulses(self):
        turned = np.array([np.eye(3), np.diag([-1.0, -1, 1])])
        made = lamps.Lamps(3325, np.array([[10.0, 0, 0], [10, 0, 0]]), turned, np.array([0.5, 0.5]), 7)
        eye = np.array([20.0, 0, 0])
        made.step(45, eye, None)
        drawn = made.frame(eye, None)['particles']
        self.assertEqual((len(drawn['kind']), drawn['texture'][0], drawn['size'][0]), (1, 7, 0.5))
        np.testing.assert_allclose(drawn['position'][0], [0, 0, 11], atol=1e-6)      # a unit towards the camera, in the viewer's axes
        self.assertEqual(drawn['colour'][0].tolist(), [255, 254, 0, 127])
        self.assertEqual(len(made.frame(eye + (300, 0, 0), None)['particles']['kind']), 0)

    def test_the_other_grows_with_its_object(self):
        made = lamps.Lamps(4337, np.zeros((1, 3)), np.eye(3)[None], np.array([0.1]), 7)
        drawn = made.frame(np.array([1.3, 0, 11.5]), None)['particles']
        self.assertAlmostEqual(float(drawn['size'][0]), 1.8, places=5)
        np.testing.assert_allclose(drawn['position'][0], [0, 2.25, 1.3], atol=1e-6)


class PuffTests(unittest.TestCase):
    def test_puffs_rise_and_go(self):
        smoke = effects.Puffs(dict(texture=34, speed=6.0, places=[(10.0, 20.0, 5.0, 8.0), (50.0, 20.0, 5.0, -1.0)]))
        smoke.step(300, None, (1.0, 0.0, 0.0))
        p = smoke.puffs
        rising = p['position'][:, 0] < 30
        self.assertTrue(20 < rising.sum() < 80 and 2 < (~rising).sum() < 12)   # those already above their height go at once
        self.assertGreater(p['position'][rising, 2].max(), 7.5)
        self.assertLess(p['position'][:, 2].max(), 8.5)
        self.assertLessEqual(p['size'].max(), 0.15)
        particles = smoke.frame(None, None)['particles']
        self.assertEqual(len(particles['kind']), len(p['life']))
        self.assertEqual(particles['texture'].max(), 34)


class ViewerTests(unittest.TestCase):
    def view(self):
        view = types.SimpleNamespace(now=0.0, _hidden_zones=set(), _eye=(3.0, -7.0, 9.0), _yaw=0.0, _pitch=0.0)
        view.game_time = lambda: view.now
        return view

    def test_computed_effects_follow_the_clock_and_the_camera(self):
        steps, view, shown = [], self.view(), live_effects.Effects()
        still = dict(positions=np.zeros((0, 3)), uvs=np.zeros((0, 2)), colours=np.zeros((0, 4)))
        effect = types.SimpleNamespace(step=lambda ticks, eye, forward: steps.append((ticks, eye.tolist(), forward.tolist())),
                                       frame=lambda eye, forward: still)
        shown.add(('made', [effect], {}))
        for now in (5.0, 5.0 + 2 / 60, 5.0 + 5 / 60, 90.0):
            view.now = now
            shown.compute(view)
        self.assertEqual([ticks for ticks, *_ in steps], [0, 2, 3, live_effects.MAX_TICKS])
        self.assertEqual(steps[0][1:], ([7.0, 3.0, 9.0], [0.0, 1.0, 0.0]))   # the games' x is the presentation's -y
        view._hidden_zones = {'levels/01/effects'}
        self.assertEqual(shown.compute(view), ([], []))


class LavaTests(unittest.TestCase):
    def test_a_piece_beside_the_grid_goes_on_with_its_texture_and_colours(self):
        from nwo.games.ps2 import effects
        row, column = np.divmod(np.arange(64), 8)
        order = effects.strips([64])
        grid = np.column_stack([column * 15.0, row * 15.0, np.full(64, 25.0)])[order]
        lava = dict(vertices=grid, uvs=[grid[:, :2] / 17.5 - 3], colours=np.tile(np.array([[118, 70, 68, 0]], np.uint8), (len(grid), 1)))
        made = liquids._continued(lava, np.array([[105.0, 0, 25], [120, 30, 25]]))
        np.testing.assert_allclose(made['uvs'], [[3, -3], [120 / 17.5 - 3, 30 / 17.5 - 3]])
        self.assertEqual(made['colours'].tolist(), [[118, 70, 68, 0]] * 2)


@unittest.skipUnless(Path(ISO_2 or '\0').is_file(), 'RAC2_ISO is not set')
class OpenSeaDiscTests(unittest.TestCase):
    def test_the_seas_and_the_weather_of_going_commando(self):
        from nwo.games.ps2 import disc, level
        opened = disc.Disc(ISO_2)
        self.addCleanup(opened.close)
        heights, falling, halos, given = {}, {}, {}, {}
        for entry in opened.levels:
            own = level.Level(opened, entry.number)
            found, pictures = liquids.open_seas(own)
            falling.update({entry.number: one for one in weather.made(own)})
            halos.update({(entry.number, one.number): len(one.places) for one in lamps.made(own) if isinstance(one, lamps.Lamps)})
            given.update({(entry.number, *emitter.number): len(emitter.places) for one in emitters.made(own) for emitter in one.emitters})
            if entry.number == 3:
                self.assertEqual(sum(len(one.spots.matrices) for one in lamps.sweepers(own)), 87)      # some hidden at the start
            if entry.number == 14:
                turning = [what for what in ambient.movements(own)[0].values() if isinstance(what, ambient.Moves) and what.seconds < 3]
                self.assertEqual(len(turning), 40)                             # 39 lamps, two seconds a turn, and one of class 4908
                self.vats(own)
            if entry.number == 9:
                self.troopers(own)
            if found:
                heights[entry.number] = [round(sea['level'], 1) for sea in found]
            for sea in found:
                self.assertTrue({sea['flat'], *(wave[0] for wave in sea['waves'])} <= set(pictures))
                self.assertEqual(len(effects.OpenSea(sea).frame((0.0, 0.0, sea['level'] + 5), (1.0, 0.0, 0.0))['runs']) in (0, 3, 4), True)
        self.assertEqual(heights, {1: [108.5], 6: [47.0], 8: [117.8], 9: [408.2], 11: [60.0, 538.0], 13: [89.0], 16: [68.6], 18: [90.0],
                                   20: [74.5]})
        self.assertEqual({n: type(one).__name__ for n, one in falling.items()}, {1: 'Rain', 7: 'Flurry', 15: 'Rain', 19: 'Snow'})
        self.assertEqual(len(falling[7].s['boxes']), 4)
        self.assertEqual(halos, {(4, 3325): 4, (6, 3325): 32, (7, 3325): 28, (12, 3325): 7, (13, 3325): 29, (16, 4337): 64})
        for key, count in {(3, 4092, 'characters_missions'): 5, (3, 2198, 'mobys'): 4, (9, 803, 'mobys'): 4, (9, 3260): 3,
                           (9, 3343, 'characters_missions'): 4,
                           (19, 4551, 'mobys_mission_12'): 68, (20, 1134, 'crates'): 2}.items():
            self.assertEqual(sum(places for found, places in given.items() if found[:len(key)] == key), count)
        rain, eye = falling[1], np.array([288.17, 402.72, 118.99])             # where the level starts
        rain.step(120, eye, np.array([0.54, 0.84, -0.07]))
        self.assertGreater(len(rain.rings['life']), 100)                       # its swamp
        self.assertAlmostEqual(float(np.median(rain.splashes['position'][:, 2])), 115.2, places=1)

    def vats(self, own):
        settings, pictures = liquids.vats(own)
        self.assertEqual((len(settings), len(pictures)), (12, 1))
        np.testing.assert_allclose(settings[0]['corners'], [(247.22, 205.75), (234.55, 222.43), (318.31, 299.48), (327.66, 290.2)], atol=0.01)
        bubbles = next(one for one in emitters.made(own, effects.Vats(settings))[0].emitters if isinstance(one, emitters.Bubbles))
        self.assertEqual(len(bubbles.places), 12)

    def troopers(self, own):
        torsos = emitters.torsos(own)
        self.assertEqual((torsos[0].zone, sum(len(one.matrices) for one in torsos)), ('characters_missions', 43))
        legs = emitters.troopers(own)[0][1]
        off = np.linalg.norm(torsos[0].at(0.0, None)[0][:, 3] - torsos[0].hips.where(0)[0], axis=1)
        plays = [getattr(torsos[0].hips.found.get(o['index']), 'plays', None) for o in legs]
        upright = np.array([slots is None or slots[0] in (0, 1) for slots in plays])
        self.assertEqual(upright.sum(), 18)
        np.testing.assert_allclose(off[upright], 1.566, atol=0.01)             # as in the running game, where the others are lower:
        self.assertTrue(((off[~upright] > 1.3) & (off[~upright] < 1.57)).all(), off)      # 1.32 in sequence 14, 1.41 to 1.52 as they walk


class DiscTests(unittest.TestCase):
    def level(self, number):
        if not Path(ISO or '\0').is_file():
            self.skipTest('RAC1_ISO is not set')
        from nwo.games.ps2 import disc, level
        opened = disc.Disc(ISO)
        self.addCleanup(opened.close)
        return level.Level(opened, number)

    def settings(self, number):
        from nwo.games.ps2 import world
        level = self.level(number)
        return level, *liquids.settings(level, world.World(level).sets[0, 1])

    def test_the_pools_of_novalis_are_as_the_running_level_has_them(self):
        from nwo.games.ps2 import live, runtime
        level, found, pictures = self.settings(1)
        program = runtime.Program(level)
        running, shown = live.own_effects(program)
        packet = int(program.ee.mw[runtime.PACKET >> 2])
        for at in liquids.drawn(level):
            program.ee.call(at, 0)
        self.assertEqual(int(program.ee.mw[runtime.PACKET >> 2]), packet)   # the recording has no strips
        self.assertEqual((found['rain'], running['rain']), (None, None))
        self.assertLessEqual(shown.keys(), pictures.keys())
        ours, theirs = (s['water']['tiles'] for s in (found, running))
        self.assertEqual((len(ours), sum(1 for t in ours if t['mask'])), (21, 18))
        for a, b in zip(ours, theirs):
            self.assertEqual([a[k] for k in ('mask', 'neighbours', 'flat', 'odds', 'layers')],
                             [b[k] for k in ('mask', 'neighbours', 'flat', 'odds', 'layers')])
            self.assertTrue(np.allclose(a['position'] + a['scroll'][2:4] + [a['amount']], b['position'] + b['scroll'][2:4] + [b['amount']]))
        self.assertTrue(np.allclose(found['water']['light'], running['water']['light'], atol=1e-6))
        flow, water = effects.made(found)
        self.assertEqual(len(flow.frame(None, None)['positions']), 1352 * 3)
        self.assertGreater(np.abs(water.shown).max(), 0.01)

    def test_the_pools_of_the_other_levels(self):
        for number, shown, height in ((5, 20, 42.0), (7, 36, 71.5), (11, 14, 136.929), (12, 16, None), (13, 22, 289.0)):
            tiles = [t for t in self.settings(number)[1]['water']['tiles'] if t['mask']]
            self.assertEqual(len(tiles), shown)
            if height is not None:
                self.assertAlmostEqual(tiles[0]['position'][2], height, places=2)

    def test_the_liquids_of_the_other_levels(self):
        for number, kinds in ((2, ['Seas']), (3, ['Seas']), (5, ['Seas', 'Water']), (7, ['Seas', 'Water']), (9, ['Seas']), (14, ['Seas', 'Ice', 'Rain']), (15, ['Puffs']), (11, ['Ocean', 'Sheets', 'Water']), (12, ['Sheets', 'Reservoirs', 'Ice', 'Water']), (16, ['Ocean'])):
            _level, settings, pictures = self.settings(number)
            made = effects.made(settings)
            self.assertEqual([type(m).__name__ for m in made], kinds)
            for effect in made[:3 if number != 14 else 2]:
                frame = effect.frame((400.0, 400.0, 240.0), (1.0, 0.0, 0.0))
                self.assertLessEqual({run[0] for run in frame['runs']} - {None}, pictures.keys())
                self.assertTrue(np.isfinite(frame['positions']).all() and len(frame['positions']) == len(frame['uvs']) == len(frame['colours']))

    def test_which_liquids_come_before_the_objects(self):
        for number, kinds in ((2, ['Seas']), (3, []), (5, ['Seas']), (7, ['Seas']), (8, []), (9, ['Seas']), (11, []), (12, ['Sheets', 'Ice']),
                              (14, ['Ice']), (16, [])):
            level, settings, _pictures = self.settings(number)
            self.assertEqual([type(m).__name__ for m in effects.made(settings, level) if getattr(m, 'first', False)], kinds)

    def test_the_rain_of_batalia(self):
        level, settings, _pictures = self.settings(8)
        self.assertIsNone(settings['water'])
        self.assertEqual((settings['rain']['streaks'], settings['rain']['splashes']), ([0, 1], list(range(2, 12))))
        sea, falls, rain = effects.made(settings, level)
        self.assertEqual(len(sea.frame((0.0, 0.0, 50.0), (1.0, 0.0, 0.0))['positions']), 2940 * 3 * 3)
        self.assertEqual(len(falls.frame((285.0, 237.0, 27.0), None)['positions']), 9138 + 6675)
        rain.step(1, (143.9, 197.4, 40.6), (0.99, -0.09, -0.1))
        self.assertGreater(len(rain.drops['far']), 300)
        self.assertGreater(len(rain.splashes['life']), 50)

    def test_a_ring_of_long_drops_falls_near_its_emitter(self):
        for number, middle, reach in ((8, (178.2, 299.2), 18), (14, (364.6, 349.1), 35)):
            level, settings, _pictures = self.settings(number)
            for away, falls in ((reach - 1, True), (reach + 1, False)):
                rain = next(m for m in effects.made(settings, level) if isinstance(m, effects.Rain))
                rain.step(60, (middle[0] + away, middle[1], 60.0), (1.0, 0, 0))
                long = rain.drops['far'] == 2
                self.assertEqual(bool(long.any()), falls, (number, away))
                if falls:
                    lengths = np.linalg.norm(rain.drops['end'][long] - rain.drops['position'][long], axis=1)
                    self.assertTrue((lengths > 19).all() and (lengths < 31).all())


if __name__ == '__main__':
    unittest.main()
