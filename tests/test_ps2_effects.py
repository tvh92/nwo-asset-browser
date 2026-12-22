"""The hand-written pools and rain of Ratchet & Clank on built data, and what two levels of the real disc give them.

The real-disc tests read RAC1_ISO and skip without it.
"""
import os
from pathlib import Path
import struct
import types
import unittest

import numpy as np

from nwo.games.ps2 import effects
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')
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

    def test_only_the_shown_parts_are_drawn_in_both_layers(self):
        water = pools(tile(0, mask=0b101), tile(1, 16.0, mask=0))
        made = water.frame(np.array([8.0, 8.0, 20.0]), None)
        self.assertEqual([run[:2] + run[4:] for run in made['runs']], [('a', 0x4464, 0, 192), ('b', 0x1C64, 192, 192)])
        self.assertEqual(len(made['positions']), 384)
        self.assertTrue(np.allclose(made['positions'][:, 1], 5.0))   # the viewer's up
        self.assertEqual(made['positions'][:, 0].min(), -8.0)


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


class DiscTests(unittest.TestCase):
    def program(self, number):
        if not Path(ISO or '\0').is_file():
            self.skipTest('RAC1_ISO is not set')
        from nwo.games.ps2 import disc, level, runtime
        opened = disc.Disc(ISO)
        self.addCleanup(opened.close)
        found = level.Level(opened, number)
        return found, runtime.Program(found)

    def test_the_pools_of_novalis(self):
        _level, program = self.program(1)
        found = program.own_effects()
        self.assertIsNone(found['rain'])
        tiles = [t for t in found['water']['tiles'] if t['mask']]
        self.assertEqual((len(tiles), len(found['water']['tiles'])), (18, 21))
        self.assertEqual({t['odds'] for t in tiles}, {200, 2000})
        self.assertTrue(all(program.picture(texture).shape == (128, 128, 4) for t in tiles for texture, _blend in t['layers']))
        water, = effects.made(found)
        self.assertGreater(np.abs(water.shown).max(), 0.01)

    def test_the_rain_of_batalia(self):
        found, program = self.program(8)
        settings = program.own_effects()
        self.assertIsNone(settings['water'])
        rain, = effects.made(settings, found)
        rain.step(1, (143.9, 197.4, 40.6), (0.99, -0.09, -0.1))
        self.assertGreater(len(rain.drops['far']), 300)
        self.assertGreater(len(rain.splashes['life']), 50)


if __name__ == '__main__':
    unittest.main()
