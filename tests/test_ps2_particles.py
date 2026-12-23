"""The hand-written particles and point lights of Ratchet & Clank on built data, and what the levels of the real disc give them.

The real-disc tests read RAC1_ISO and skip without it.
"""
import os
import types
import unittest
from pathlib import Path

import numpy as np

from nwo.games.ps2 import lights, liquids, particles
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')
AHEAD = np.array([1.0, 0, 0])


class Steady(particles.Emitter):
    """Gives ``count`` particles that stay in place a tick at each place in reach."""
    reach = 50.0

    def __init__(self, places, count=1, life=20):
        super().__init__(places)
        self.count, self.life, self.asked = count, life, []

    def tick(self, e, on):
        self.asked.append(len(on))
        n = len(on) * self.count
        e.make(59, n, colour=0x80FFFFFF, life=self.life, size=particles.UNIT, position=np.repeat(self.places[on], self.count, 0), far=64)


class EngineTests(unittest.TestCase):
    def engine(self, *emitters):
        return particles.Particles(list(emitters), lambda _kind: [7])

    def test_a_timer_fires_at_one_and_rests_at_nought(self):
        values = np.array([3, 1, 0], np.int16)
        self.assertEqual(particles.timer(values).tolist(), [False, True, True])
        self.assertEqual(values.tolist(), [2, 0, 0])

    def test_only_places_in_reach_give(self):
        emitter = Steady([[0, 0, 0], [500, 0, 0]])
        self.engine(emitter).step(1, (0, 0, 0), AHEAD)
        self.assertEqual(set(emitter.asked), {1})

    def test_the_first_step_fills_the_level_and_later_ones_do_not(self):
        emitter = Steady([[0, 0, 0]])
        engine = self.engine(emitter)
        engine.step(1, (0, 0, 0), AHEAD)
        self.assertEqual(len(emitter.asked), particles.WARM_UP)
        engine.step(2, (1, 0, 0), AHEAD)
        self.assertEqual(len(emitter.asked), particles.WARM_UP + 2)

    def test_particles_end(self):
        engine = self.engine(Steady([[0, 0, 0]], life=20))
        engine.step(1, (0, 0, 0), AHEAD)
        self.assertLessEqual(len(engine), 21)
        self.assertGreater(len(engine), 15)

    def test_too_many_shorten_the_reach(self):
        engine = self.engine(Steady([[k / 4, 0, 0] for k in range(200)], count=5, life=30))
        engine.step(400, (0, 0, 0), AHEAD)
        self.assertLess(engine.share, 1.0)
        self.assertLessEqual(len(engine), particles.MOST)

    def test_a_frame_has_what_is_drawn(self):
        engine = self.engine(Steady([[1, 2, 3]]))
        engine.step(1, (0, 0, 0), AHEAD)
        found = engine.frame((0, 0, 0), AHEAD)['particles']
        self.assertEqual({len(v) for v in found.values()}, {len(engine)})
        self.assertEqual(set(found['texture'].tolist()), {7})
        self.assertEqual(set(found['far'].tolist()), {64.0})
        self.assertTrue(np.allclose(found['position'], [2, 3, 1]))   # the viewer's axes, Y up


class LightTests(unittest.TestCase):
    def flicker(self, box=None):
        return lights.Flicker(np.zeros(3), np.array([[1.0, 0, 0], [0, 1.0, 0]]), (5, 9), 40.0, 15.0, 0.0, box, np.random.default_rng(1))

    def test_a_flicker_stays_between_its_colours_and_moves_smoothly(self):
        light = self.flicker()
        colours = np.array([light.tick(np.zeros(3))[2] for _ in range(300)])
        self.assertTrue(np.allclose(colours.sum(1), 1))
        self.assertLess(colours.min(), 0.05)
        self.assertLess(np.abs(np.diff(colours, axis=0)).max(), 0.4)

    def test_a_flicker_fades_in_the_last_quarter_of_its_reach(self):
        self.assertAlmostEqual(self.flicker().tick(np.array([35.0, 0, 0]))[2].sum(), 0.5)
        self.assertAlmostEqual(self.flicker().tick(np.array([20.0, 0, 90.0]))[2].sum(), 1.0)   # height does not count
        self.assertIsNone(self.flicker().tick(np.array([40.0, 0, 0])))

    def test_a_flicker_needs_its_box(self):
        box = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0], [0, 0, 0]])
        self.assertIsNotNone(self.flicker(box).tick(np.array([1.9, 0, 0])))
        self.assertIsNone(self.flicker(box).tick(np.array([2.1, 0, 0])))

    def test_a_runner_rests_at_the_end_of_its_wire(self):
        runner = lights.Runner(np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]))
        places = [runner.tick(None) for _ in range(300)]
        self.assertIsNone(places[0])
        self.assertAlmostEqual(places[12][0][0], 1.0)
        self.assertEqual(sum(p is None for p in places[1:160]), lights.Runner.REST)

    def test_the_viewer_keeps_the_eight_nearest(self):
        effects = live_effects.Effects.__new__(live_effects.Effects)
        own = types.SimpleNamespace(lights=lambda: [((float(k), 0.0, 0.0), 1.0, (1, 1, 1), 0.0) for k in range(12)])
        effects.made, effects.frames, effects.looped = [own], [], False
        view = types.SimpleNamespace(_eye=(11.0, 0.0, 0.0), _hidden_zones=set())
        self.assertEqual(sorted(light[0][0] for light in effects.lights(view)), [float(k) for k in range(4, 12)])


@unittest.skipUnless(ISO and Path(ISO).exists(), 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    def level(self, number):
        from nwo.games.ps2 import disc, level
        return level.Level(disc.Disc(ISO), number)

    def test_the_emitters_of_some_levels(self):
        for number, names in ((0, {'Smoke'}), (2, {'Vents', 'Rays'}), (6, {'Cables', 'Gas', 'Rays'}), (10, {'Directed', 'Points', 'Drops', 'Scanners', 'Rays'}),
                              (12, {'Snow', 'Rays'})):
            with self.subTest(level=number):
                engine, = particles.made(self.level(number))
                self.assertLessEqual(names, {type(emitter).__name__ for emitter in engine.emitters})

    def test_orxon_runs_within_its_limits(self):
        engine, = particles.made(self.level(10))
        engine.step(300, engine.emitters[0].places[0], AHEAD)
        found = engine.frame(None, None)['particles']
        self.assertGreater(len(engine), 100)
        self.assertLess(len(engine), particles.LIMIT)
        self.assertTrue(np.isfinite(found['position']).all() and np.isfinite(found['size']).all())
        self.assertLess(found['size'].max(), 100)

    def test_the_recording_leaves_them_out(self):
        for number in (0, 1, 6, 10):
            with self.subTest(level=number):
                level = self.level(number)
                self.assertTrue(liquids.drawn_here(level))
                self.assertTrue(particles.drawn(level))
        self.assertEqual(lights.drawn(self.level(6)), lights.MADE[6])

    def test_the_lights_of_the_levels(self):
        for number, kinds in ((0, []), (1, ['Flicker']), (6, ['Flicker'] * 4), (10, ['Runner'] * 2), (15, ['Shocks']), (17, ['Shocks'])):
            with self.subTest(level=number):
                made = lights.made(self.level(number))
                self.assertEqual([type(source).__name__ for effect in made for source in effect.sources], kinds)


if __name__ == '__main__':
    unittest.main()
