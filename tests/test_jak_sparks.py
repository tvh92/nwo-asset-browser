import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from nwo.games.jak import falls, goal, live_light, parts, pools, source, sparks
from nwo.levels import jak_light, jak_sparks

PARTS = """
(defpartgroup group-test :id 1 :duration (seconds 2) :flags (use-local-clock) :bounds (static-bspherem 0 0 0 8)
  :parts ((sp-item 1 :fade-after (meters 100) :period (seconds 2) :length (seconds 0.017) :binding 2)
          (sp-item 2 :fade-after (meters 80) :falloff-to (meters 100) :flags (start-dead))))
(defpart 1 :init-specs ((:texture (dot effects)) (:num 1.0) (:scale-x (meters 1) (meters 4)) (:scale-y :copy scale-x) (:r 10.0) (:a 128.0)
  (:vel-y (meters 0.1)) (:fade-a -3.2) (:friction 0.5) (:timer (seconds 0.1)) (:flags (bit2 bit3)) (:next-time (seconds 0.05)) (:next-launcher 3)))
(defpart 2 :init-specs ((:texture (dot effects)) (:num 1.0) (:a 64.0) (:timer (seconds 1)) (:flags (bit3))))
(defpart 3 :init-specs ((:r 200.0)))
(defpart 4 :init-specs ((:num 1.0 6.0) (:rotvel-z (degrees -0.3) 1 (degrees 0.6)) (:timer (seconds 0.2) (seconds 0.5))))
(defpart 5 :init-specs ((:sound (new 'static 'sound-spec))))
(defpart 6 :init-specs ((:texture (dot effects)) (:num 1.0) (:r 128.0) (:a 128.0) (:timer (seconds 0.1)) (:flags (bit12))))
(defpart 7 :init-specs ((:num 1.0) (:timer (seconds 1))))
(defpart 8 :init-specs ((:num 1.0) (:rot-x 5) (:r 4096.0) (:g 2048.0) (:b 3072.0) (:timer (seconds 1)) (:flags (aux-list))))
(defpart 9 :init-specs ((:texture (dot effects)) (:num 1.0) (:x (meters 2)) (:a 128.0) (:timer (seconds 1)) (:func 'sparticle-track-root-prim)))
(defpartgroup group-bend :id 4 :bounds (static-bspherem 0 0 0 0) :parts ((sp-item 8)))
(defpartgroup group-track :id 5 :bounds (static-bspherem 0 0 0 0) :parts ((sp-item 9)))
(defpartgroup group-periodic :id 2 :bounds (static-bspherem 0 0 0 1)
  :parts ((sp-item 6 :fade-after (meters 10) :period 50 :length 10) (sp-item 6 :hour-mask #b1000000000000) (sp-item 7)))
(defpartgroup group-solid :id 3 :bounds (static-bspherem 0 0 0 0) :parts ((sp-item 2 :flags (is-3d))))
"""
MOOD_LIVE = """
(defun update-mood-sunken ((arg0 mood-context) (arg1 float) (arg2 int))
  (update-mood-palette arg0 arg1 arg2)
  (update-mood-light arg0 2 0 0 0.875 0.25 arg1 32)
  (update-mood-caustics arg0 4))
"""
MOOD_TABLES = """
(defun make-x-light-kit ((arg0 mood-context)) (let ((v1-0 (-> arg0 light-group 1)))
  (let ((a0-1 (-> v1-0 dir0))) (set! (-> a0-1 direction x) 0.0) (set! (-> a0-1 direction y) 1.0) (set! (-> a0-1 direction z) 0.0))
  (set-vector! (-> v1-0 dir0 color) 0.5 0.25 1.0 1.0) (set! (-> v1-0 dir0 levels x) 0.5)
  (set-vector! (-> v1-0 dir1 direction) 1.0 0.0 0.0 1.0) (set-vector! (-> v1-0 dir1 color) 1.0 1.0 1.0 1.0) (set! (-> v1-0 dir1 levels x) 1.0)
  (set-vector! (-> v1-0 dir2 direction) 0.0 0.0 1.0 1.0) (set-vector! (-> v1-0 dir2 color) 1.0 1.0 1.0 1.0) (set! (-> v1-0 dir2 levels x) 0.0)))
(make-x-light-kit *x-mood*)
"""
INSTALL = os.environ.get('JAK1_OPENGOAL')
DOT = 'textures/effects/dot', 1, False, False


class SparkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / 'parts.gc').write_text(PARTS, encoding='utf-8')
        self.tables = sparks.Tables(self.folder, ('parts.gc',))

    def test_fields_are_drawn_by_lot(self):
        particles = sparks.Particles(self.tables)

        def drawn(number, lot):
            particles.lots = type('Lots', (), {'random': staticmethod(lambda shape: np.full(shape, lot))})
            return particles._draw(np.array([self.tables.index(number)]))
        rows = drawn(4, 0.5)[0][0]
        self.assertEqual((rows[sparks.DRAWN['num']], rows[sparks.AT['timer']]), (4.0, 135))      # 60 + half of 150 ticks
        self.assertAlmostEqual(rows[sparks.AT['rotvel-z']], 0.3 * 65536 / 360)                   # one of two steps
        rows, _has, copied = drawn(1, 0.25)
        self.assertEqual(rows[0, sparks.AT['scale-x']], 2 * 4096)
        self.assertEqual(copied[0, sparks.AT['scale-y']], sparks.AT['scale-x'])
        with self.assertRaises(ValueError):
            self.tables.look(self.tables.index(5), False)          # a sound has no picture

    def test_a_particle_moves_turns_into_the_next_and_dies(self):
        particles = sparks.Particles(self.tables)
        particles.launch(1, np.zeros((1, 3)))
        self.assertEqual(particles.sprites(), {})                         # it shows from its first step on
        particles.step(0)
        row = particles.sprites()[DOT][0]
        self.assertAlmostEqual(row[1], 0.25)                              # half of 0.1 metres, five times
        self.assertAlmostEqual(row[9], 112 / 128)
        self.assertAlmostEqual(row[6], 10 / 128)
        for step in range(1, 4):
            particles.step(5 * step)
        self.assertAlmostEqual(particles.sprites()[DOT][0][6], 200 / 128)
        for step in range(4, 7):
            particles.step(5 * step)
        self.assertFalse(particles.live.any())

    def test_a_particle_launches_others_while_it_lives(self):
        particles = sparks.Particles(self.tables)
        particles.add(self.tables.group('group-test'), np.zeros(3))
        counts = []
        for step in range(12):
            particles.step(5 * step)
            particles.spawn(np.zeros(3), 5 * step)
            counts.append(int(particles.live.sum()))
        self.assertEqual(counts[0], 1)                                    # the later item was asked before the first one woke it
        self.assertEqual(counts[1:3], [2, 3])
        self.assertEqual(counts[-1], counts[-2])                          # the first is gone, so no more
        self.assertFalse(particles.states['active'][particles.states['number'] == 2].any())

    def parts(self, name, place=(0, 0, 0), **more):
        return parts.Parts(self.tables, {}, [(self.tables.group(name), place)], **more)

    def test_a_group_of_a_level(self):
        found = self.parts('group-periodic', tint=(0.5, 1, 1))
        self.assertEqual(len(found.particles.states), 1)                  # one rests at noon, one is not known
        self.assertEqual([number for number, _why in found.skipped], [0])
        particles, counts = found.particles, []
        for step in range(20):
            particles.step(5 * step)
            particles.spawn(np.zeros(3), 5 * step)
            counts.append(int(particles.live.sum()))
        self.assertEqual(counts[:11], [1, 2, 2, 2, 2, 2, 2, 1, 0, 0, 1])  # two steps in ten, seven steps each
        found.reset()
        found.particles.spawn(np.zeros(3), 0)
        found.particles.step(0)
        self.assertEqual(next(iter(found.particles.sprites().values()))[0][6:9].tolist(), [0.5, 0, 0])

    def test_a_clock_that_stands_still(self):
        found, near, planes = self.parts('group-periodic'), np.array((1.0, 0, 0)), np.zeros((0, 4))
        found.advance((50, 0, 0), 0.1, planes)                            # the first picture may come before the camera is set
        self.assertFalse(found.particles.live.any())
        found.advance(near, 0.1, np.array(((1.0, 0, 0, -5),)))            # out of view
        self.assertFalse(found.particles.live.any())
        found.advance(near, 0.1, planes)
        first = found.particles.rows[found.particles.live].copy()
        self.assertTrue(len(first))
        found.advance(near, 0.1, planes)
        np.testing.assert_array_equal(found.particles.rows[found.particles.live], first)

    def test_two_pictures_in_one_step_of_a_clock_that_runs(self):
        found, near, planes = self.parts('group-periodic'), np.array((1.0, 0, 0)), np.zeros((0, 4))
        hidden = np.array(((1.0, 0, 0, -5),))
        found.advance(near, 0.1, hidden, still=False)
        with mock.patch.object(found.particles, 'step') as step:
            found.advance(near, 0.1, planes, still=False)                 # it comes into view: its past is not run
            step.assert_not_called()
            found.advance(near, 0.1 + 1 / 60, planes, still=False)
            step.assert_called_once()

    def test_sparks_behind_a_clock_that_runs(self):
        one = sparks.PoolSparks(self.tables, {})
        one.launch, pool, eye = mock.Mock(), mock.Mock(distance=lambda _eye: 0.0), np.zeros(3)
        one.advance(pool, eye, 10.0, None, still=False)
        self.assertEqual((one.launch.call_count, one.done), (sparks.AT_ONCE, 600 - sparks.CATCH_UP + sparks.AT_ONCE))
        while one.done < 600:
            one.advance(pool, eye, 10.0, None, still=False)
        self.assertEqual(one.launch.call_count, sparks.CATCH_UP)
        one.advance(pool, eye, 20.0, None)
        self.assertEqual((one.launch.call_count, one.done), (2 * sparks.CATCH_UP, 1200))

    def run_group(self, name, place=(1, 2, 3)):
        particles = self.parts(name, place).particles
        particles.spawn(np.zeros(3), 0)
        particles.step(0)
        return particles

    def test_the_shimmer_of_heat(self):
        particles = self.run_group('group-bend')
        self.assertEqual(particles.bends().tolist(), [[1, 2, 3, 1, 0.5, 0.75, 5]])      # lengths, not colours that stop at 255
        self.assertEqual(particles.sprites(), {})
        self.assertEqual(self.run_group('group-track').bends().shape, (0, 7))
        shape = jak_sparks.polygon(5)
        self.assertEqual(shape.shape, (45, 3))
        self.assertEqual(np.bincount(shape[:, 2].astype(int)).tolist(), [5, 25, 15])

    def test_a_particle_that_stays_with_its_actor(self):
        particles = self.run_group('group-track')
        self.assertEqual(next(iter(particles.sprites().values()))[0][:3].tolist(), [1, 2, 3])

    def test_what_an_actor_launches(self):
        def of(kind, **lump):
            return parts.launches(dict(etype=kind, lump=lump), {'x-part'})
        self.assertEqual(of('x-part', **{'art-name': ['group-a']}), ('group-a', 0.0))
        self.assertEqual(of('ecovent'), ('group-part-vent-blue-active', 0.0))
        self.assertEqual(of('eco', **{'eco-info': [2, 1]})[0], 'group-eco-red')
        self.assertEqual(of('ecovent', **{'eco-info': [1, 5]})[0], 'group-part-vent-yellow-active')
        self.assertIsNone(of('eco'))              # a pill
        self.assertIsNone(of('launcher'))
        for more in ({'alt-actor': 3}, {'options': 5}):
            with self.assertRaises(ValueError):
                of('ecovent', **more)

    def test_corners(self):
        flat = np.array(((1, 2, 3, 2, 0, 4, 1, 1, 1, 1, 0.5),), float)
        places, _sizes, _colours, uvs = jak_sparks.corners(flat, False)
        self.assertEqual((places.shape, uvs.shape), ((6, 3), (6, 3)))
        solid = np.array(((1, 2, 3, 2, 0, 4, 1, 1, 1, 1, 0, 0, 0),), float)
        ways = jak_sparks.corners(solid, True)[1]
        self.assertAlmostEqual(float(np.ptp(ways, axis=0).max()), 4)
        self.assertAlmostEqual(float(np.ptp(ways, axis=0).min()), 0)      # flat


class LiveLightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in (('engine/gfx/mood/mood.gc', MOOD_LIVE), (live_light.WATER_FADE, '(defun f () (set-fade! *palette-fade-controls* 3 1.0 2.0 (-> self root trans)))')):
            path = Path(tmp.name) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding='utf-8')
        self.folder, self.light = Path(tmp.name), goal.Light((0.25, 0.75, 0, 0, 0, 0, 0, 0), None, False, mood='update-mood-sunken')

    def test_the_weights(self):
        def pool(x, danger, period=1.0):
            return type('Pool', (), dict(place=np.array((x, 0, 0.0)), period=period, danger=lambda self, seconds: danger))()
        live = live_light.read_live(self.folder, self.light, [pool(0, 0.5), pool(10, 5.0), pool(4, 1.0, None)])
        weights = live.weights(np.zeros(3), 10 / 60)
        self.assertEqual(weights[:2], (0.25, 0.75))
        self.assertAlmostEqual(weights[2], 0.875 + 0.25 * np.cos(42 / 128 * 2 * np.pi))
        self.assertEqual(weights[3:], (0.5, 0.75, 0.25, 0.0, 0.0))        # the nearest that switches; ripples in turn
        self.assertEqual(live.weights(np.array((9.0, 0, 0)), 0)[3], live_light.BRIGHTEST)
        self.assertIsNone(live_light.read_live(self.folder, goal.Light((1.0,), None, False, mood='update-mood-x'), []))

    def test_colours_by_number(self):
        seen = []

        def mix(palettes, weights, tints, whole):
            seen.append((tints.tolist(), whole.tolist()))
            return palettes[0]
        palettes = np.arange(3 * 4, dtype=np.uint8).reshape(1, 3, 4)
        found = live_light.Mix(palettes, np.array(((2, 9, 9, 9, 0), (0, 9, 9, 9, 1), (2, 9, 9, 9, 0))), mix)
        np.testing.assert_array_equal(found.colours((1.0,))[found.index], palettes[0][[2, 0, 2]])
        self.assertEqual(seen, [([[9, 9, 9], [9, 9, 9]], [True, False])])
        np.testing.assert_array_equal(jak_light.numbers(found)[0, :, 0], [1, 0, 1])


class GroupTests(unittest.TestCase):
    def test_a_group_of_lights(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (('gfx/mood/mood-tables.gc', MOOD_TABLES), ('level/level-info.gc', "(define x (new 'static 'level-load-info :name 'x :mood '*x-mood* :mood-func 'update-mood-x))"),
                               ('gfx/sky/sky.gc', ''), ('gfx/mood/mood.gc', '(defun update-mood-x ((arg0 mood-context)) (let ((a (-> arg0 light-group 1)))'
                                                        ' (update-light-kit a (-> arg0 light-group 0 ambi) 0.9)))')):
                path = Path(tmp) / 'engine' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding='utf-8')
            moods, light = goal.Moods(tmp), goal.Light((1.0,), None, False, ambient=(1.0, 0.5, 0.0))
            found = moods.group('x', 1, light)
            np.testing.assert_allclose(found.ambient, (0.9, 0.45, 0))
            self.assertEqual(found.lights[0], ((0.0, 1.0, 0.0), (0.25, 0.125, 0.5)))
            with self.assertRaises(KeyError):
                moods.group('x', 2, light)


@unittest.skipUnless(INSTALL, 'needs JAK1_OPENGOAL')
class InstallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.source = source.JakSource(Path(INSTALL), Path(cls.tmp.name), cache_dir=Path(cls.tmp.name))

    def report(self, name, error):
        self.fail(f'{name}: {error!r}')

    def test_the_falls_of_the_lava_tube(self):
        found = falls.read_falls(self.source, 'lavatube', self.report)
        self.assertEqual(len(found), 26)
        for fall in found:
            self.assertLess(fall.turns, 0)
            places = fall.surface(None, 1.0)[0]
            self.assertLess(np.linalg.norm(places.mean(axis=0) - fall.centre), fall.radius)

    def test_the_sparks_of_a_level(self):
        found = pools.read_pools(self.source, 'sunken', self.source.moods.light('sunken'), self.report)
        dark = next(pool for pool in found if pool.dark_eco)
        self.assertTrue(all(pool.sparks for pool in found))
        eye = dark.centre + (5, 5, 5)
        dark.sparks.advance(dark, eye, 1.0, dark.surface(eye, 1.0)[0])
        self.assertIn('textures/effects/hotdot', {look[0] for look in dark.sparks.particles.sprites()})

    def test_the_particles_of_levels(self):
        for stem, actors, drawn in (('lavatube', 293, 292), ('sunken', 82, 81), ('jungleb', 3, 0), ('title', 0, 0)):
            found, _why, count = parts.read_parts(self.source, stem, self.source.moods.light(stem), pools.entities(self.source, stem))
            self.assertEqual((count, len(found.drawn) if found else 0), (actors, drawn))


if __name__ == '__main__':
    unittest.main()
