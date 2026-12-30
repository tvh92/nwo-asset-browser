import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nwo.games.jak import falls, goal, pools, source, sparks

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


class SparkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / 'parts.gc').write_text(PARTS, encoding='utf-8')
        self.tables = sparks.Tables(self.folder, ('parts.gc',))

    def test_fields_are_drawn_by_lot(self):
        drawn = self.tables.launcher(4).draw(lambda: 0.5)
        self.assertEqual((drawn['num'], drawn['timer']), (4.0, 135))      # 60 + half of 150 ticks
        self.assertAlmostEqual(drawn['rotvel-z'], 0.3 * 65536 / 360)      # one of two steps
        drawn = self.tables.launcher(1).draw(lambda: 0.25)
        self.assertEqual(drawn['scale-x'], 2 * 4096)
        self.assertEqual(drawn['scale-y'], drawn['scale-x'])
        with self.assertRaises(ValueError):
            self.tables.launcher(5)

    def test_a_particle_moves_turns_into_the_next_and_dies(self):
        particles = sparks.Particles(self.tables)
        particles.launch(1, np.zeros(3))
        self.assertEqual(particles.sprites(), {})                         # it shows from its first step on
        particles.step()
        row = particles.sprites()['textures/effects/dot'][0]
        self.assertAlmostEqual(row[1], 0.25)                              # half of 0.1 metres, five times
        self.assertAlmostEqual(row[9], 112 / 128)
        self.assertAlmostEqual(row[6], 10 / 128)
        for _step in range(3):
            particles.step()
        self.assertAlmostEqual(particles.sprites()['textures/effects/dot'][0][6], 200 / 128)
        for _step in range(3):
            particles.step()
        self.assertFalse(particles.live.any())

    def test_a_particle_launches_others_while_it_lives(self):
        particles, burst = sparks.Particles(self.tables), sparks.Burst(*self.tables.group('group-test'), (0, 0, 0))
        counts = []
        for _step in range(12):
            particles.step()
            particles.spawn(burst, np.zeros(3))
            counts.append(int(particles.live.sum()))
        self.assertEqual(counts[0], 1)                                    # the later item was asked before the first one woke it
        self.assertEqual(counts[1:3], [2, 3])
        self.assertEqual(counts[-1], counts[-2])                          # the first is gone, so no more
        self.assertEqual(burst.states[1].flags, 0)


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
        self.assertIn('textures/effects/hotdot', dark.sparks.particles.sprites())


if __name__ == '__main__':
    unittest.main()
