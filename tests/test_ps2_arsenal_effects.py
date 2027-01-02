"""What the objects of Up Your Arsenal's levels give off: the new kinds of particle on built ones, and the real disc's levels.

The real-disc tests read RAC3_ISO and skip without it. Their numbers come from the running game (USA disc, SCUS_973.53).
"""
import os
import unittest
from types import SimpleNamespace

import numpy as np

from nwo.games.ps2 import arsenal_effects, disc, level, lights, particles, trails, weather
from nwo.levels import live_effects

ISO = os.environ.get('RAC3_ISO', '')
LEVELS = (*range(1, 15), *range(16, 25), *range(26, 37))


def engine(*emitters):
    return particles.Particles(list(emitters), lambda _kind: list(range(16)))


class KindTests(unittest.TestCase):
    def test_a_fading_one_shrinks_and_fades_evenly(self):
        e = engine()
        arsenal_effects.fades(e, np.zeros((1, 3)), np.array([[0, 0, 0.5]]), np.array([0x80FF0000], np.uint32), np.array([10]), 0.4, 0.0, np.zeros(1), particles.ADDED, 1)
        rows, seen = particles.Rows(e.new[117][0]), []
        for _ in range(20):
            over = particles.fading(rows, e)
            seen.append((rows.size[0] / particles.UNIT, int(rows.colour[0] >> 24)))
            if over.any():
                break
        self.assertEqual(len(seen), 9)
        self.assertAlmostEqual(seen[0][0], 0.32, places=5)
        self.assertEqual(seen[0][1], 102)
        self.assertEqual(seen[-1], (0.0, 0))
        self.assertAlmostEqual(float(rows.position[0, 2]), 5.0, places=5)

    def test_a_draining_one_runs_from_the_ring_to_the_middle(self):
        drain = SimpleNamespace(RADIUS=1.2, WIDE=0.2, colours=(0x80000008, 0x8000308C), rings=np.zeros((1, 3)), turned=np.eye(3)[None])
        e = SimpleNamespace(drain=drain)
        rows = particles.Rows(np.zeros((1, 16), '<u4'))
        rows.life[:], rows.i[:, 12], rows.f[:, 13], rows.i[:, 15] = 51, 0, 0.5, 52
        rows.f[:, 14] = 1.2 / (0.64 * 52)
        particles.draining(rows, e)                          # as in the game: 50 ticks left, a tail of 0.07
        self.assertAlmostEqual(float(np.linalg.norm(rows.position[0])), 1.2, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(rows.f[0, 8:11])), 1.128, places=3)
        self.assertEqual(rows.colour[0], 0x80000008)
        for _ in range(49):
            over = particles.draining(rows, e)
        self.assertLess(np.linalg.norm(rows.position[0]), 0.05)
        self.assertTrue(np.allclose(rows.f[0, 8:11], 0))
        self.assertFalse(over.any())
        self.assertTrue(particles.draining(rows, e).all())

    def test_a_jet_streak_goes_through_its_keys(self):
        streak = arsenal_effects.Tyhrranoids.STREAKS[0]
        colours, sizes = streak.at(np.array([0, 1, 2, 3, 4]))
        self.assertEqual(sizes.tolist(), [90000, 110000, 130000, 215000, 300000])
        self.assertEqual((colours[0], colours[2], colours[4]), (0xAA00AAAA, 0x400060AA, 0x60))


class DrawTests(unittest.TestCase):
    def test_sprites_and_layered_surfaces_say_how_many_numbers_a_place_in_a_texture_has(self):
        sizes = []
        gl = SimpleNamespace(glVertexPointer=lambda *_a: None, glColorPointer=lambda *_a: None, glTexCoordPointer=lambda size, *_a: sizes.append(size))
        view = SimpleNamespace(_gl=gl, GL_FLOAT=0, GL_UNSIGNED_BYTE=0)
        for shape in ((5, 4, 2), (6, 2), (6, 4)):             # four corners a sprite; surfaces with one and two layers
            live_effects.Effects._arrays(view, np.zeros((6, 3), np.float32), np.zeros(shape, np.float32), np.zeros((6, 4), np.uint8))
        self.assertEqual(sizes, [2, 2, 4])


@unittest.skipUnless(ISO, 'RAC3_ISO is not set')
class RealLevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = disc.Disc(ISO)

    def level(self, number):
        return level.Level(self.disc, number)

    def run_one(self, number, kind, ticks=150):
        """The engine with the emitters of one class only, after ``ticks`` beside its first object."""
        made, = arsenal_effects.made(self.level(number))
        made.emitters = [e for e in made.emitters if e.number[0] == kind][:1]
        places = made.emitters[0].where(0)[0]
        eye = places[np.isfinite(places).all(1)][0] + (-7, 0, 2)
        made.step(ticks, eye, np.array([1.0, 0, 0]))
        return made

    def test_the_kinds_and_pictures_are_the_games(self):
        # {(level, class): {kind: picture}}, as the running objects made them
        for (number, kind), own in {(18, 1134): {59: 21, 60: 21}, (5, 7507): {59: 20, 60: 20}, (6, 7132): {86: 0}, (8, 6598): {4: 0}, (31, 5705): {117: 59},
                                    (34, 5589): {117: 72, 120: 72}, (35, 7292): {117: 64, 120: 64}, (11, 2489): {60: 20}, (8, 6775): {53: 28}}.items():
            with self.subTest(level=number, kind=kind):
                made = self.run_one(number, kind)
                self.assertEqual({k: sorted(set(r.b[:, 2].tolist())) for k, r in made.living.items()}, {k: [t] for k, t in own.items()})

    def test_a_force_field_gives_ten_specks_a_tick_up_close_and_fewer_further_off(self):
        self.assertEqual(len(self.run_one(8, 6775)), 390)
        self.assertEqual(len(self.run_one(11, 7415)), 390)
        field = arsenal_effects.Fields.__new__(arsenal_effects.Fields)
        field.boxes, field.colours = np.array([[[2.0, 0, 0], [0, 3.0, 0], [0, 0, 4.0], [100.0, 100, 100]]]), np.array([0x80802020], np.uint32)
        for far, count in ((20, 10), (34, 6), (50, 0)):
            e = engine()
            e.eye = np.array([100.0 + far, 100, 100])
            field.give(e, np.array([0]), field.boxes[:, 3], None)
            rows = particles.Rows(e.new[53][0])
            self.assertEqual(len(rows), count)
            spots = (rows.position - (100, 100, 100.05)) / (2, 3, 4)
            self.assertTrue((np.isclose(np.abs(spots), 1, atol=1e-3).sum(1) >= 2).all())          # on an edge of its box

    def test_every_level_runs(self):
        snow, lit, eye, forward = [], {}, np.array([200.0, 200.0, 100.0]), np.array([1.0, 0, 0])
        for number in LEVELS:
            with self.subTest(level=number):
                lv = self.level(number)
                falling, shining = weather.made(lv), arsenal_effects.point_lights(lv)
                snow += [number] * len(falling)
                lit.update({number: len(made.sources) for made in shining})
                for made in [*arsenal_effects.made(lv), *falling]:
                    made.step(3, eye, forward)
                    self.assertTrue(np.isfinite(made.frame(eye, forward)['particles']['size']).all())
        self.assertEqual(snow, [19])
        self.assertEqual(lit, {31: 28, 36: 33})              # two of the Vid-Comics

    def test_ships_trail_bands_and_halos(self):
        bands, _pictures = trails.bands(self.level(14))
        halos = trails.halos(self.level(14))
        self.assertEqual(sum(len(band.sizes) for band in bands), sum(len(halo.sizes) for halo in halos))      # every engine has both
        self.assertEqual(sorted({tuple(size) for band in bands for size in band.sizes.tolist()}), [(1.0, 7.0), (2.4, 10.0)])

    def test_the_lights_of_a_vid_comic(self):
        made, = arsenal_effects.point_lights(self.level(31))
        self.assertIsInstance(made, lights.Lights)
        made.level_time = 1.0
        made.step(1, np.zeros(3), np.zeros(3))
        for _place, radius, colour, _back in made.lights():
            self.assertTrue(1.9 < radius <= 6 and max(colour) < 2)


if __name__ == '__main__':
    unittest.main()
