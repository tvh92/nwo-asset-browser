"""What the placed objects and the scenery of Up Your Arsenal do while nobody plays: the rules on built objects, and the real disc's levels.

The real-disc tests read RAC3_ISO and skip without it, or when it is another disc than the one that was measured.
"""
import os
import struct
import unittest
from types import SimpleNamespace

import numpy as np

from nwo.games.ps2 import ambient, arsenal, attached, disc, kinds, later, level, movers, patrols

ISO = os.environ.get('RAC3_ISO', '')
LEVELS = (*range(1, 15), *range(16, 25), *range(26, 37))


def thing(number, position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), size=0x200, **words):
    settings = bytearray(size)
    for at, value in words.items():
        struct.pack_into('<f' if isinstance(value, float) else '<i', settings, int(at[1:], 16), value)
    return dict(index=0, number=number, settings=bytes(settings), group=-1, position=position, placed=position, rotation=rotation, scale=1.0)


def at(movement, *times):
    return movement.sample(np.array(times, float))


class RuleTests(unittest.TestCase):
    def test_between_waits_at_both_ends(self):
        found = arsenal.between(thing(1), (0, 0, 0), (8, 0, 0), 2.0, 1.0)
        np.testing.assert_allclose(at(found, 0, 1, 2, 2.9, 4, 5, 5.9)[:, 3, 0], [0, 4, 8, 8, 4, 0, 0], atol=1e-6)
        self.assertEqual(found.seconds, 6)

    def test_a_piston_falls_by_its_height_and_rises(self):
        found = arsenal.piston(None, thing(5570, (1.0, 2.0, 9.0), x4=10, x8=60, xC=30, x10=20, x18=4.0))
        heights = at(found, 0, 10 / 60, 40 / 60, 100 / 60, 119 / 60)[:, 3, 2]
        np.testing.assert_allclose(heights, [9, 5, 5, 9, 9], atol=1e-6)

    def test_a_clock_hand_goes_round_in_a_minute(self):
        found = arsenal.hand(None, thing(3741))
        quarter = at(found, 14.5)[0, :3, :3]
        np.testing.assert_allclose(quarter @ quarter @ quarter @ quarter, np.eye(3), atol=1e-6)


class GoerTests(unittest.TestCase):
    """The walkers' mover, on no ground."""

    def goer(self, **more):
        room = SimpleNamespace(random=lambda o: np.random.default_rng(1))
        return patrols.Goer(room, thing(1), **dict(dict(most=6, gain=16, turn=800, spin=1000, flies=True), **more))

    def test_it_strides_the_way_it_faces_and_stops_near_its_goal(self):
        goer = self.goer()
        for _tick in range(20):
            goer.strides((0.0, 20.0, 0.0))                  # which is to its left
        self.assertAlmostEqual(goer.speed() * 60, 20 * 16 / 60, places=6)
        self.assertAlmostEqual(goer.y, 0.0)
        goer = self.goer()
        for _tick in range(200):
            goer.strides((5.0, 0.0, 0.0))
        self.assertAlmostEqual(goer.x, 4.5, places=1)

    def test_one_that_banks_leans_as_far_as_it_slides(self):
        goer = self.goer(banks=True)
        goer.vx, goer.yaw = 0.05, -np.pi / 2                # it turned faster than its speed can follow
        goer.strides((0.05, -20.0, 0.0))
        side = goer.vx
        self.assertAlmostEqual(goer.row()[3], 0.3 * np.radians(70) * side / 0.1)


class MoverTests(unittest.TestCase):
    PLACE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [13, 10, 5, 1]], float)

    def mover(self, **words):
        return movers.Mover(thing(movers.MOVER, (10.0, 10.0, 5.0), **words))

    def test_a_group_turns_about_its_mover(self):
        found = self.mover(x18=90.0).movement(self.PLACE)
        self.assertAlmostEqual(found.seconds, 4.0, places=2)
        now = at(found, found.seconds / 4)[0]
        np.testing.assert_allclose(now[3, :3], (10, 13, 5), atol=1e-6)
        np.testing.assert_allclose(now[0, :3], (0, 1, 0), atol=1e-6)

    def test_or_each_about_itself(self):
        found = self.mover(x18=90.0, x1C=1).movement(self.PLACE)
        now = at(found, found.seconds / 4)[0]
        np.testing.assert_allclose(now[3, :3], (13, 10, 5), atol=1e-6)
        np.testing.assert_allclose(now[0, :3], (0, 1, 0), atol=1e-6)

    def test_one_without_a_speed_does_nothing(self):
        self.assertFalse(self.mover().moves())


class OtherGameTests(unittest.TestCase):
    def test_nothing_is_attached_or_turned(self):
        lv = SimpleNamespace(game='rac4', number=1)
        self.assertEqual(attached.made(lv), [])
        self.assertFalse(any(movers.made(lv).values()))


@unittest.skipUnless(os.path.isfile(ISO), 'RAC3_ISO names no disc image')
class DiscTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        opened = disc.Disc(ISO)
        cls.addClassCleanup(opened.close)
        if not later.starts(level.Level(opened, 1)).known:
            raise unittest.SkipTest('another disc than the one that was measured')
        cls.levels = {n: level.Level(opened, n) for n in LEVELS}

    def test_every_level_is_known_and_no_rule_stumbles(self):
        for n, lv in self.levels.items():
            with self.subTest(level=n):
                self.assertTrue(later.starts(lv).known)
                found, notes = ambient.movements(lv)
                self.assertEqual(notes, [])
                for movement in [*found.values(), *movers.made(lv)['ties'].values()]:
                    if isinstance(movement, ambient.Moves):
                        self.assertTrue(np.isfinite(movement.sample(np.linspace(0, movement.seconds, 7))).all())

    def test_no_enemy_or_animal_jumps_even_where_its_walk_repeats(self):
        for n, lv in self.levels.items():
            found = ambient.movements(lv)[0]
            for row in later.starts(lv).roams:
                movement = found.get(row)
                if isinstance(movement, ambient.Moves):
                    ticks = np.append(np.arange(0, movement.seconds, 1 / 60), 0.0)
                    steps = np.linalg.norm(np.diff(movement.sample(ticks)[:, 3, :3], axis=0), axis=1)
                    self.assertLess(steps.max(), 0.4, f'level {n}, object {row}')

    def test_those_on_a_path_take_as_long_as_in_the_running_game(self):
        # there and back with both rests, in ticks: the least and the most of the running levels; where the rests differ, a few more
        for n, row, least, most in ((1, 465, 640, 650), (2, 354, 740, 860), (4, 545, 825, 860), (10, 653, 695, 710)):
            seconds = ambient.movements(self.levels[n])[0][row].seconds
            self.assertTrue(least <= seconds * 60 <= most, f'level {n}, object {row}: {seconds * 60:.0f} ticks')

    def test_those_that_stray_stay_about_their_place(self):
        for n, number, reach, most in ((5, 7132, 10, 2.5), (8, 6505, 10, 2.0), (16, 5821, 8, 1.5), (2, 6619, 8, 6.0)):
            lv = self.levels[n]
            found, things = ambient.movements(lv)[0], later.Room(lv).objects
            rows = [row for row in later.starts(lv).roams if things[row]['number'] == number]
            self.assertTrue(rows)
            for row in rows:
                if not isinstance(found.get(row), ambient.Moves):
                    continue
                places = found[row].sample(np.arange(0, found[row].seconds, 1 / 60))[:, 3, :3]
                self.assertLess(np.linalg.norm(places[:, :2] - things[row]['position'][:2], axis=1).max(), reach + 2, f'level {n}, object {row}')
                pace = np.linalg.norm(np.diff(places[:, :2], axis=0), axis=1) * 60
                self.assertLess(np.percentile(pace, 75), most * 1.1, f'level {n}, object {row}')

    def test_scenery_turns_where_the_game_turns_it(self):
        counts = {n: len(movers.made(self.levels[n])['ties']) for n in (5, 11, 21)}
        self.assertEqual(counts, {5: 47, 11: 60, 21: 165})
        self.assertEqual(len(movers.made(self.levels[11])['mobys']), 231)       # the asteroids

    def test_soldiers_have_their_upper_half_and_it_goes_with_them(self):
        group = next(one for one in attached.made(self.levels[10]) if one.number == 5648 and one.zone != kinds.HIDDEN)
        self.assertEqual(len(group.matrices), 10)
        legs = group.frames.where
        for clock in (0.0, 3.0):
            off = np.linalg.norm(group.at(clock, None)[0][:, 3] - legs(clock * 60)[0], axis=1)
            self.assertTrue(((off > 1) & (off < 2)).all(), off)
        self.assertGreater(np.linalg.norm(group.at(0.0, None)[0][:, 3] - group.at(1.5, None)[0][:, 3], axis=1).max(), 1)

    def test_what_code_makes_has_a_mesh_in_its_level(self):
        for n, lv in self.levels.items():
            there = {number for number, start, *_rest in lv.classes('moby') if start > 0}
            self.assertLessEqual({number for number, _slot in later.starts(lv).makes}, there, f'level {n}')


if __name__ == '__main__':
    unittest.main()
