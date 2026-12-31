"""What the placed objects of Going Commando do while nobody plays: the rules on built objects, and the real disc's levels.

The real-disc tests read RAC2_ISO and skip without it, or when it is another disc than the one that was measured.
"""
import os
import struct
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from nwo.games.ps2 import ambient, disc, emitters, kinds, later, level, roamers, trails

ISO = os.environ.get('RAC2_ISO', '')
LEVELS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 30)


def thing(index, number, position=(0.0, 0.0, 0.0), group=-1, **words):
    settings = bytearray(0x100)
    for at, value in words.items():
        struct.pack_into('<f' if isinstance(value, float) else '<i', settings, int(at[1:], 16), value)
    return dict(index=index, number=number, settings=bytes(settings), group=group, position=position, placed=position, rotation=(0.0, 0.0, 0.0), scale=1.0)


class Room(later.Room):
    """A level of given objects and one path, a square ring of 40 points 10 units apart."""

    def __init__(self, *objects):
        self.number, self.objects, self.kept, self.notes = 0, list(objects), {}, []

    def random(self, o):
        return ambient.Room.random(self, o)

    def path(self, index):
        if index:
            raise ValueError(f'the level has no path {index}')
        side = np.arange(10) * 10.0
        flat = [(x, 0) for x in side] + [(100, y) for y in side] + [(100 - x, 100) for x in side] + [(0, 100 - y) for y in side]
        return np.array([(x, y, 50, 0) for x, y in flat] + [(0, 0, 50, 0)], float)


def at(movement, *times):
    return movement.sample(np.array(times, float))[:, 3, :3]


class FileTests(unittest.TestCase):
    def test_rows_are_numbers_and_ranges(self):
        self.assertEqual(later.rows_of('3 7-9 12'), [3, 7, 8, 9, 12])

    def test_a_level_takes_its_own_part_and_only_with_its_own_table(self):
        lines = 'level 1 0000000a\nhidden 1\nlevel 2 0000000b\nhidden 4-5\nroams 10-12\nidle 7 3 held\nplays 2 6\nsize 0.5 8\ncolour 0102ff 9\nplace 3 1 2 3 0 0 1\n'
        lv = SimpleNamespace(game='rac2', number=2, gameplay=lambda: b'')
        with mock.patch.object(later, 'DATA', mock.MagicMock()) as folder, mock.patch.object(later, 'table_code') as code:
            folder.__truediv__.return_value.read_text.return_value = lines
            code.return_value = 0xB
            found = later.Starts(lv)
            self.assertEqual((found.hidden, found.idles, found.plays, found.sizes), ({4, 5}, {7: (3, False)}, {6: 2}, {8: 0.5}))
            self.assertEqual(found.roams, {10, 11, 12})
            self.assertEqual((found.colours, found.places), ({9: (1, 2, 255)}, {3: ([1, 2, 3], (0, 0, 1))}))
            code.return_value = 0xC
            other = later.Starts(lv)
            self.assertFalse(other.known or other.hidden or other.places)

    def test_other_games_have_none(self):
        self.assertFalse(later.Starts(SimpleNamespace(game='rac3', number=1)).known)


class RuleTests(unittest.TestCase):
    def test_a_lift_waits_rises_waits_and_comes_down(self):
        lift = later.lift(None, thing(0, 4678, x70=3.0, x74=60, x78=120, x7C=60, x80=60))
        np.testing.assert_allclose(at(lift, 0.5, 2, 3.5, 4.5, 5)[:, 2], [0, 1.5, 3, 1.5, 0], atol=1e-6)

    def test_a_belt_starts_where_its_share_puts_it(self):
        belt = later.belt(None, thing(0, 4870, x70=49.5, x74=-49.5, x78=3000, x80=0.5))
        self.assertEqual((belt.seconds, belt.start), (50.0, 25.0))
        np.testing.assert_allclose(at(belt, 0, 25)[:, 1], [49.5, 0], atol=1e-6)

    def test_an_orbit_keeps_its_distance_and_sets_out_the_way_it_faces(self):
        o = thing(0, 3072, (500.0, 290.0, 500.0))
        orbit = later.orbiting(Room(o), o)
        places = at(orbit, *np.linspace(0, orbit.seconds, 9))
        np.testing.assert_allclose(np.linalg.norm(places - later.ORBITED, axis=1), 90, atol=1e-6)
        np.testing.assert_allclose(places[-1], o['position'], atol=1e-6)
        way = at(orbit, 0, 1e-3) @ np.array([1, 0, 0])
        self.assertGreater(way[1], way[0])

    def test_a_group_of_ships_is_spread_over_its_path_and_shares_it(self):
        ships = [thing(k, 2480, group=5, x0=0 if k else -1, x8=30.0) for k in range(4)]
        room = Room(*ships)
        starts = np.concatenate([at(later.ship(room, o), 0) for o in ships])
        gaps = np.linalg.norm(starts[:, None] - starts[None], axis=2) + 1e3 * np.eye(4)
        self.assertGreater(gaps.min(), 30)

    def test_two_classes_can_swim_in_one_group(self):
        room = Room(*(thing(k, 2155 if k % 2 else 2157, group=5, x0=0, x8=6.0, xC=18.0) for k in range(4)))
        self.assertEqual(sorted(later._fleet(room, o)[0] for o in room.objects), [0, 1, 2, 3])

    def test_a_convoy_keeps_its_distances(self):
        room = Room(thing(0, 2264, x0=0, x4=-1), thing(1, 2168, x0=0, x4=0), thing(2, 2168, x0=0, x4=1))
        found = later.convoy(room, room.objects[0])
        self.assertEqual(sorted(found), [0, 1, 2])
        first, second = (at(found[k], 3, 9) for k in (0, 1))
        np.testing.assert_allclose(np.linalg.norm(first - second, axis=1), later.TOWS[2264][1], atol=0.2)

    def test_debris_rises_waits_and_sinks_and_comes_round(self):
        o = thing(0, 2223, x20=10.0, x24=40.0, x28=5.0, x2C=10.0, x30=4.0, x34=5.0)
        found = later.RULES[2223](Room(), o)
        heights = at(found, *np.arange(0, found.seconds, 0.1))[:, 2]
        rise = np.ptp(heights) - 10             # the bob is five units each way
        self.assertTrue(9 < rise < 40.1, rise)
        np.testing.assert_allclose(at(found, 0), at(found, found.seconds - 1e-6), atol=0.01)

    def test_a_platform_stands_above_what_it_names(self):
        room = Room(thing(0, 2220, (1.0, 2.0, 3.0)), thing(1, 2225, x10=-1, x58=0))
        self.assertEqual(later.RULES[2225](room, room.objects[1]).position, (1, 2, 18))


class MoverTests(unittest.TestCase):
    def mover(self, **more):
        return roamers.Mover(None, (0, 0, 0), 0.0, 0.002, 0.05, 0.003, 0.1, flies=True, **more)

    def test_it_speeds_up_keeps_its_speed_and_stops_there(self):
        mover, speeds = self.mover(near=0.1), []
        for _tick in range(400):
            there = mover.step((10, 0, 0))
            speeds.append(mover.speed())
        self.assertTrue(there)
        self.assertAlmostEqual(speeds[0], 0.002)
        self.assertAlmostEqual(max(speeds), 0.05)
        self.assertLess(abs(mover.x - 10), 0.2)
        self.assertLess(speeds[-1], 0.003)

    def test_it_turns_to_its_goal_before_it_goes(self):
        mover = self.mover()
        mover.step((-10, 0.1, 0))
        self.assertEqual(mover.speed(), 0)
        for _tick in range(200):
            mover.step((-10, 0.1, 0))
        self.assertLess(mover.x, -3)


@unittest.skipUnless(os.path.isfile(ISO), 'RAC2_ISO names no disc image')
class DiscTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        opened = disc.Disc(ISO)
        cls.addClassCleanup(opened.close)
        if not later.starts(level.Level(opened, 0)).known:
            raise unittest.SkipTest('another disc than the one that was measured')
        cls.levels = {n: level.Level(opened, n) for n in LEVELS}

    def test_every_level_is_known_and_no_rule_stumbles(self):
        for n, lv in self.levels.items():
            with self.subTest(level=n):
                self.assertTrue(later.starts(lv).known)
                found, notes = ambient.movements(lv)
                self.assertEqual(notes, [])
                for movement in found.values():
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

    def test_what_the_game_hides_is_in_the_hidden_zone(self):
        lv = self.levels[19]
        hidden = later.starts(lv).hidden
        o = next(o for o in later.Room(lv).objects if o['index'] in hidden)
        self.assertEqual(later.zone(lv, o, kinds.load('rac2')), kinds.HIDDEN)
        self.assertGreater(len(hidden), 800)

    def moving(self, n, number):
        """[the movements of a class that a level lets go by themselves]."""
        found = ambient.movements(self.levels[n])[0]
        return [found[o['index']] for o in later.Room(self.levels[n]).objects if o['number'] == number and isinstance(found.get(o['index']), ambient.Moves)]

    def test_roamers_go_as_fast_and_far_as_in_the_running_game(self):
        # level, class: how many, most speed, and how far one gets from where it was within twenty seconds
        for (n, number), (count, speed, far) in {(0, 2827): (4, 3, 7), (1, 2466): (13, 3, 11), (4, 4022): (69, 2.5, 5), (6, 3504): (17, 4, 8), (9, 3343): (8, 2, 6),
                                                 (17, 2952): (55, 2.5, 5), (18, 3828): (5, 7.5, 40), (20, 3809): (15, 2, 8)}.items():
            with self.subTest(level=n, number=number):
                own = self.moving(n, number)
                self.assertEqual(len(own), count)
                for one in own:
                    places = one.sample(np.arange(0, one.seconds, 0.1))[:, 3, :3]
                    self.assertLess(np.percentile(np.linalg.norm(np.diff(places[:, :2], axis=0), axis=1), 90) * 10, speed * 1.25)
                    self.assertLess(np.linalg.norm(places[:200, :2] - places[0, :2], axis=1).max(), far * 1.5)
                    ends = one.sample(np.array([0.0, one.seconds - 1e-6]))
                    np.testing.assert_allclose(ends[0], ends[1], atol=0.1)
                self.assertGreater(len({slot for one in own for slot in one.slots()}), 1)

    def test_fighters_stay_in_their_ball(self):
        own = self.moving(25, 2391) + self.moving(25, 2428)
        self.assertEqual(len(own), 20)
        for one in own:
            places = one.sample(np.arange(0, one.seconds, 0.2))[:, 3, :3]
            self.assertLess(np.linalg.norm(places - 512, axis=1).max(), 260)
            self.assertTrue(8 < np.median(np.linalg.norm(np.diff(places, axis=0), axis=1)) * 5 < 25)

    def test_the_torso_goes_with_its_legs(self):
        lv = self.levels[9]
        group = next(one for one in emitters.torsos(lv) if later.starts(lv).roams & set(one.hips.rows))
        for clock in (0.0, 4.0, 9.0):
            off = np.linalg.norm(group.at(clock, None)[0][:, 3] - group.hips.where(clock * 60)[0], axis=1)
            self.assertTrue(((off > 1) & (off < 2)).all(), off)
        self.assertGreater(np.linalg.norm(group.at(0.0, None)[0][:, 3] - group.at(4.0, None)[0][:, 3], axis=1).max(), 1)

    def test_ships_trail_bands_and_halos_in_their_zones(self):
        lv = self.levels[20]
        (bands, pictures), halos = trails.bands(lv), trails.halos(lv)
        self.assertEqual([(one.zone, len(one.sizes)) for one in bands], [(one.zone, len(one.sizes)) for one in halos])
        self.assertEqual((sum(len(one.sizes) for one in bands), len(pictures)), (76, 1))       # 16 ships with three engines, 14 with two
        one, halo = bands[0], halos[0]
        places, axes, starts = one.fleet(5.0)
        one.level_time = halo.level_time = 5.0
        eye = places[0] + (10, 10, 5)
        frame = one.frame(eye, (1, 0, 0))
        self.assertGreaterEqual(len(frame['positions']), 18)
        self.assertGreaterEqual(len(halo.frame(eye, (1, 0, 0))['particles']['size']), 6)
        self.assertLess(((starts[0] - places[0]) * axes[0, 0]).sum(), -1)            # behind the ship
        self.assertEqual(len(one.frame(places[0] + 1e4, (1, 0, 0))['positions']), 0)

    def test_fighters_leave_an_exhaust(self):
        found = emitters.made(self.levels[25])[0]
        ships = next(one for one in found.emitters if isinstance(one, trails.Exhaust))
        for _tick in range(30):
            found.step(1, ships.at(30)[0][0] + 3, (1, 0, 0))
        rows = found.living[trails.JET]
        self.assertGreaterEqual(len(rows), 25)
        places, axes = ships.at(found.now)
        own = rows.i[:, 11]
        along = ((rows.position - places[own]) * axes[own, 0]).sum(1)
        self.assertTrue((along < 0).all() and (along > -5).all())


if __name__ == '__main__':
    unittest.main()
