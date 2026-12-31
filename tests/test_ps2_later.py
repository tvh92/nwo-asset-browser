"""What the placed objects of Going Commando do while nobody plays: the rules on built objects, and the real disc's levels.

The real-disc tests read RAC2_ISO and skip without it, or when it is another disc than the one that was measured.
"""
import os
import struct
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from nwo.games.ps2 import ambient, disc, kinds, later, level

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
        lines = 'level 1 0000000a\nhidden 1\nlevel 2 0000000b\nhidden 4-5\nidle 7 3 held\nplays 2 6\nsize 0.5 8\ncolour 0102ff 9\nplace 3 1 2 3 0 0 1\n'
        lv = SimpleNamespace(game='rac2', number=2, gameplay=lambda: b'')
        with mock.patch.object(later, 'DATA', mock.MagicMock()) as folder, mock.patch.object(later, 'table_code') as code:
            folder.__truediv__.return_value.read_text.return_value = lines
            code.return_value = 0xB
            found = later.Starts(lv)
            self.assertEqual((found.hidden, found.idles, found.plays, found.sizes), ({4, 5}, {7: (3, False)}, {6: 2}, {8: 0.5}))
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

    def test_what_the_game_hides_is_in_the_hidden_zone(self):
        lv = self.levels[19]
        hidden = later.starts(lv).hidden
        o = next(o for o in later.Room(lv).objects if o['index'] in hidden)
        self.assertEqual(later.zone(lv, o, kinds.load('rac2')), kinds.HIDDEN)
        self.assertGreater(len(hidden), 800)


if __name__ == '__main__':
    unittest.main()
