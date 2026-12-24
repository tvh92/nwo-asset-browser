"""What Ratchet & Clank hides when a level starts: the rules on built objects, and the real disc's levels.

The real-disc tests read RAC1_ISO and skip without it.
"""
import os
import struct
import unittest
from types import SimpleNamespace

import numpy as np

from nwo.games.ps2 import ambient, attacks, disc, glows, hidden, kinds, level, liquids, particles, spawned
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')


def thing(index, number, size=0x300, group=-1, **words):
    settings = bytearray(size)
    for at, value in words.items():
        struct.pack_into('<i', settings, int(at[1:], 16), value)
    return dict(index=index, number=number, settings=bytes(settings), group=group, position=(0.0, 0.0, 0.0))


class Room(ambient.Room):
    """A level of given objects, where Ratchet starts in box 1 and inside path 1."""

    def __init__(self, *objects, number=0):
        self.level, self.number, self.objects, self.start = SimpleNamespace(game='rac1'), number, list(objects), (5.0, 5.0, 0.0)

    def inside(self, points, index):
        return np.array([index == 1] * len(points))

    def path(self, index):
        return np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float) + (0 if index == 1 else 100)


class RuleTests(unittest.TestCase):
    def test_a_ship_that_waits_for_ratchet_shows_where_he_starts(self):
        room = Room(thing(0, 688, x170=2), thing(1, 688, x170=1), thing(2, 688, x170=-1))
        self.assertEqual(hidden.placed(room), {0})

    def test_who_comes_with_a_transport_is_hidden_with_it(self):
        away = thing(0, 1356, xC0=2, xC4=-1, xC8=-1, xCC=-1, xD4=2, xD8=5)
        here = thing(1, 1356, xC0=3, xC4=-1, xC8=-1, xCC=-1, xD4=1, xD8=5)
        room = Room(away, here, thing(2, 638, x128=1), thing(3, 638, x128=1), thing(4, 638))
        self.assertEqual(hidden.placed(room), {0, 2})

    def test_an_object_can_hide_a_group(self):
        room = Room(thing(0, 1430, **{f'x{at:X}': -1 for at in range(0x24, 0x80, 4)}, x20=8), thing(1, 500, group=8), thing(2, 500, group=9))
        self.assertEqual(hidden.placed(room), {1})

    def test_what_loads_after_its_mission_waits_and_hides_nothing(self):
        room = Room(dict(thing(0, 1885, x94=8), load=2), dict(thing(1, 5, group=8), load=3), dict(thing(2, 5), load=1), dict(thing(3, 5), load=18))
        self.assertEqual(hidden.placed(room), {0, 3})

    def test_spawners_hold_back_what_they_name(self):
        ends = {f'x{at:X}': -1 for at in range(0xC0, 0x118, 4)}
        room = Room(thing(0, 455, **{**ends, 'xE8': 3}), thing(1, 1281, **{**ends, 'xC0': 4}), thing(2, 1885, x94=7), thing(3, 252), thing(4, 1269),
                    thing(5, 193, group=7), thing(6, 193, group=6))
        self.assertEqual(hidden.placed(room), {3, 4, 5})

    def test_a_crate_of_a_mission_comes_after_some_tries(self):
        room = Room(dict(thing(0, 501, xF8=3), mission=1), dict(thing(1, 501, xF8=3), mission=-1), dict(thing(2, 501), mission=1))
        self.assertEqual(hidden.placed(room), {0})

    def test_what_is_sold_the_second_time_through_waits(self):
        self.assertEqual(hidden.placed(Room(thing(0, 304, x40=2), thing(1, 1457, x40=3), thing(2, 304, x40=-1))), {0})

    def test_what_is_drawn_from_no_distance_is_never_drawn(self):
        room = Room(dict(thing(0, 1964), far=0), dict(thing(1, 1964), far=64))
        self.assertEqual([hidden.never(o) for o in room.objects], [True, False])

    def test_what_is_never_drawn_does_not_wait(self):
        room = Room(thing(0, 1402), thing(1, 1430, x20=8), thing(2, 1378, group=8))
        self.assertFalse(hidden.placed(room))
        self.assertTrue(hidden.never(room.objects[0]))
        self.assertFalse(hidden.never(room.objects[1]))

    def test_settings_that_do_not_fit_leave_an_object_shown(self):
        self.assertFalse(hidden.placed(Room(thing(0, 688, size=8))))


class ZoneTests(unittest.TestCase):
    def test_an_effect_goes_with_its_zone(self):
        made = [SimpleNamespace(step=lambda *_a: None, frame=lambda *_a, name=name: name, **more)
                for name, more in (('always', {}), ('waiting', dict(zone=kinds.HIDDEN)))]
        effects = live_effects.Effects.__new__(live_effects.Effects)
        effects.made, effects.stepped = made, None
        shown = lambda *zones: SimpleNamespace(game_time=lambda: 0.0, _eye=(0, 0, 0), _yaw=0.0, _pitch=0.0, show_actors=True, _hidden_zones=set(zones))
        rows, live_effects.in_rows = live_effects.in_rows, lambda name: dict(name=name)
        try:
            names = [[f['name'] for f in effects.compute(view)[0]] for view in (shown(), shown('levels/05/hidden_at_start'))]
        finally:
            live_effects.in_rows = rows
        self.assertEqual(names, [['always', 'waiting'], ['always']])

    def test_effects_of_characters_and_crates_go_with_their_zones(self):
        view = lambda *zones, actors=True: SimpleNamespace(show_actors=actors, _hidden_zones=set(zones))
        belongs = {501: kinds.CRATES, 857: kinds.CHARACTERS}
        effect, waiting = SimpleNamespace(belongs=belongs), SimpleNamespace(belongs=belongs, zone=kinds.HIDDEN)
        left_out = live_effects.left_out
        self.assertEqual(left_out(view(), effect), frozenset())
        self.assertEqual(left_out(view('levels/05/crates'), effect), {501})
        self.assertEqual(left_out(view('levels/05/crates', 'levels/05/characters'), effect), {501, 857})
        self.assertEqual(left_out(view('levels/05/mobys'), effect), frozenset())
        self.assertEqual(left_out(view(actors=False), effect), {501, 857})
        self.assertEqual(left_out(view('levels/05/crates'), waiting), frozenset())
        self.assertEqual(left_out(view(), None), frozenset())


@unittest.skipUnless(ISO, 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = disc.Disc(ISO)
        cls.addClassCleanup(cls.disc.close)

    def room(self, number):
        return ambient.Room(level.Level(self.disc, number))

    def classes(self, room):
        found = {}
        for i in sorted(hidden.placed(room)):
            found[room.objects[i]['number']] = found.get(room.objects[i]['number'], 0) + 1
        return found

    def test_the_levels_hide_what_their_own_program_hides(self):
        # counted in the running levels, 10 ticks after their start
        self.assertEqual(self.classes(self.room(1)), {304: 5, 459: 18, 501: 3, 577: 54, 688: 1, 730: 1, 750: 1, 790: 1, 865: 10,
                                                           866: 20, 1135: 1, 1460: 1, 1461: 1, 1462: 1, 1463: 1, 1465: 1, 1818: 1})
        self.assertEqual(self.classes(self.room(7)), {1135: 2, 1474: 1})
        self.assertEqual(self.classes(self.room(17)), {750: 1, 1135: 1, 1382: 6, 1843: 4})
        self.assertEqual(self.classes(self.room(8)), {252: 72, 253: 3, 424: 1, 455: 1, 1023: 1, 1135: 1, 1818: 1})
        self.assertFalse(self.classes(self.room(0)))

    def test_the_carrier_over_novalis_flies_from_the_start(self):
        room = self.room(1)
        ship = room.movement(687)
        self.assertIsInstance(ship, ambient.Moves)
        np.testing.assert_allclose(ship.sample([9.93])[0, 3, :3], [237.1, 196.2, 78.3], atol=1.5)     # tick 598 of the running level

    def test_what_a_hidden_object_makes_is_kept_apart(self):
        found = level.Level(self.disc, 17)
        waits = hidden.placed(ambient.Room(found))
        counts = []
        for only in (None, waits.__contains__, lambda i: i not in waits):
            reader = glows.Reader(found, liquids.Pictures(found))
            reader.only = only
            rays = [e for made in particles.made(found, only=only) for e in made.emitters if e.number == 750]
            counts.append((sum(len(g.matrices) for g in spawned.teleporters(reader)), sum(len(e.places) for e in rays)))
        self.assertEqual(counts, [(30, 1), (3, 1), (27, 0)])

    def test_what_flies_is_neither_dropped_nor_made_twice(self):
        for number, kind in ((1, 'bombs'), (8, 'raids')):
            found = level.Level(self.disc, number)
            waits = hidden.placed(ambient.Room(found))
            counts = []
            for only in (None, lambda i: i not in waits):
                reader = glows.Reader(found, liquids.Pictures(found))
                reader.only = only
                counts.append(len(getattr(attacks, kind)(reader)))
            self.assertEqual(counts, [1, 1], number)
            off = [e for made in particles.made(found, only=waits.__contains__) for e in made.emitters]
            self.assertFalse([e for e in off if isinstance(e, (particles.Bombing, particles.Raiding, particles.Dust, particles.Explosions))])

    def test_the_bombs_leave_from_the_jet_that_is_drawn(self):
        found = level.Level(self.disc, 1)
        moves, _notes = ambient.movements(found)
        where = ambient.where(found, [688], moves)
        reader = glows.Reader(found, liquids.Pictures(found))
        bombs, = attacks.bombs(reader, where)
        for lap in (0, 3):
            for _number, shot, _aim in bombs.shots(150 + lap * bombs.course.lap):
                places, axes = where[688](shot.began)
                self.assertLess(np.linalg.norm(shot.place - places[0]), 7.0)          # its guns are that near
                alone = bombs.course.at(shot.began - lap * bombs.course.lap)[0]
                self.assertLess(np.linalg.norm(alone - places[0]), 0.5, lap)


if __name__ == '__main__':
    unittest.main()
