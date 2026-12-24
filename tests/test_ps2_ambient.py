"""What the placed objects of the PS2 games' levels do by themselves: the helpers on built data, and one level of the real disc.

The real-disc tests read RAC1_ISO and skip without it.
"""
import math
import os
import struct
import unittest

import numpy as np

from nwo.games.ps2 import ambient, disc, level, world
from nwo.levels import level_motion

ISO = os.environ.get('RAC1_ISO', '')
SQUARE = np.array([[0, 0, 0, 0], [30, 0, 0, 0], [30, 30, 0, 0], [0, 30, 0, 0]], np.float64)


def placed(number=1, settings=b'', index=0, position=(1.0, 2.0, 3.0), rotation=(0.0, 0.0, 0.0), scale=1.0):
    return dict(number=number, settings=settings, index=index, position=position, rotation=rotation, scale=scale)


class Room(ambient.Room):
    """A level of given objects and paths."""

    def __init__(self, objects=(), paths=()):
        self.number, self.objects, self.paths = 1, list(objects), list(paths)
        self.kept, self.found, self.notes, self.done = {}, {}, [], set()

    def path(self, index):
        return self.paths[index]


class MovementTests(unittest.TestCase):
    def test_a_track_puts_the_instance_where_the_movement_says(self):
        o = placed(rotation=(0.1, 0.2, 0.3), scale=2.0)
        movement = ambient.spins(o, math.pi)
        matrix = world.rows(movement.columns()[None])[0].ravel()
        matrix[3::4] = 7, 0.5, 0.25, 9      # the viewer's own numbers
        keys, rate, first = movement.track(matrix, 3.0)
        self.assertAlmostEqual(len(keys) / rate, 2.0)
        self.assertEqual(first, 0)
        quarter = np.eye(4)
        quarter[:3] = keys[len(keys) // 4]
        matrix = matrix.reshape(4, 4)
        matrix[:, 3] = 0, 0, 0, 1
        np.testing.assert_allclose(quarter.T @ matrix, world.rows(movement.sample([len(keys) // 4 / rate]))[0].reshape(4, 4), atol=1e-6)

    def test_keys_are_no_closer_than_the_movement_needs(self):
        slow, fast = (ambient.spins(placed(), rate).keys(3.0) for rate in (0.1, 6.0))
        self.assertLess(slow[1], fast[1])

    def test_what_is_gone_has_no_size_in_its_keys(self):
        movement = ambient.along(SQUARE, 30, 0.0, 1.0, loop=False)
        keys, _rate = movement.keys()
        sizes = np.linalg.norm(keys[:, 0, :3], axis=1)
        self.assertEqual(sizes[0], 0)
        self.assertAlmostEqual(sizes[len(sizes) // 2], 1)

    def test_unrelated_swings_come_round_together(self):
        seconds, turns = ambient.together([1.0, 1.61803, 0.7])
        self.assertLessEqual(seconds, ambient.LONGEST)
        np.testing.assert_allclose(turns * math.tau / seconds, [1.0, 1.61803, 0.7], rtol=0.02)

    def test_the_browser_draws_the_same_random_start_every_time(self):
        o = placed(index=5)
        first, again = (ambient.sways(Room([o]), o, [(2, 0.5, 1.0)]).columns() for _ in range(2))
        np.testing.assert_array_equal(first, again)
        self.assertLessEqual(abs(first[3, 2] - 3), 0.5)


class PathTests(unittest.TestCase):
    def test_a_flight_takes_every_stretch_in_the_time_of_the_first(self):
        movement = ambient.along(SQUARE * [1, 2, 1, 1], 30, 0.5, 1.0)
        self.assertAlmostEqual(movement.seconds, 4.0)
        np.testing.assert_allclose(movement.sample([0, 0.5, 1.5, 2])[:, 3, :2], [[0, 0], [15, 0], [30, 30], [30, 60]], atol=1e-9)
        np.testing.assert_allclose(movement.columns()[3, :2], [30, 60], atol=1e-9)

    def test_a_ship_on_a_smooth_path_comes_back_to_where_it_began(self):
        settings = bytearray(0x180)
        struct.pack_into('<i', settings, 0x60, 0)
        struct.pack_into('<i', settings, 0x74, 0)
        struct.pack_into('<9f', settings, 0xF4, 0, 0, 0.2, 90, 0, 90, 0, 5, 1.0)
        o = placed(settings=bytes(settings))
        flight = ambient.pilot(Room([o], [SQUARE]), o, 0xF0, True, 0x130)
        ends = flight.sample([0, flight.seconds - 1e-6])
        self.assertLess(np.abs(ends[0] - ends[1]).max(), 0.05)
        self.assertGreater(flight.seconds, 9)

    def test_a_missing_path_leaves_a_note(self):
        o = placed(number=1564, settings=struct.pack('<iff', 3, 0, 0).rjust(0x6C, b'\0'))
        room = Room([o])
        self.assertIsNone(room.movement(0))
        self.assertIn('1564', room.notes[0])


class NebulaTests(unittest.TestCase):
    def test_a_vent_swings_unless_a_countdown_holds_its_group(self):
        settings = struct.pack('<i3f', 1, 45, 6, 0).rjust(0x70, b'\0')
        vent, held = (dict(placed(911, settings, k, rotation=(0, 0, 1)), group=k) for k in range(2))
        room = Room([vent, held, dict(placed(1108, struct.pack('<i', 1), 2), group=-1)])
        swing = ambient.swinging_vent(room, vent)
        self.assertEqual(swing.seconds, 6)
        self.assertAlmostEqual(swing.place(np.array([1.5]))[1][0, 2], 1 + math.pi / 4)
        self.assertIsNone(ambient.swinging_vent(room, held))

    def test_the_ends_of_doors_and_buttons(self):
        door = ambient.round_door(None, placed(scale=3.0))
        np.testing.assert_allclose(door.position, (1, 2, 3 + 3.109))
        self.assertAlmostEqual(ambient.pressed_button(None, placed()).rotation[0], -math.pi / 4)
        self.assertIsNone(ambient.split_door(None, placed(settings=struct.pack('<2i', 4, 0))))


class DoorTests(unittest.TestCase):
    def test_a_door_that_waits_for_nothing_is_open_and_one_that_waits_is_shut(self):
        lift, other = placed(244, index=0), placed(1, index=1)
        door = lambda link, state: placed(129, struct.pack('<4x3i', 0, 0, 0) + struct.pack('<3i3f', link, state, 0, 0.0, 0.0, 1.65), index=2)
        for link, state, height in ((-1, 7, 1.65), (0, 7, 1.65), (0, 6, None), (1, 7, None)):
            thing = door(link, state)
            moved = ambient.lift_door(Room([lift, other, thing]), thing)
            self.assertEqual(moved and round(moved.position[2] - thing['position'][2], 4), height)

    def test_a_post_slides_between_two_points_by_a_sine(self):
        moves = ambient.between(np.array([[0.0, 0, 0], [4, 0, 0]]), 2.0, 0.0, (0, 0, 0), 1.0)
        np.testing.assert_allclose(moves.place(np.array([0.0, math.pi / 4, 3 * math.pi / 4]))[0][:, 0], (2, 4, 0), atol=1e-9)


class LapTests(unittest.TestCase):
    def test_a_loop_goes_on_when_the_levels_clock_starts_again(self):
        matrices = np.zeros((7, 3, 4))
        matrices[:, 0, 3] = range(7)
        motion = dict(tracks={0: (matrices, 0.9, 2.0)})
        for laps in (1, 5):
            whole = (0.9 * (laps * level_motion.PERIOD + 3.0) + 2.0) % 7
            first = int(whole)
            want = first + ((first + 1) % 7 - first) * (whole - first)
            self.assertAlmostEqual(level_motion.track_matrix(motion, 0, 3.0, laps)[0, 3], want, places=6)


@unittest.skipUnless(ISO, 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = disc.Disc(ISO)

    def test_the_traffic_of_metropolis_flies(self):
        source = level.Level(self.disc, 3)
        found, notes = ambient.movements(source)
        self.assertEqual(notes, [])
        numbers = [o['number'] for o in ambient.liquids.objects(source.gameplay())]
        ships = [found[i] for i, number in enumerate(numbers) if number == 75]
        self.assertEqual(len(ships), 38)
        self.assertTrue(all(isinstance(s, ambient.Moves) and 5 < s.seconds < 600 for s in ships))

    def test_an_airships_parts_and_chains_go_with_its_hull(self):
        source = level.Level(self.disc, 9)
        found, notes = ambient.movements(source)
        self.assertEqual(notes, [])
        numbers = np.array([o['number'] for o in ambient.liquids.objects(source.gameplay())])
        for number, count in ((1184, 10), (1182, 10)):
            self.assertEqual(sum(isinstance(found.get(i), ambient.Moves) for i in np.flatnonzero(numbers == number)), count)
        links = [found[i].columns() for i in np.flatnonzero(numbers == 1181) if i in found]
        self.assertGreater(len(links), 100)

    def test_no_rule_stumbles_on_any_level(self):
        for number in range(19):
            self.assertEqual(ambient.movements(level.Level(self.disc, number))[1], [], number)

    def test_the_traffic_around_kalebo_keeps_apart(self):
        source = level.Level(self.disc, 16)
        found, _notes = ambient.movements(source)
        ships = [found[i] for i, o in enumerate(ambient.liquids.objects(source.gameplay())) if 1667 <= o['number'] <= 1671 and o['group'] == 40]
        self.assertEqual(len(ships), 15)
        starts = sorted(ship.start for ship in ships)
        np.testing.assert_allclose(np.diff(starts), ships[0].seconds / 15)

    def test_bridges_are_out_and_what_a_mission_opens_is_open(self):
        for number, places in {                               # where the running levels have them once their missions are done
                2: {600: (264.404, 253.431, 26.75), 615: (224.332, 185.498, 24.75), 618: (266.569, 254.681, 24.75)},
                5: {1187: (288.1, 203.986, 94.079), 1190: (267.19, 204.415, 94.093)},
                10: {576: (194.258, 170.52, 53.055), 754: (298, 222, 64)},
                13: {412: (430.497, 457.305, 305.884), 147: (508.0, 406.7, 299.0)},   # and one of its bridges, which waits for a switch
                14: {510: (214.009, 202.075, 44.74)}}.items():
            found, _notes = ambient.movements(level.Level(self.disc, number))
            for index, place in places.items():
                np.testing.assert_allclose(found[index].position, place, atol=0.05, err_msg=f'level {number}, object {index}')

    def test_sizes_that_the_code_sets_are_those_of_the_running_levels(self):
        for number, sizes in {4: {432: {1.0}}, 10: {18: {0.667}, 794: {6.0, 8.0, 10.0, 10.5}}, 11: {14: {0.7}, 1248: {2.0}}, 13: {29: {1.5}}}.items():
            source = level.Level(self.disc, number)
            found, _notes = ambient.movements(source)
            objects = ambient.liquids.objects(source.gameplay())
            for wanted, scales in sizes.items():
                self.assertEqual({found[i].scale for i, o in enumerate(objects) if o['number'] == wanted}, scales, (number, wanted))

    def test_crates_settle_as_in_the_running_levels(self):
        for number, places in {4: {}, 16: {720: 78.22, 729: 79.22, 747: 78.16}}.items():
            room = ambient.Room(level.Level(self.disc, number))
            crates = {o['index']: o for o in room.objects if o['number'] in ambient.CRATES}
            settled = {i: ambient.crate(room, o) for i, o in crates.items()}
            self.assertTrue(any(settled.values()))
            for i, z in places.items():
                self.assertAlmostEqual(settled[i].position[2], z, delta=0.05)

    def test_alarms_are_raised_where_they_wait_to_go_off(self):
        found, _notes = ambient.movements(level.Level(self.disc, 17))
        self.assertEqual([found[i].plays[0] for i in range(124, 134)], [2, 2, 2, 2, 2, 4, 4, 4, 4, 2])

    def test_planet_buster_brings_its_parts(self):
        source = level.Level(self.disc, 12)
        found, _notes = ambient.movements(source)
        objects = ambient.liquids.objects(source.gameplay())
        parts = [found.get(i) for i, o in enumerate(objects) if 1272 <= o['number'] <= 1280]
        self.assertEqual(len(parts), 17 + 1)
        self.assertTrue(all(isinstance(part, ambient.Moves) for part in parts))

    def test_other_games_have_no_rules_yet(self):
        class Other:
            game = 'rac2'
        self.assertEqual(ambient.movements(Other), ({}, []))


if __name__ == '__main__':
    unittest.main()
