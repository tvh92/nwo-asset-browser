"""How the enemies and other characters of Ratchet & Clank move by themselves: the rules on built objects, and levels of the real disc.

The real-disc tests read RAC1_ISO and skip without it.
"""
import math
import os
import struct
import types
import unittest

import numpy as np

from nwo.games.ps2 import ambient, disc, glows, hidden, level, moby, moby_motion, spawned, walkers
from nwo.levels.level_motion import Motion
from tests.test_ps2_ambient import SQUARE, Room, placed

ISO = os.environ.get('RAC1_ISO', '')
FLOOR = np.array([[[-40, -40, 3], [-40, 40, 3], [40, -40, 3]], [[40, 40, 3], [40, -40, 3], [-40, 40, 3]]], np.float64)
WALL = np.array([[[2, -40, 0], [2, 40, 0], [2, 0, 40]]], np.float64)


class Grid:
    """A level's collision of a few faces."""

    def __init__(self, *faces):
        self.faces = np.concatenate(faces)

    def around(self, _low, _high):
        return self.faces

    def cell(self, _x, _y, _z):
        return self.faces

    def highest(self, _x, _y, top, bottom):
        return 3.0 if bottom <= 3.0 <= top else None


def settings(size, **at):
    """``at``: offset (as x1F8) = value, a float or a whole number."""
    data = bytearray(size)
    for name, value in at.items():
        struct.pack_into('<f' if isinstance(value, float) else '<i', data, int(name[1:], 16), value)
    return bytes(data)


def room(o, paths=(), faces=(FLOOR,), lengths=None):
    made = Room([o], paths)
    made.kept.update(ground=Grid(*faces), waiting=set())
    made.kept['sequences', o['number']] = lengths or {}
    return made


def jump(movement):
    """How far the end of a repeat is from its start, beside a step of the same length elsewhere."""
    places = movement.place(np.array([0.0, 1 / 60, movement.seconds - 1 / 60]))[0]
    return np.linalg.norm(places[2] - places[0]) - np.linalg.norm(places[1] - places[0])


class TrackTests(unittest.TestCase):
    def track(self):
        return walkers.Track(room(placed(7), lengths={0: (20.0, 5), 1: (40.0, 9)}), 7, 0)

    def test_a_sequence_wraps_at_its_length(self):
        track, wraps = self.track(), []
        for tick in range(1, 61):
            track.step()
            if track.wrapped:
                wraps.append(tick)
        self.assertEqual(wraps, [20, 40, 60])

    def test_a_blend_holds_the_pose_and_ends_on_the_new_one(self):
        track = self.track()
        for _tick in range(5):
            track.step()
        track.blend(1, 10)
        for _tick in range(12):
            track.step()
        self.assertEqual(track.rows[5][:3], (1, 0, 4))
        self.assertAlmostEqual(track.rows[5][3], 0.1)
        self.assertEqual(track.rows[-1][2:], (-1, 1.0))

    def test_the_sequence_that_plays_is_not_started_again(self):
        track = self.track()
        track.step()
        track.blend(0, 10)
        self.assertEqual((track.at, track.left), (1.0, 0))


class RepeatTests(unittest.TestCase):
    def test_the_way_left_is_spread_over_the_end(self):
        rows = np.zeros((101, 6))
        rows[:, 0] = np.linspace(0, 1, 101)
        rows[:, 5] = np.linspace(0, 2 * math.pi + 0.2, 101)
        out = walkers.closed(rows, 0, 100)
        np.testing.assert_allclose(out[-1, :3], out[0, :3], atol=1e-12)
        self.assertAlmostEqual(out[-1, 5], 2 * math.pi)
        np.testing.assert_array_equal(out[:60], rows[:60])

    def test_the_repeat_ends_where_it_is_most_like_the_start(self):
        turn = np.arange(1000) * math.tau / 300
        rows = np.stack([np.cos(turn), np.sin(turn), 0 * turn, 0 * turn, 0 * turn, turn], -1)
        self.assertEqual(walkers.recurrence([(rows, None)], 0, 200, 500), 300)


class GroundTests(unittest.TestCase):
    def test_only_what_is_in_reach_is_stepped_on(self):
        made = room(placed())
        self.assertEqual(walkers.Floor(made, 0.5, 0.5)(0, 0, 3.4), 3.0)
        self.assertIsNone(walkers.Floor(made, 0.5, 0.5)(0, 0, 4.2))
        np.testing.assert_allclose(walkers.Floor(made, 0.5, 0.5).many(np.array([[1.0, 1, 3.2], [1, 1, 9], [90, 90, 3]])), [3, np.nan, np.nan])

    def test_a_wall_is_in_the_way(self):
        walls = walkers.Walls(room(placed(), faces=(FLOOR, WALL)), (0, 0, 3), 10)
        self.assertTrue(walls.clear((0, 0, 4), (1.5, 3, 4)))
        self.assertFalse(walls.clear((0, 0, 4), (3, 0, 4)))
        self.assertFalse(walls.clear((3, 0, 4), (0, 0, 4)))


class RuleTests(unittest.TestCase):
    TOAD = dict(x1E4=-1, x1E8=-1, x1EC=-1, x26C=30 | 90 << 16)

    def toad(self, *faces):
        o = placed(749, settings(0x280, **self.TOAD), index=3, position=(0.0, 0.0, 3.0))
        return walkers.horny_toad(room(o, faces=(FLOOR, *faces), lengths={4: (30.0, 8)}), o)

    def test_a_toad_walks_around_its_place(self):
        found = self.toad()
        times = np.arange(0, found.seconds, 1 / 60)
        spots = found.place(times)[0]
        steps = np.linalg.norm(np.diff(spots, axis=0), axis=1) * 60
        self.assertAlmostEqual(float(np.median(steps)), 2.0, places=3)
        self.assertLess(np.linalg.norm(spots[:, :2], axis=1).max(), 2.6)     # it turns back at 1.5, in a curve
        np.testing.assert_allclose(spots[:, 2], 3.0)
        self.assertLess(jump(found), 0.02)
        self.assertEqual(found.slots(), {4})

    def test_it_is_the_same_every_time(self):
        np.testing.assert_array_equal(self.toad().place(np.arange(5.0))[0], self.toad().place(np.arange(5.0))[0])

    def test_a_wall_keeps_it_on_its_side(self):
        found = self.toad(WALL - (1, 0, 0))
        self.assertLess(found.place(np.arange(0, found.seconds, 1 / 60))[0][:, 0].max(), 1.4)

    def test_one_with_a_path_waits(self):
        o = placed(749, settings(0x280, x1E8=0, x1E4=-1, x1EC=-1))
        found = walkers.horny_toad(room(o), o)
        self.assertIsInstance(found, walkers.Stands)
        self.assertEqual(found.plays, (1, 0.0, 1.0))

    def test_one_that_waits_on_a_path_stands_at_its_start(self):
        o = placed(574, settings(0x300, x290=0), rotation=(0.0, 0.0, 1.0))
        found = walkers.rule(room(o, [SQUARE]), o)(room(o, [SQUARE]), o)
        self.assertEqual(found.position, (0, 0, 0))
        self.assertAlmostEqual(found.rotation[2], 0.0)

    def test_a_spot_is_inside_a_path(self):
        points = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], np.float64)
        self.assertTrue(walkers._within(1, 3, points))
        self.assertFalse(walkers._within(5, 3, points) or walkers._within(-1, 1, points))

    def test_what_shows_later_stays_as_placed(self):
        o = placed(574, settings(0x300, x290=0))
        made = room(o, [SQUARE])
        made.kept['waiting'] = {o['index']}
        self.assertIsNone(walkers.rule(made, o))
        self.assertIsNone(walkers.rule(made, placed(99999, index=1)))


class ActTests(unittest.TestCase):
    def setUp(self):
        matrices = np.zeros((4, 1, 3, 4))
        matrices[:, :, range(3), range(3)] = 1
        matrices[:, 0, 0, 3] = 0, 1, 2, 1
        self.look = types.SimpleNamespace(others={2: (matrices, 24.0), 5: (matrices + 1, 24.0)})
        part = dict(positions=np.eye(3), normals=np.eye(3), joints=np.zeros((3, 8), int), weights=np.eye(8)[[0, 0, 0]])
        self.motion = Motion(part, 2, 1)

    def test_one_sequence_is_shared(self):
        for i, at in enumerate((0.0, 12.0)):
            found = walkers.stands(placed(), 2, at=at, pace=0.5)
            found.act(self.motion, i, self.look)
        self.assertEqual(list(self.motion.clips), [2])
        np.testing.assert_allclose(self.motion.rows[:, 0, 2], 5.0)      # 4 keys in 24 ticks at half the pace
        np.testing.assert_allclose(self.motion.rows[:, 0, 3], [0, 2])

    def test_a_change_is_blended_into_a_clip_of_its_own(self):
        track = walkers.Track(room(placed(7), lengths={2: (24.0, 4), 5: (24.0, 4)}), 7, 2)
        for tick in range(121):
            if tick == 48:
                track.blend(5, 20)
            track.step()
        found = walkers.stands(placed(), 2)
        found.plays, found.span = track.rows, (0, 120)
        self.assertEqual(found.slots(), {2, 5})
        frames = found.frames(self.look)
        self.assertEqual(len(frames), 30)
        rise = frames[12:18, 0, 1, 3]
        self.assertTrue((np.diff(rise) > 0).all() and rise[0] < 0.2 and rise[-1] == 1)
        found.act(self.motion, 1, self.look)
        self.assertEqual(list(self.motion.clips), [('own', 1)])


@unittest.skipUnless(ISO, 'RAC1_ISO is not set')
class DiscTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = disc.Disc(ISO)

    def found(self, number, of):
        source = level.Level(self.disc, number)
        found, notes = ambient.movements(source)
        self.assertEqual(notes, [])
        return [found[i] for i, o in enumerate(ambient.liquids.objects(source.gameplay())) if o['number'] == of and i in found]

    def speed(self, movement):
        spots = movement.place(np.arange(0, movement.seconds, 1 / 30))[0]
        return float(np.median(np.linalg.norm(np.diff(spots, axis=0), axis=1)) * 30)

    def test_characters_move_as_fast_as_in_the_running_level(self):
        for number, of, count, speed in ((18, 749, 90, 2.0), (2, 580, 67, 1.0), (17, 1843, 56, 20.0), (7, 1112, 31, 7.0), (14, 643, 5, 5.85)):
            with self.subTest(level=number, number=of):
                found = [one for one in self.found(number, of) if isinstance(one, ambient.Moves)]
                self.assertEqual(len(found), count)
                self.assertAlmostEqual(float(np.median([self.speed(one) for one in found])), speed, delta=0.05 * speed)
                self.assertLess(max(jump(one) for one in found), 0.1)

    def test_a_class_carries_the_sequences_its_objects_play(self):
        source = level.Level(self.disc, 8)
        found, _notes = ambient.movements(source)
        rows = [i for i, o in enumerate(ambient.liquids.objects(source.gameplay())) if o['number'] == 252 and i in found]
        self.assertEqual(walkers.slots(found, rows), [0, 2])
        self.assertEqual(sorted(walkers.acts(found, rows)), list(range(len(rows))))

    def test_sharkigators_go_by_the_water_of_their_pool(self):
        found = self.found(7, 1059)
        heights = [one.place(np.arange(0, one.seconds, 0.5))[0][:, 2] for one in found]
        swim = [height.min() > 67 for height in heights]                  # the others wade on the ground, at 66 and a little
        self.assertEqual((sum(swim), len(found)), (7, 14))
        for one, swims in zip(found, swim):
            self.assertLessEqual(one.slots(), {0, 1} if swims else {3, 4})
            self.assertLess(jump(one), 0.2)

    def test_woodcut_bots_chop_where_they_have_a_tree(self):
        slots = [sorted(one.slots()) for one in self.found(4, 563)]
        self.assertEqual(slots.count([12]), 7)
        self.assertTrue(all(12 not in one for one in slots if one != [12]))

    def test_an_interceptor_turns_its_lamp_to_its_light(self):
        source, found = level.Level(self.disc, 14), self.found(14, 8)
        aiming = [one for one in found if isinstance(one, walkers.Aims)]
        self.assertGreater(len(aiming), 0)
        blob = source.block(next(row[1] for row in source.classes('moby') if row[0] == 8))
        self.assertEqual(walkers.INTERCEPTOR_LAMP, tuple(spawned.point_joint(blob, point) for point in (0, 1)))
        parts = [part for part in moby.parts(blob, 'rac1')[0] if part['role'] == 'body']
        look = moby_motion.pose(parts, blob, 'rac1', 8, others=[0])
        lamp, front = look.used.tolist().index(walkers.INTERCEPTOR_LAMP[1]), moby.AXES.index(0)
        for one in aiming:
            frames = one.frames(look)
            times = one.seconds * np.arange(len(frames)) / len(frames)
            columns = one.sample(times)
            out = lambda rows: np.einsum('nj,njk->nk', rows[:, np.argsort(moby.AXES)], columns[:, :3, :3])     # viewer's axes to the level
            ways = out(frames[:, lamp, :, front])
            rest = look.others[0][0][0, lamp]
            at = out(frames[:, lamp, :, :3] @ (rest[:, :3].T @ (look.places[walkers.INTERCEPTOR_LAMP[1]] - rest[:, 3])) + frames[:, lamp, :, 3]) + columns[:, 3, :3]
            wanted = one.aims(times) - at
            wanted, ways = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (wanted, ways))
            self.assertGreater((ways * wanted).sum(axis=1).min(), 0.9999)

    def test_a_swinging_lamp_turns_with_its_beam(self):
        for number in (5, 7):
            with self.subTest(level=number):
                source, found = level.Level(self.disc, number), self.found(number, 823)
                blob = source.block(next(row[1] for row in source.classes('moby') if row[0] == 823))
                look = moby_motion.pose([part for part in moby.parts(blob, 'rac1')[0] if part['role'] == 'body'], blob, 'rac1', 823, others=[0])
                shade, = found[0].joints
                self.assertEqual(shade, spawned.point_joint(blob, 0))
                part, = next(iter(glows.searchlights(glows.Reader(source, lambda n: n)).values()))
                part.clock = 7.0
                beams = [batch[0] for batch in part.batches(np.zeros(3), None)]
                for one, beam in zip(found, beams, strict=True):
                    frames = one.frames(look)
                    at = (one.start + part.clock) % one.seconds
                    up = frames[round(at / one.seconds * len(frames)) % len(frames), look.used.tolist().index(shade), :, moby.AXES.index(2)]
                    up = up[np.argsort(moby.AXES)] @ one.sample(np.array([at]))[0, :3, :3]
                    way = beam[len(beam) // 2 - 6:len(beam) // 2].mean(axis=0) - beam[:6].mean(axis=0)     # the last quad of the first beam
                    self.assertGreater(way @ up / np.linalg.norm(way) / np.linalg.norm(up), 0.995)

    def test_nothing_that_waits_is_moved(self):
        source = level.Level(self.disc, 15)
        made = ambient.Room(source)
        for o in made.objects:
            if o['number'] in walkers.RULES and o['index'] in hidden.placed(made):
                self.assertIsNone(walkers.rule(made, o))


class PoseTests(unittest.TestCase):
    def test_a_pose_has_no_other_sequences_of_its_own(self):
        self.assertEqual(moby_motion.Pose([]).others, {})


if __name__ == '__main__':
    unittest.main()
