"""What the objects of Ratchet & Clank draw and create without a running level: on built data, and on the real disc.

The real-disc tests read RAC1_ISO and skip without it.
"""
import math
import os
from pathlib import Path
import types
import unittest
from unittest import mock

import numpy as np

from nwo.games.ps2 import ambient, effects, glows, lights, liquids, nearby, particles, spawned
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')
EYE, AHEAD = np.array([0.0, -10.0, 2.0]), np.array([0.0, 1.0, 0.0])


class PartTests(unittest.TestCase):
    def test_a_quad_is_two_triangles(self):
        corners = np.array([[(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1)]], float)
        positions, uvs, colours, *_rest = glows.quads(corners, glows.SPRITE_UVS, np.full((1, 4), 9, np.uint8), 'a', glows.ADDED)
        self.assertEqual((positions.shape, uvs.shape, colours.shape), ((6, 3), (6, 2), (6, 4)))
        self.assertEqual(positions[3:].tolist(), corners[0][[1, 3, 2]].tolist())

    def test_a_sprite_faces_the_camera(self):
        ahead, across, up = glows.facing(np.zeros((1, 3)), EYE)
        self.assertAlmostEqual(float(ahead[0] @ across[0]), 0)
        self.assertAlmostEqual(float(ahead[0] @ up[0]), 0)
        self.assertTrue(np.allclose(ahead[0], glows.unit(EYE)))

    def test_effects_go_with_the_characters_they_belong_to(self):
        class One(glows.Part):
            def batches(self, _eye, _forward):
                yield glows.quads(np.zeros((1, 4, 3)), glows.SPRITE_UVS, np.zeros((1, 4), np.uint8), 'a', glows.ADDED)
        level, crate = One(), One()
        crate.owners = (501,)
        made = glows.Glows([level, crate])
        self.assertEqual(len(made.frame(EYE, AHEAD)['positions']), 12)
        made.hidden = frozenset({501})
        self.assertEqual(len(made.frame(EYE, AHEAD)['positions']), 6)

    def test_lines_stop_at_the_first_face_of_their_own(self):
        wall = np.array([[(5, -9, -9), (5, 9, -9), (5, 0, 20)], [(2, -9, -9), (2, 9, -9), (2, 0, 20)]], float)
        shares = effects.shares(np.zeros((2, 3)), np.array([(10.0, 0, 0), (10.0, 0, 0)]), wall, np.array([0, 1]))
        self.assertTrue(np.allclose(shares, (0.5, 0.2)))


class GroupTests(unittest.TestCase):
    def test_a_group_gives_the_viewers_rows(self):
        group = spawned.Group(7, np.stack([spawned.matrix((1, 2, 3), (0, 0, 0)), spawned.matrix((4, 5, 6), (0, 0, 1.0), 2.0)]))
        rows = group.rows(0.0, EYE)
        self.assertEqual(rows.shape, (2, 16))
        self.assertEqual(rows[:, 3].tolist(), [0, 1])      # which row of light is whose
        self.assertEqual(rows[:, 7].tolist(), [1, 1])
        self.assertEqual(sorted(rows[0, 12:15].tolist()), [1, 2, 3])

    def test_a_mirrored_one_has_its_second_axis_turned(self):
        one, other = (spawned.matrix((0, 0, 0), (0, 0, 0.3), mirrored=m) for m in (False, True))
        self.assertTrue(np.allclose(one[1], -other[1]))
        self.assertAlmostEqual(np.linalg.det(one[:3]) * np.linalg.det(other[:3]), -1)

    def test_rings_fall_behind_their_ship(self):
        where = lambda tick: (np.array([[tick * 0.1, 0.0, 5.0], [tick * 0.9, 0.0, 5.0]]), np.tile(np.eye(3), (2, 1, 1)))   # the second is too fast
        group = spawned.Hoops(75, 2, where, (-1.0, 0, 0))
        found, alphas = group.at(5.0, np.array([30.0, 0, 0]))
        rings = found[alphas > 0, 3]
        self.assertTrue(3 <= len(rings) <= 4)
        self.assertTrue(((rings[:, 0] < 29) & (rings[:, 0] > 26.9)).all())
        self.assertTrue(np.allclose(rings[:, 1:], (0, 5)))
        self.assertEqual((group.at(5.0, np.array([200.0, 0, 0]))[1] > 0).sum(), 0)

    def test_a_tanker_follows_its_path(self):
        way = np.array([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)], float)
        place, turn = spawned.Tankers._pose(way, 0, 0.25)
        self.assertTrue(np.allclose(place, (2.5, 0, 0)))
        ahead = spawned.matrix(*spawned.Tankers._pose(way, 0, 0.0))[0]
        self.assertTrue(np.allclose(ahead, (-1, 0, 0), atol=1e-6))    # its parts hang on its first axis, behind it


def level(number):
    from nwo.games.ps2.disc import Disc
    from nwo.games.ps2.level import Level
    return Level(Disc(Path(ISO)), number)


class DiscTests(unittest.TestCase):
    def setUp(self):
        if not ISO:
            self.skipTest('RAC1_ISO is not set')

    def groups(self, number):
        own = level(number)
        found, notes = spawned.made(own, glows.Reader(own, liquids.Pictures(own)))
        self.assertEqual(notes, [])
        return {group.number: group for group in found}

    def test_ratchets_ship_stands_where_the_running_level_has_it(self):
        ship = self.groups(9)[532]
        self.assertTrue(np.allclose(ship.matrices[0], [(-0.3525, -0.9358, 0), (0.9358, -0.3525, 0), (0, 0, 1), (312, 400, 36.75)], atol=1e-3))
        self.assertFalse({531, 532} & set(self.groups(0)))

    def test_gunners_sit_in_the_turrets_and_tanks_have_wheels(self):
        own = level(13)
        turrets = [thing for thing in liquids.objects(own.gameplay()) if thing['number'] == 29]
        self.assertEqual(len(self.groups(13)[36].matrices), len(turrets))
        own = level(5)
        moves = ambient.where(own, {625}, ambient.movements(own)[0])
        found, notes = spawned.made(own, glows.Reader(own, liquids.Pictures(own)), moves)
        self.assertEqual(notes, [])
        wheels = {group.number: group for group in found if group.number in (872, 873)}
        self.assertEqual(set(wheels), {872, 873})
        rows, shown = wheels[872].at(1.0, EYE)
        self.assertTrue(np.isfinite(rows).all() and shown.any())

    def test_every_level_gives_its_glows(self):
        for number, owners in ((6, {501, spawned.GADGEBOT}), (14, {501, 8, nearby.PLASMABOT}), (17, None)):
            with self.subTest(level=number):
                own = level(number)
                (made,), pictures, notes = glows.made(own)
                self.assertEqual(notes, [])
                made.step(16, EYE, AHEAD)
                frame = made.frame(EYE, AHEAD)
                self.assertGreater(len(frame['positions']), 100)
                self.assertTrue(np.isfinite(frame['positions']).all() and np.isfinite(frame['uvs']).all())
                self.assertEqual({run[0] for run in frame['runs']} - set(pictures), set())
                self.assertTrue(glows.drawn(own))
                found = [owner for part in made.parts for owner in part.owners]
                self.assertTrue(set(found) <= {501, 44, spawned.GADGEBOT, nearby.ROBOMUTT} if owners is None else set(found) == owners, found)

    def test_rilgars_ships_glow_and_trail_once_they_move(self):
        own = level(5)
        ships, = [part for part in glows.parts(own, lambda number: number)[0][0x2D6F48]]
        ships.clock, eye = 2.0, np.array([100.0, 0, 0])
        self.assertEqual(list(ships.batches(eye, AHEAD)), [])
        ahead = lambda tick: (np.array([[100.0 + tick * 0.5, 50, 50]] * 29 + [[np.nan] * 3]), np.tile(np.eye(3) * 0.5, (30, 1, 1)))
        particles.made(own, {79: ahead})
        found = list(ships.batches(eye, AHEAD))
        self.assertEqual([len(batch[0]) for batch in found], [29 * 3 * 6] * 6)
        self.assertLess(abs(found[1][0][:, 0].max() - (160 - 1.2)), 0.01)            # from the ship's tail
        self.assertLess(abs(found[5][0][:, 0].min() - (100 + (120 - 17) * 0.5 - 1.5)), 0.01)
        self.assertEqual(list(ships.batches(np.array([50.0, 0, 0]), AHEAD)), [])
        self.assertTrue({0x2D6F48, 0x2D7920} <= set(glows.drawn(own)))

    def drawn(self, number, make, eye=(0.0, 0, 0), ticks=0):
        """The batches of the parts that a maker of ``nearby`` gives a level, and the parts."""
        own = level(number) if isinstance(number, int) else number
        found = [part for parts in make(glows.Reader(own, lambda index: index)).values() for part in parts]
        for part in found if ticks else ():
            part.clock = ticks / 60
            part.step(ticks, np.array(eye, float), AHEAD)
        return [batch for part in found for batch in part.batches(np.array(eye, float), AHEAD)], found

    def test_what_is_made_only_near_the_camera_is_drawn(self):
        for make, number, vertices, middle, reach in (
                (nearby.orbs, 5, 25 * 6, (283.1, 197.1, 147.7), 2), (nearby.orbs, 18, 201 * 6, (410.2, 513.9, 102.7), 2),
                (nearby.gates, 5, None, (335.2, 296.6, 72.0), 6), (nearby.fences, 12, None, (207.0, 308.9, 42.3), 4),
                (nearby.links, 12, None, (198.2, 332.4, 47.1), 2), (nearby.chain, 6, None, (262.5, 318.4, 142.0), 6),
                (nearby.rings, 16, None, (154.9, 99.6, 81.8), 6), (nearby.rings, 18, None, (494.5, 785.7, 95.0), 6),
                (nearby.glass, 7, 30 * 6 * 3 + 24 * 6, (178.1, 449.1, 34.5), 4),      # Umbris' three ships and Ratchet's
                (nearby.glass, 9, None, (312, 400, 38.5), 4), (nearby.antennas, 17, None, (369.3, 229.4, 175.5), 3)):
            with self.subTest(make=make.__name__, level=number):
                batches, _parts = self.drawn(number, make, middle, 30)
                places = np.concatenate([batch[0] for batch in batches])
                self.assertTrue(np.isfinite(places).all())
                self.assertLess(np.linalg.norm(places - middle, axis=1).min(), reach)
                if vertices:
                    self.assertEqual(len(places), vertices)
        others = [make for make in nearby.MAKERS if make is not nearby.glass]
        self.assertEqual([make(glows.Reader(level(1), None)) for make in others], [{}] * len(others))
        self.assertTrue({0x3199C8, 0x30DE90} <= set(glows.drawn(level(5))))

    def test_the_lights_of_ships_need_to_know_where_they_are(self):
        own = level(2)
        flashers = [part for parts in nearby.flashers(glows.Reader(own, lambda index: index)).values() for part in parts]
        self.assertEqual({part.number: len(part.phases) for part in flashers}, {1212: 6, 1213: 6})
        for part in flashers:
            part.ways.clear()
        self.assertEqual([list(part.batches(EYE, AHEAD)) for part in flashers], [[], []])
        still = lambda _tick: (np.tile((50.0, 60, 70), (6, 1)), np.tile(np.eye(3), (6, 1, 1)))
        particles.made(own, {1212: still, 1213: still})
        seen = np.zeros(2, int)
        for tick in range(60):
            for k, part in enumerate(flashers):
                part.clock = tick / 60
                for batch in part.batches(EYE, AHEAD):
                    seen[k] += 1
                    self.assertLess(np.linalg.norm(batch[0] - (50, 60, 70), axis=1).max(), 12)
        self.assertTrue(((seen > 0) & (seen < 60)).all(), seen)           # they go out in between

    def test_the_links_of_hoven_follow_their_posts(self):
        _batches, (links,) = self.drawn(12, nearby.links, ticks=30)
        before = np.concatenate([batch[0] for batch in links.batches(EYE, AHEAD)])
        places = links.places + (0, 0, 5)
        links.ways[1259] = lambda _tick: (places, np.tile(np.eye(3), (len(places), 1, 1)))
        after = np.concatenate([batch[0] for batch in links.batches(EYE, AHEAD)])
        links.ways.clear()
        self.assertEqual(before.shape, after.shape)
        self.assertGreater(after[:, 2].mean() - before[:, 2].mean(), 3)

    def test_an_arc_its_light_and_its_sparks_are_in_one_place(self):
        for number, inside in ((15, (219.0, 137.3, 41.0)), (17, (499.5, 557.9, 139.0))):
            with self.subTest(level=number):
                own, inside = level(number), np.array(inside)
                shocks, = nearby.shocks(own, own.gameplay(), glows.Reader(own, None).placed)
                self.assertIs(self.drawn(own, nearby.arcs)[1][0].shocks, shocks)
                self.assertTrue(any(getattr(light, 'shocks', None) is shocks for light in lights.made(own)[0].sources))
                self.assertGreater(len(self.drawn(own, nearby.arcs, inside, 30)[0]), 0)
                self.assertEqual(self.drawn(own, nearby.arcs, (0, 0, 0), 30)[0], [])

    def test_the_fans_of_the_fleet_turn_and_give_sparks_in_the_water(self):
        inside = np.array([508.6, 515.8, 130.0])
        batches, (fans,) = self.drawn(17, nearby.swept, inside, 30)
        self.assertEqual([len(batch[0]) for batch in batches], [15 * 3 * 6] * 2)
        self.assertEqual(list(fans.batches(np.zeros(3), AHEAD)), [])
        self.assertFalse(np.allclose(fans.matrix(3, 0), fans.matrix(3, 30)))
        reader = particles.Reader(level(17))
        own = particles.Particles(particles.sweeping(reader, None), reader.pictures)
        own.level_time = 1.0
        own.step(30, inside, AHEAD)
        self.assertGreater(len(own.living[60]), 100)

    def test_the_light_of_a_lock_opens_near_the_camera(self):
        locks, = glows.locks(glows.Reader(level(10), lambda number: number))[0x2E7520]
        self.assertEqual(len(locks.places), 5)
        for where, size in (((500, 500, 500), 0.0), (locks.places[2] + (0, 0, 20), 0.75)):
            locks.step(60, np.array(where), AHEAD)
            self.assertAlmostEqual(locks.size[2], size)
        self.assertEqual(sum(len(batch[0]) for batch in locks.batches(EYE, AHEAD)), int((locks.size > 0).sum()) * 30)

    def test_the_screens_of_fire_are_arches(self):
        made = glows.screens(glows.Reader(level(8), lambda number: number))[0x2F5E58][0]
        positions, _uvs, colours, texture, *_state = next(made.batches(made.sheets[0][3], None))
        self.assertEqual((len(made.sheets), texture, positions.shape), (3, 10, (24, 3)))
        height = positions[:, 2] - made.sheets[0][3][2]
        self.assertAlmostEqual(height.max(), 6, 1)
        self.assertEqual(colours[height > 1, 3].max(), 0)               # it fades out toward the top
        self.assertEqual(colours[:, 3].max(), 255)

    def test_another_build_gives_none(self):
        self.assertEqual(spawned.replaced(types.SimpleNamespace(game='rac2', number=11)), frozenset())

    def test_the_tankers_of_pokitaru_fly_with_their_parts(self):
        found = self.groups(11)
        parts, fronts = found[1265], found[1264]
        before, after = (parts.at(clock, EYE)[0][:, 3] for clock in (1.0, 2.0))
        self.assertEqual(before.shape, (32, 3))
        self.assertGreater(np.linalg.norm(after - before, axis=1).min(), 1)
        gap = np.linalg.norm(fronts.at(1.0, EYE)[0][:, 3] - before[::8], axis=1)
        self.assertLess(gap.max(), 12)                       # the first part hangs behind its front
        self.assertEqual(spawned.replaced(level(11)), {1264})
        drips = found[1524]
        for tick in range(120):
            drips.at(tick / 60, EYE)
        shown = drips.sizes > 0
        self.assertTrue((drips.places[shown & drips.wet, 2] < drips.sea).all())
        self.assertGreater((shown & ~drips.wet).sum(), 5)

    def test_the_butterflies_of_eudora_stay_with_their_swarm(self):
        swarm = self.groups(4)[85]
        for tick in range(600):
            places = swarm.at(tick / 60, EYE)[0][:, 3]
        self.assertEqual(len(places), 15)
        self.assertLess(np.linalg.norm(places - swarm.middles[swarm.of], axis=1).max(), 40)

    def test_the_asteroids_of_gaspar_stay_around_the_camera(self):
        rocks = [group for number, group in self.groups(9).items() if 263 <= number <= 266]
        self.assertEqual(sum(len(rock.matrices) for rock in rocks), 73 + 4 * rocks[0].asteroids.PIECES)
        near, far = (np.concatenate([rock.at(3.0, eye)[0][:, 3] for rock in rocks]) for eye in (EYE, EYE + 50))
        drifts = np.concatenate([rock.which < 50 for rock in rocks])
        self.assertTrue(np.allclose((far - near)[drifts], 50))

    def test_what_falls_on_gaspar_ends_in_fragments_or_spray(self):
        found = self.groups(9)
        rocks, spray = found[263].asteroids, found[417]
        falls = [rocks.fall(row, cycle)[0] for row in range(8) for cycle in range(4)]
        for fall in falls:
            self.assertTrue(fall.pieces or fall.rings)
            self.assertEqual(bool(fall.rings), fall.lava)
            self.assertEqual(fall.gone - fall.end, 1 if fall.lava else 2)
            self.assertLess(np.linalg.norm(fall.at(fall.end) - fall.at(fall.end - 1)), 130 / 60 + 1e-6)
        pieces = seen = 0
        for tick in range(0, 1200, 4):
            places, alphas = spray.at(tick / 60, EYE)
            self.assertEqual(len(places), len(spray.matrices))
            seen = max(seen, int((alphas > 0).sum()))
            self.assertTrue((np.abs(places[alphas > 0][:, 3, 2] - rocks.LOW) < 3).all())
            pieces = max(pieces, sum(int((found[kind].at(tick / 60, EYE)[1][-rocks.PIECES:] > 0).sum()) for kind in rocks.CLASSES))
        self.assertGreater(seen, 20)
        self.assertGreaterEqual(pieces, 10)

    def test_the_fragments_of_a_far_asteroid_take_the_size_it_was_drawn_in(self):
        rocks, own = self.groups(9)[263].asteroids, 73
        began, fall = next((began, fall) for second in range(60) for _row, began, fall, _size in rocks.flights(float(second)) if began > 0 and fall.pieces)
        clock, at = began + (fall.end + 5) / 60, fall.at(fall.end)
        size = lambda eye: np.linalg.norm(rocks.all(clock, eye)[0][own:][rocks.all(clock, eye)[1][own:] > 0][:, 0], axis=1).max()
        near, far = size(at - (0, 0, 20)), size(at - (0, 0, 400))
        self.assertLess(far, near / 8)          # nearer and smaller, as all that is far, and smaller from the start

    def test_the_ships_of_batalia_fly_with_their_parts(self):
        found = self.groups(8)
        self.assertEqual({444, 462, 463} - set(found), set())
        self.assertLessEqual({444, 462, 463}, spawned.replaced(level(8)))
        self.assertEqual((len(found[462].matrices), len(found[566].matrices), len(found[1808].matrices)), (2, 2, 1))
        for number in (444, 462, 463):
            before, after = (found[number].at(clock, EYE)[0][:, 3] for clock in (10.0, 11.0))
            gone = np.linalg.norm(after - before, axis=1)
            self.assertTrue(((gone > 3) & (gone < 5.01)).all(), gone)       # 5 units a second, less where the path bends

    def test_the_vessels_of_quartu_ride_to_the_gap(self):
        vessels = self.groups(15)[1257]
        self.assertEqual(vessels.at(0.0, EYE)[1].sum(), 1)
        self.assertTrue(np.allclose(vessels.at(5.0, EYE)[0][0, 3], (224.213, 308.67, 48.96), atol=0.03))
        self.assertEqual(max(vessels.at(tick / 60, EYE)[1].sum() for tick in range(0, 900, 5)), 3)      # the belts run out of step

    def test_a_vessel_of_quartu_bursts(self):
        found = self.groups(15)
        flashes, shards = found[112], found[122]
        place, when = flashes.vessels.ends[1], 269 / 60
        near = place + (10, 0, 0)
        self.assertEqual((flashes.at(when - 0.05, near)[1] > 0).sum(), 0)
        self.assertEqual((flashes.at(when + 0.05, near)[1] > 0).sum(), 4)
        self.assertEqual((flashes.at(when + 0.05, place + (3, 0, 0))[1] > 0).sum(), 2)
        self.assertEqual((flashes.at(when + 0.5, near)[1] > 0).sum(), 0)
        self.assertEqual(shards.at(when + 0.02, near)[1].sum(), 1)
        self.assertLess(np.linalg.norm(shards.at(when + 0.5, near)[0][1, 3] - near), 10)
        shards.flights = {}
        self.assertEqual(shards.at(when + 0.02, place + (20, 0, 0))[1].sum(), 0)

    def test_the_rails_of_aridias_pod_and_the_nebulas_drawbridge_are_out(self):
        found = self.groups(2)
        for number, height in ((1057, 28.75), (1058, 22.75)):
            np.testing.assert_allclose(found[number].matrices[0, 3], (264.404, 253.431, height), atol=0.01)
        rails, plates = (self.groups(6)[number].matrices for number in (1029, 1030))
        self.assertEqual((len(rails), len(plates)), (40, 20))
        for place in ((204.703, 164.917, 130.448), (205.96, 184.293, 130.448)):     # both ends, as the running level has them
            self.assertLess(min(np.linalg.norm(rails[:, 3] - place, axis=1)), 0.01)
            self.assertLess(min(np.linalg.norm(plates[:, 3] - place, axis=1)), 0.01)


class RobotTests(unittest.TestCase):
    """The lights of robots: draw_plasmabot_effect_quads, draw_veldin_robot_effect_quad and draw_three_moby_effect_quads."""

    def setUp(self):
        if not os.environ.get('RAC1_ISO'):
            self.skipTest('RAC1_ISO is not set')

    def test_each_has_its_lights(self):
        for number, make, function, lights in ((0, nearby.electroids, 0x2E1C78, 1), (15, nearby.plasmabots, 0x296710, 6), (17, nearby.robomutts, 0x2F0448, 3)):
            with self.subTest(level=number):
                r = glows.Reader(level(number), lambda n: n)
                numbers = {0: 1440, 15: 28, 17: 1382}
                row = next(i for i, thing in enumerate(r.placed) if thing['number'] == numbers[number])
                r.only = lambda i: i == row
                part, = make(r)[function]
                part.clock = 2.0
                batches = list(part.batches(np.array(r.placed[row]['position']) + (6, 0, 2), None))
                self.assertEqual(sum(len(batch[0]) for batch in batches), 6 * lights)
                self.assertLess(max(np.abs(batch[0] - part.points.where(120)[0][0]).max() for batch in batches), 4)

    def test_a_plasmabot_has_its_eyes_beside_each_other(self):
        points = nearby.robots(level(15), 28, None, (2, 2), [(0.4, 0.1, 0.125), (0.4, -0.1, 0.125)])[1]()
        self.assertAlmostEqual(float(np.linalg.norm(np.diff(points(0.0)[0], axis=0))), 0.2, places=4)


class ViewerTests(unittest.TestCase):
    def test_what_comes_before_the_objects_is_computed_with_the_rest(self):
        effect = lambda first: types.SimpleNamespace(first=first, step=mock.Mock(), frame=lambda _eye, _forward: dict(
            positions=np.zeros((3, 3)), uvs=np.zeros((3, 2)), colours=np.zeros((3, 4)), runs=[first], particles=None))
        shown, drawn = live_effects.Effects(), []
        view = mock.MagicMock(_eye=(0.0, 0.0, 0.0), _yaw=0.0, _pitch=0.0, game_time=lambda: 1.0)
        self.assertFalse(shown.split())
        shown.made = [effect(False), effect(True)]
        self.assertTrue(shown.split())
        with mock.patch.object(live_effects, 'hidden', lambda _view, _zone: False), \
                mock.patch('nwo.levels.vertex_lit._program', lambda *_args: (1, mock.MagicMock())), \
                mock.patch.object(shown, '_surfaces', lambda _view, frame, _program, _u: drawn.append(frame['runs'][0])):
            shown.draw(view, first=True)
            self.assertEqual(drawn, [True])
            shown.draw(view)
            self.assertEqual(drawn, [True, False])
            self.assertEqual([made.step.call_count for made in shown.made], [1, 1])
            shown.draw(view)
        self.assertEqual(drawn, [True, False, False, True])     # by itself it draws all

    def test_a_moving_group_is_asked_where_it_is_in_the_frame(self):
        asked, sent = [], []
        group = types.SimpleNamespace(rows=lambda clock, eye: asked.append((clock, eye.tolist())) or np.full((1, 16), 2.0, np.float32))
        calls = dict.fromkeys(('glGenBuffers', 'glBindBuffer', 'glBufferData'), lambda *_args: None)
        calls['glBufferSubData'] = lambda _target, _at, size, _data: sent.append(size)
        view = types.SimpleNamespace(_ext=calls, _models={'a': {}, 'b': {}}, _eye=(1.0, 2.0, 3.0), _cull_counts={}, _draw_list=(),
                                     GL_ARRAY_BUFFER=1, show_actors=True, _zones={}, _hidden_zones=set(), game_time=lambda: 5.0,
                                     zone_state=lambda _model: None)
        shown = live_effects.Effects()
        with mock.patch.object(live_effects, 'hidden', lambda _view, _zone: False):
            shown.set_objects(view, 'a', [np.ones((1, 16))], group)
            shown.set_objects(view, 'b', [np.ones((1, 16))])
            shown.refresh(view)
        self.assertEqual(asked, [(5.0, [-2.0, 1.0, 3.0])])     # once, in the games' axes; the still one is not asked
        self.assertEqual(sent, [64, 64])


if __name__ == '__main__':
    unittest.main()
