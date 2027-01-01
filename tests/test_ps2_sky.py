"""The moving sky of the PS2 levels: turning shells and stars on built data, and what the levels of each real disc hold.

The real-disc tests read RAC1_ISO, RAC2_ISO, RAC3_ISO and RAC4_ISO and skip without them.
"""
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest

import numpy as np

from nwo.games.ps2 import disc, level, sky, world
from nwo.levels import vertex_lit

LOOKS = (0.0, 0.0, 1.0)   # along the games' X axis, Y up


def level_of(game, number, serial='SCUS_000.00', program=b''):
    return SimpleNamespace(game=game, number=number, disc=SimpleNamespace(identity=SimpleNamespace(serial=serial)), section=lambda _name: program)


def shells(count, **more):
    return dict(textures=[None] * 4, shells=[dict(positions=np.eye(3), **more) for _ in range(count)])


def program(table):
    """A level program with the turning function, the function that draws the shells, the one that names the table, and the table."""
    base = 0x100000
    jal = lambda k: 0x0C000000 | base + k * 4 >> 2
    enter, leave = 0x27BDFFF0, [0x03E00008, 0x27BD0010]
    code = [0x27BDFFC0, 0x2403000C, 0xFFB10018, 0x00838818, *leave]
    draw = len(code)
    code += [enter, jal(0), 0, *leave]
    end = len(code) + 8
    code += [enter, 0x3C020010, 0x24420000 | end * 4, jal(draw), 0xAF823C38, *leave, 0]
    data = struct.pack(f'<{len(code)}I', *code) + np.asarray(table, '<f4').tobytes()
    return struct.pack('<4I', base, len(data), 0, 0) + data


class TurnTests(unittest.TestCase):
    def test_the_angles_turn_about_z_first_and_x_last(self):
        quarter = np.pi / 2
        along_x = np.array([0.0, 0.0, 1.0])   # the games' X axis, Y up
        np.testing.assert_allclose(along_x @ sky.turn(0, 0, quarter), [1, 0, 0], atol=1e-12)      # to the games' Y
        np.testing.assert_allclose(along_x @ sky.turn(quarter, 0, quarter), [0, 1, 0], atol=1e-12)   # and on to their Z
        np.testing.assert_allclose(along_x @ sky.turn(0, quarter, 0), [0, -1, 0], atol=1e-12)

    def test_the_later_games_turn_from_the_stored_angles(self):
        found = sky.animate(level_of('rac3', 1), shells(1, spin=((0, 0, 0x4000), (0, 0, 5))))['shells'][0]
        np.testing.assert_allclose(found['turn'](0.0, LOOKS), sky.turn(0, 0, np.pi / 2), atol=1e-12)
        np.testing.assert_allclose(found['turn'](2.0, LOOKS), sky.turn(0, 0, np.pi / 2 + 600 * 2 * np.pi / 65536), atol=1e-12)
        self.assertNotIn('spin', found)

    def test_a_shell_that_only_starts_turned_does_not_move(self):
        found = sky.animate(level_of('rac4', 1), shells(1, spin=((0, 0, 0x4000), (0, 0, 0))))['shells'][0]
        self.assertNotIn('turn', found)
        np.testing.assert_allclose(found['positions'], sky.turn(0, 0, np.pi / 2), atol=1e-12)

    def test_ratchet_and_clank_starts_half_a_turn_on_and_counts_ticks(self):
        found = sky.animate(level_of('rac1', 14), shells(3))['shells']
        self.assertNotIn('turn', found[0])
        np.testing.assert_allclose(found[1]['turn'](0.0, LOOKS), sky.turn(0, 0, -np.pi), atol=1e-12)
        np.testing.assert_allclose(found[1]['turn'](50000 / 60, LOOKS), found[1]['turn'](0.0, LOOKS), atol=1e-9)
        np.testing.assert_allclose(sky.animate(level_of('rac1', 14, 'SCES_000.00'), shells(3))['shells'][2]['turn'](1000.0, LOOKS),
                                   sky.turn(0, 0, 0), atol=1e-9)

    def test_going_commandos_speeds_come_from_its_program(self):
        table = np.zeros((10, 3))
        table[1] = 0.0002, 0, -0.0001
        code = program(table)
        np.testing.assert_allclose(sky.frame_speeds(code), table, atol=1e-10)
        found = sky.animate(level_of('rac2', 2, 'SCES_000.00', code), shells(4))['shells']
        self.assertEqual(['turn' in shell for shell in found], [False, True, False, False])
        np.testing.assert_allclose(found[1]['turn'](1.0, LOOKS), sky.turn(0.01, 0, -0.005), atol=1e-8)

    def test_another_program_leaves_the_sky_still(self):
        for code in (b'', program(np.zeros((10, 3)))[:-64], program(np.full((10, 3), np.nan)), program(np.full((10, 3), 50.0))):
            self.assertIsNone(sky.frame_speeds(code))
        self.assertNotIn('turn', sky.animate(level_of('rac2', 1), shells(2))['shells'][1])

    def test_over_aranos_the_speed_goes_with_the_view(self):
        ahead = sky.Headed(0.002, 60.0)
        np.testing.assert_allclose(ahead(1.0, LOOKS), sky.turn(0, 0, -0.12), atol=1e-12)
        np.testing.assert_allclose(ahead(2.0, (1.0, 0.0, 0.0)), sky.turn(0, 0, -0.12), atol=1e-12)   # sideways: it stands still
        np.testing.assert_allclose(ahead(3.0, (0.0, 0.0, -1.0)), np.eye(3), atol=1e-12)
        np.testing.assert_allclose(ahead(0.5, LOOKS), sky.turn(0, 0, -0.06), atol=1e-12)             # the clock was set back


class StarTests(unittest.TestCase):
    def test_what_the_levels_make(self):
        self.assertEqual({n: f.fixed + f.pulsing + f.wanderers for n, f in sky.STARS.items()},
                         {0: 256, 2: 256, 5: 128, 6: 256, 7: 128, 13: 128, 15: 128, 17: 256})
        found = sky.animate(level_of('rac1', 2), shells(4))
        self.assertEqual(found['stars']['before'], 2)
        self.assertNotIn('stars', sky.animate(level_of('rac1', 2), dict(textures=[None], shells=[])))
        self.assertNotIn('stars', sky.animate(level_of('rac1', 1), shells(5)))

    def test_fixed_stars_flicker_and_wanderers_cross(self):
        field = sky.STARS[0]
        stars = sky.Stars(field, 60.0)
        first, same, later = stars(0.0), stars(0.0), stars(1.0)
        for key in first:
            np.testing.assert_array_equal(first[key], same[key])
        fixed = slice(0, field.fixed)
        np.testing.assert_array_equal(first['positions'][fixed], later['positions'][fixed])
        self.assertTrue((first['colours'][fixed, :3] != later['colours'][fixed, :3]).any(1).mean() > 0.9)
        self.assertTrue((first['positions'][fixed, 1] >= 16).all())
        self.assertTrue((first['positions'][field.fixed:] != later['positions'][field.fixed:]).any(1).all())
        colours = np.round(first['colours'] * 128)
        self.assertGreaterEqual(colours[fixed, :3].min(), 0x30)
        self.assertLessEqual(colours[fixed, :3].max(), 0x50 + 0x17 + 0x5C)
        self.assertEqual(set(map(tuple, colours[field.fixed:, :3].tolist())), {(0xF0, 0x20, 0x20)})

    def test_the_lights_of_the_nebula_fade_in_turn(self):
        field = sky.STARS[6]
        lights = slice(field.fixed, field.fixed + field.pulsing)
        stars = sky.Stars(field, 60.0)
        alphas = np.round(stars(23 / 60)['colours'][lights, 3] * 128)
        self.assertEqual(alphas.tolist(), [0x60, 0] * 3)
        np.testing.assert_allclose(stars(0.0)['positions'][lights][::2], [[27, 8, 12], [-15, 10, -20], [-25, 1, 15]])


class ViewerTests(unittest.TestCase):
    def test_a_star_is_a_square_that_faces_the_view(self):
        star = dict(positions=np.array([[0.0, 0, 10]]), half=np.array([2.0]), angles=np.zeros(1), colours=np.ones((1, 4)), textures=np.array([1]))
        quad = vertex_lit.star_quads(star, [7, 9], (1.0, 0, 0), (0, 1.0, 0))
        self.assertEqual(quad['positions'].tolist(), [[2, 0, 10], [0, -2, 10], [0, 2, 10], [-2, 0, 10]])
        self.assertEqual([(texture, tris.reshape(-1, 3).tolist()) for texture, tris in quad['faces']], [(9, [[0, 1, 2], [1, 2, 3]])])
        self.assertEqual(quad['blend'], 1)

    def test_the_sky_runs_on_where_the_clock_wraps(self):
        times = iter([10.0, 1023.0, 1.0, 5.0, 3.0])
        view, record = SimpleNamespace(game_time=lambda: next(times), animate_time=True, TIME_PERIOD=1024.0), dict(seen=0.0, laps=0)
        self.assertEqual([vertex_lit.sky_seconds(view, record) for _ in range(4)], [10, 1023, 1025, 1029])
        view.animate_time = False   # held and set back by hand
        self.assertEqual(vertex_lit.sky_seconds(view, record), 3)


class DiscTests(unittest.TestCase):
    def moving(self, game, number):
        path = os.environ.get(f'{game.upper()}_ISO', '')
        if not Path(path or '\0').is_file():
            self.skipTest(f'{game.upper()}_ISO is not set')
        opened = disc.Disc(path)
        self.addCleanup(opened.close)
        found = world.World(level.Level(opened, number)).sky()
        return found, {i: shell['turn'] for i, shell in enumerate(found['shells']) if 'turn' in shell}

    def test_ratchet_and_clank(self):
        found, turns = self.moving('rac1', 0)
        self.assertEqual(list(turns), [3])
        self.assertIn('stars', found)

    def test_going_commando(self):
        _found, turns = self.moving('rac2', 1)
        speeds = [turns[i].speed[2] for i in (1, 2, 3)]   # the European review disc's, or the American ones'
        self.assertTrue(any(np.allclose(speeds, known, rtol=0, atol=1e-9) for known in ([0.0009, 0.0007, 0.0005], [0.0008, 0.00045, 0.0003])), speeds)
        _found, turns = self.moving('rac2', 0)
        self.assertEqual([(i, type(turn)) for i, turn in turns.items()], [(i, sky.Headed) for i in (2, 3, 5)])

    def test_up_your_arsenal(self):
        _found, turns = self.moving('rac3', 1)
        np.testing.assert_allclose([turns[i].speed[2] / sky.ANGLE for i in (3, 4, 5, 6)], [5, 4, 3, 2])

    def test_deadlocked(self):
        _found, turns = self.moving('rac4', 1)
        np.testing.assert_allclose([turns[i].speed[1] / sky.ANGLE for i in (1, 3)], [-6, -8])


if __name__ == '__main__':
    unittest.main()
