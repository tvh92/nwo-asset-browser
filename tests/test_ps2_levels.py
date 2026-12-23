"""PS2 levels in the level viewer: light, placement and fog on built data, and one level of each real disc.

The real-disc tests read RAC1_ISO, RAC2_ISO, RAC3_ISO and RAC4_ISO and skip without them.
"""
import os
from pathlib import Path
import queue
import struct
import threading
import unittest
from unittest import mock

import numpy as np

from nwo import games
from nwo.games.ps2 import static, world

ISOS = {game: os.environ.get(f'{game.upper()}_ISO', '') for game in ('rac1', 'rac2', 'rac3', 'rac4')}


def one_light(back=0.0):
    """Sets whose first shines straight down at full white."""
    sets = np.zeros((world.LIGHT_SETS, 4, 4))
    sets[0, 0], sets[0, 1] = (1, 1, 1, back), (0, 0, -1, 0)
    return sets


class LightTests(unittest.TestCase):
    def test_a_light_adds_to_the_faces_turned_to_it(self):
        out = world.lit(one_light(), 0, np.array([[0, 0, 1.0], [1, 0, 0], [0, 0, -1]]), np.full((3, 3), 10))
        self.assertEqual(out[:, 0].tolist(), [138, 10, 10])

    def test_a_negative_back_factor_lights_faces_turned_away(self):
        out = world.lit(one_light(-0.5), 0, np.array([[0, 0, -1.0]]), np.full((1, 3), 100))
        self.assertEqual(out[0].tolist(), [164, 164, 164])

    def test_a_metal_layer_takes_a_quarter_of_the_light_over_a_fixed_grey(self):
        normals = np.array([[0, 0, 1.0], [0, 0, -1], [0, 0, 1]])
        out = world.lit_moby(normals, np.eye(4), 0, (10, 10, 10), one_light(-0.5), np.array([False, True, True]))
        self.assertEqual(out.tolist(), [[138, 138, 138, 128], [112, 112, 112, 128], [144, 144, 144, 128]])

    def test_a_selector_blends_two_sets(self):
        out = world.lit(one_light(), 0x80 << 8 | 1 << 4, np.array([[0, 0, 1.0]]), np.zeros((1, 3)))
        self.assertEqual(out[0].tolist(), [64, 64, 64])

    def test_a_moby_names_its_sets_and_their_blend_in_bytes(self):
        self.assertEqual(world.moby_select(0x0F0F), 0xFF)   # no share: the first set alone
        blend = world.moby_select(0x800100)
        self.assertEqual(blend, 0x80 << 8 | 1 << 4)
        out = world.lit_moby(np.array([[0, 0, 1.0]]), np.eye(4), blend, (0, 0, 0), one_light())
        self.assertEqual(out[0].tolist(), [64, 64, 64, 128])

    def test_only_deadlocked_repeats_the_high_bits(self):
        self.assertEqual(world.unpack_5551([0x801F]).tolist(), [[248, 0, 0, 128]])
        self.assertEqual(world.unpack_5551([0x801F], replicate=True).tolist(), [[255, 0, 0, 128]])

    def test_the_last_slot_is_lit_unless_the_class_has_a_flat_colour(self):
        light = dict(normals=np.tile([0, 0, 1.0], (512, 1)), weights=np.eye(512, dtype=np.float32)[-1:], flat=None, scales=None)
        slots = np.full((512, 4), 20)
        args = np.eye(4), 0, slots, one_light()
        self.assertEqual(world.lit_static(light, *args)[0].tolist(), [148, 148, 148, 20])
        self.assertEqual(world.lit_static(dict(light, flat=(1, 2, 3, 4)), *args)[0].tolist(), [1, 2, 3, 4])

    def test_the_flat_colour_is_read_only_where_the_class_flags_it(self):
        data = bytearray(0x200)
        struct.pack_into('<IH', data, 0x34, 0x100, 1)
        data[0x4C:0x50] = bytes((9, 8, 7, 6))
        with mock.patch.object(static, '_slot_terms', return_value=[[(0, 1)]]):
            self.assertIsNone(static._later_normals(bytes(data), 'rac2')[1]['flat'])
            data[0x3C] = 0x10
            self.assertEqual(static._later_normals(bytes(data), 'rac2')[1]['flat'], (9, 8, 7, 6))


class PlacementTests(unittest.TestCase):
    def test_rows_turn_the_games_axes_to_y_up(self):
        columns = world.euler_columns(np.array([[1.0, 2, 3]]), np.zeros((1, 3)), np.array([2.0]))
        out = world.rows(columns)[0].reshape(4, 4)
        self.assertEqual(out[3].tolist(), [2, 3, 1, 1])
        np.testing.assert_allclose(out[:3, :3], np.eye(3) * 2)

    def test_a_table_past_its_file_raises(self):
        with self.assertRaises(ValueError):
            world._table(struct.pack('<5i', 4, 99, 0, 0, 0), 0, 0x70)


class SettingsTests(unittest.TestCase):
    def test_fog_and_background(self):
        found = world.settings(struct.pack('<i6i4f', 4, 255, 0, 0, 0, 255, 0, 1024, 10240, 255, 51))
        self.assertEqual(found['background'], [1, 0, 0])
        self.assertEqual(found['fog'], dict(colour=[0, 1, 0], near=1, far=10, near_keep=1, far_keep=0.2))

    def test_no_settings_and_no_fog(self):
        self.assertEqual(world.settings(struct.pack('<i', 0)), dict(background=None, fog=None))
        self.assertIsNone(world.settings(struct.pack('<i6i4f', 4, *[0] * 6, 0, 0, 255, 255))['fog'])


class DiscTests(unittest.TestCase):
    """The first level after the menus of each disc, through the level viewer's own entry points."""

    def check(self, name):
        if not Path(ISOS[name] or '\0').is_file():
            self.skipTest(f'{name.upper()}_ISO is not set')
        from nwo.levels import panel, scene
        self.assertTrue(games.by_id(f'ps2_{name}').own_levels)
        source, out = scene.open_archive(ISOS[name]), queue.Queue()
        self.addCleanup(source.close)
        with mock.patch('nwo.games.ps2.live.supported', return_value=False):   # test_ps2_live runs a level
            panel.load_level(lambda: source, scene.level_list(source)[1], out, threading.Event())
        events = []
        while not out.empty():
            events.append(out.get())
        kinds = {event[0] for event in events}
        self.assertFalse([e for e in events if e[0] in ('error', 'fatal')])
        self.assertLessEqual({'world', 'materials', 'done'}, kinds)
        shapes = {e[1]: e[2] for e in events if e[0] == 'model'}
        for kind in ('terrain/', 'ties/', 'shrubs/'):
            self.assertTrue(any(path.startswith(kind) for path in shapes), kind)
        self.assertTrue(any(e[0] == 'actors' for e in events))
        for shape in shapes.values():   # a colour per vertex of every instance
            self.assertEqual(shape['instance_colours'].shape[1:], (len(shape['positions']) // 3, 4))

    def test_ratchet_and_clank(self):
        self.check('rac1')

    def test_going_commando(self):
        self.check('rac2')

    def test_up_your_arsenal(self):
        self.check('rac3')

    def test_deadlocked(self):
        self.check('rac4')


if __name__ == '__main__':
    unittest.main()
