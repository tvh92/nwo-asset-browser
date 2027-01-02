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
from nwo.games.ps2 import disc, level, moby, scene, scenery, static, world
from nwo.levels import level_motion, sway, vertex_lit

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

    def test_what_glows_has_its_own_colour_in_any_light(self):
        out = world.lit_moby(np.tile([0, 0, 1.0], (2, 1)), np.eye(4), 0, (10, 10, 10), one_light(), None, (np.array([False, True]), (67, 230, 132)))
        self.assertEqual(out.tolist(), [[138, 138, 138, 128], [67, 230, 132, 128]])

    def test_the_vertices_that_glow_come_in_runs(self):
        state = moby._List()
        for _ in range(6):
            state.positions.append((0, 0, 0))
            state.angles.append((0, 0))
            state.uvs.append((0, 0))
            state.skins.append(((0, 256),))
        state.glows = [slice(1, 3), slice(5, None)]
        self.assertNotIn('glow', state.part('body', 'body', 1.0))      # the class names no colour
        state.glow = (1, 2, 3)
        mask, colour = state.part('body', 'body', 1.0)['glow']
        self.assertEqual((mask.tolist(), colour), ([False, True, True, False, False, True], (1, 2, 3)))

    def test_the_middle_of_a_class_is_in_units_of_its_scale(self):
        for kind, at, scale in (('tie', 0x30, 0x40), ('shrub', 0, 0x20)):
            data = bytearray(0x50)
            struct.pack_into('<4f', data, at, 1.0, 2.0, 3.0, 9.0)
            struct.pack_into('<f', data, scale, 0.5)
            self.assertEqual(static.centre(kind, data, 'rac1'), (1.0, 1.5, 0.5))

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


def terrain_block(strip=(0, 1, 2, 3), st=(4096, 0)):
    """A block of one fragment: three vertices, and a fourth the finest detail adds on the first one's position."""
    def vif(command, count, *chunks):
        data = b''.join(chunks)
        return struct.pack('<I', command << 24 | count << 16) + data + bytes(-len(data) % 4)
    counts = [3, 0, 0, 0, 0, 1] + [0] * 14
    common = (vif(world.V4_16, 5, struct.pack('<20H', *counts)) + vif(world.V4_32, 5, bytes(80)) + vif(world.STROW, 0, bytes(16))
              + vif(world.V4_16, 3, *(struct.pack('<4h', 0, 0, 0, 2 * i) for i in range(3)))
              + vif(world.STROW, 0, struct.pack('<4i', 1024, 0, 0, 0))
              + vif(world.V3_16, 3, struct.pack('<9h', 0, 0, 0, 1024, 0, 0, 0, 1024, 0)))
    common += bytes(-len(common) % 16)
    fine = (vif(world.V4_8, 2, struct.pack('<8b', len(strip) - 128, 0, 0, 0, 0, 0, 0, 0)) + vif(world.V4_8, 1, bytes(strip))
            + vif(world.V4_16, 1, struct.pack('<4h', *st, 0, 0)))
    end = len(common) + len(fine)
    header = bytearray(64)
    struct.pack_into('<I', header, 0x10, 64)
    struct.pack_into('<5H', header, 0x16, 0, len(common), len(common), 0, end)
    header[0x22], header[0x28], header[0x3C] = len(common) // 16, 1, 3
    struct.pack_into('<H', header, 0x30, end)
    return struct.pack('<2I', 16, 1) + bytes(8) + bytes(header) + common + fine + bytes(16 + 3 * 8)


class TerrainTests(unittest.TestCase):
    def test_the_finest_detail_may_add_vertices_without_a_position(self):
        part, notes = world.terrain(terrain_block(), one_light(), 'rac3')
        self.assertEqual(notes, [])
        self.assertEqual(part['faces'][0].tolist(), [[0, 1, 2], [1, 2, 3]])
        self.assertEqual(part['positions'][3].tolist(), part['positions'][0].tolist())
        self.assertEqual(part['uvs'][3].tolist(), [1, 0])

    def test_a_negative_texture_coordinate_is_stored_doubled(self):
        part, _notes = world.terrain(terrain_block(st=(-8192, 8192)), one_light(), 'rac3')
        self.assertEqual(part['uvs'][3].tolist(), [-1, 2])

    def test_a_strip_that_names_no_vertex_leaves_its_fragment_out(self):
        part, notes = world.terrain(terrain_block((0, 1, 2, 4)), one_light(), 'rac3')
        self.assertIsNone(part)
        self.assertIn('names no vertex', notes[0])


def setup(alpha, fix=0x80):
    return bytes(64) + struct.pack('<IIIi', alpha, fix, static.ALPHA_1, 0)


class LayerTests(unittest.TestCase):
    def second(self, flags, body, game, size=1, alpha=0x58):
        entry = bytearray(16)
        entry[4], entry[11], entry[14], entry[15] = 1, 1, flags, size
        data = bytes(16) + struct.pack('<4i4I4I', 80, 0, 0, 0, 255, 128, 0, 128, 1, 1, 0, 0) + body
        (layer,), vectors = static._second(data, 0, entry, 2, bytes(80) + setup(alpha), game)
        return layer, vectors[:2]

    def test_blending(self):
        self.assertEqual(static._blended(setup(0x58)), (1, 1.0, True))
        self.assertEqual(static._blended(setup(0x68, 0x40)), (1, 0.5, False))
        self.assertEqual(static._blended(setup(0xA8)), (0, 1.0, False))
        self.assertEqual(static._blended(setup(0x20)), (0, 1.0, False))
        self.assertRaises(ValueError, static._blended, setup(0x44))

    def test_a_reflection_keeps_a_packed_normal_a_vertex(self):
        up, side = 511 << 22, (-1024 & 0x7FF) << 11   # the games' +Z and -Y
        for game, flags, kind in (('rac2', 1, static.NORMAL), ('rac3', 10, static.EYE), ('rac4', 10, static.EYE)):
            layer, vectors = self.second(flags, struct.pack('<4I', up, side, 0, 0), game)
            self.assertEqual(layer, static.Layer(1, kind, (255, 128, 0), 1, 1.0, True, 0, 0))
            self.assertEqual(vectors.tolist(), [[0, 1, 0], [-1, 0, 0]])

    def test_a_sphere_map_keeps_its_normals_axis_by_axis(self):
        layer, vectors = self.second(4, bytes(16) + bytes((0, 127, 0, 0, 0, 0, 0, 0, 127, 0, 0, 0, 0, 0, 0, 0)), 'rac3')
        self.assertEqual((layer.kind, vectors.tolist()), (static.SPHERE, [[0, 1, 0], [0, 0, 1]]))

    def test_stored_coordinates_name_the_matrix_that_moves_them(self):
        for game, flags in (('rac2', 4), ('rac3', 16)):
            layer, vectors = self.second(flags, struct.pack('<8h', 4096, -2048, 0, 8192, 0, 0, 0, 0), game)
            self.assertEqual((layer.kind, layer.slide), (static.STORED, 1))
            self.assertEqual(vectors.tolist(), [[1, -0.5, 0], [0, 2, 0]])

    def test_a_packet_without_a_second_pass_may_move_its_own_texture(self):
        entry = bytearray(16)
        entry[4] = 1
        for game, flags, matrix in (('rac2', 6, 1), ('rac4', 33, 2), ('rac2', 8, 0), ('rac4', 8, 0)):
            entry[14] = flags
            found = static._second(bytes(16), 0, entry, 0, b'', game)
            self.assertEqual(found and found[0][0].own_slide, matrix or None)

    def test_a_layer_gets_a_material_of_its_own_and_a_still_matrix_none(self):
        shine, still = static.Layer(1, static.EYE, (255, 0, 0), 1, 1.0, True, 0, 0), static.Layer(None, 0, (128,) * 3, 1, 0.0, False, 0, 2)
        corners, up = np.array([[0.0, 0, 0], [0, 0, 1], [1, 0, 0]]), np.tile([0.0, 1, 0], (3, 1))
        part = dict(positions=corners, normals=up, uvs=np.zeros((3, 2)), layered=dict(vectors=up, faces={
            (0, None): [(0, 1, 2)], (0, shine): [(0, 1, 2)], (0, still): [(0, 1, 2)]}))
        shape, layers = scene.layered(part, lambda slot: dict(path=f'materials/{slot}', name=str(slot)), {1: (1, 0)})
        self.assertEqual([m['path'] for m in shape['materials']], ['materials/0', *layers])
        self.assertEqual(shape['batches'][0][2], 2)
        self.assertEqual(list(layers.values()), [(0, shine)])
        self.assertEqual(len(shape['raw_vectors']), 9)
        moving = scene.layered(part, lambda slot: dict(path=f'materials/{slot}', name=str(slot)), {2: (1, 0)})[1]
        self.assertEqual([layer.own_slide for _slot, layer in moving.values()], [0, 2])

    def test_a_slide_ends_where_it_started_when_the_clock_starts_again(self):
        slide = scenery.slide((0.2, -0.04))
        self.assertEqual(slide(0), (0, 0))
        self.assertAlmostEqual(slide(1)[0], 0.2, 3)
        self.assertAlmostEqual(slide(1)[1], 0.96, 3)
        self.assertLess(max(min(v, 1 - v) for v in slide(scenery.PERIOD - 1e-6)), 1e-6)


class SwayTests(unittest.TestCase):
    def test_a_class_names_its_mode(self):
        data = bytearray(0x40)
        for kind, game, at in (('shrub', 'rac1', 0x14), ('shrub', 'rac4', 0x14), ('tie', 'rac1', 0x24), ('tie', 'rac3', 0x3C)):
            for flags, mode in ((0x11, 0), (2, 1), (4, 2), (6, 0)):
                struct.pack_into('<H', data, at, flags)
                self.assertEqual(scenery.sway_mode(kind, bytes(data), game), mode)
            struct.pack_into('<H', data, at, 0)

    def test_an_instance_carries_its_mode_and_phase(self):
        self.assertEqual(sway.code(0, 77), 1)
        self.assertEqual(scenery.sway_codes('shrub', 'rac2', 2, [0, 1, 9]), [1025, 1089, 1089])
        self.assertEqual(scenery.sway_codes('tie', 'rac1', 1, [0, 1, 2]), [513, 513, 514])
        self.assertEqual(scenery.sway_codes('tie', 'rac3', 1, [0, 1, 2]), [513] * 3)

    def test_the_wind_repeats_when_the_clock_starts_again(self):
        for serial, rate in (('SCUS_971.99', 60), ('SCES_516.07', 50)):
            self.assertEqual(scenery.frame_rate(serial), rate)
            self.assertEqual(scenery.PERIOD * rate % sway.PHASES, 0)

    def test_only_a_swaying_model_asks_for_the_clock(self):
        view = mock.Mock(world=dict(sway=dict(rate=60, models={'a'})))
        view.game_time.return_value = 2.0
        sway.bind(view, dict(uSway=5), dict(path='b'))
        view.game_time.assert_not_called()
        view._shading.glUniform1i.assert_called_with(5, -1)
        sway.bind(view, dict(uSway=5), dict(path='a'))
        view._shading.glUniform1i.assert_called_with(5, 120)
        self.assertFalse(sway.sways(mock.Mock(world=None), dict(path='a')))

    def test_drawing_and_picking_sway_alike(self):
        for shader in (vertex_lit.SCENERY_VERTEX, level_motion.PICK_VERTEX):
            self.assertEqual(shader.count(sway.VERTEX), 1)
            self.assertEqual(shader.count('swayed('), 2)
        self.assertNotIn('swayed', vertex_lit.VERTEX)   # Size Matters draws with this one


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

    def test_what_ties_add_to_their_first_pass(self):
        for game, number, kinds, slides in (('rac2', 10, {static.NORMAL}, {}), ('rac2', 9, {0, static.NORMAL}, {1: 0.2}),
                                            ('rac3', 1, {static.EYE, static.SPHERE}, {}), ('rac3', 8, {static.STORED}, {1: -0.3}),
                                            ('rac4', 14, {0}, {1: 0.05, 2: -0.05})):
            if not os.path.isfile(ISOS[game]):
                continue
            with self.subTest(game=game, level=number):
                source, found = level.Level(disc.Disc(ISOS[game]), number), set()
                for _number, start, _word, _slots in source.classes('tie'):
                    if start > 0:
                        parts, notes, _opaque = static.tie(source.block(start), game)
                        self.assertFalse([note for note in notes if 'does not decode' in note])
                        found |= {layer.kind for _slot, layer in (parts[0]['layered'] or dict(faces=()))['faces'] if layer}
                self.assertEqual(found, kinds)
                speeds = scenery.slides(world.World(source).gameplay, game, number)
                self.assertEqual({matrix: round(s, 3) for matrix, (s, _t) in speeds.items()}, slides)


if __name__ == '__main__':
    unittest.main()
