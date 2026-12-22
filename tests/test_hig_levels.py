"""Levels of the High Impact Games titles: gameplay files, light, fog and sky on synthetic data, and a level of each disc."""
import os
from pathlib import Path
import queue
import struct
import threading
import unittest

import numpy as np

from nwo import games
from nwo.games.hig import bog, gde, level_check, scene, source
from nwo.levels import vertex_lit

ISOS = {name: os.environ.get(name) for name in ('RACSM_PS2_ISO', 'RACSM_PSP_ISO', 'SAC_PSP_ISO', 'SAC_PS2_ISO')}


def matrix(x=0.0, y=0.0, z=0.0, scale=1.0):
    out = np.eye(4) * scale
    out[3] = x, y, z, 1
    return out.astype('<f4').tobytes()


def gameplay(version=60, choice=1, fog=True):
    """A gameplay file with one tie (two lights), one shrub, a placed crate, a reserve and a fog object."""
    size, name = bog.CLASS_ROWS[version]
    body, sections = bytearray(0x80), [(0, 0)] * 12

    def put(data):
        at = len(body)
        body.extend(data)
        return at
    sections[bog.POINTS] = put(struct.pack('<4fIf', 0, 10, 0, 1, 0xFF0000FF, 4)), 1
    sections[bog.DIRECTIONS] = put(struct.pack('<4fI', 0, 1, 0, 0, 0xFF808080)), 1
    models = put(struct.pack('<13I', 0, 0xAAAA, *[0] * 11) + struct.pack('<13I', 0, 0xBBBB, *[0] * 11))
    box = put(struct.pack('<I', 0) + matrix(scale=3) + bytes(72))
    data = put(struct.pack('<I2fI2fI', box, 32, 256, 0x00EBA63E, 32, 256, 0))
    classes = put(bytes(2 * size))
    first = put(b''.join([matrix(1, 2, 3) + struct.pack('<16I', classes, 0x100 | choice, *[0] * 7, 0x8001, *[0] * 6),
                          bytes(64) + struct.pack('<16I', classes, *[0] * 8, 0x8000, *[0] * 6),
                          matrix() + struct.pack('<16I', classes + size, 0, 0, 0, 0, data, 0, 0, 0, 0x8001 if fog else 0x8000, *[0] * 6)]))
    for row, (models_at, start, number, count, choices) in enumerate([(models, first, 0x1234, 2, 2), (0, first + 256, bog.FOG, 1, 0)]):
        words = [0] * (size // 4)
        words[1], words[3], words[name], words[name + 3], words[name + 6] = models_at, start, number, count, 0x5000000 | choices
        struct.pack_into(f'<{size // 4}I', body, classes + row * size, *words)
    sections[bog.CLASSES], sections[bog.MOBYS] = (classes, 2), (first, 3)
    tie = put(matrix(5) + struct.pack('<4f2f3I', 0, 1, 64, 128, 8, 0, 0, 0xFF102030, 0xFF020100) + struct.pack('<4bI', 0, -127, 0, 0, 0xFF0000FF)
              + struct.pack('<4bI', 127, 0, 0, 0, 0xFFFFFFFF) + matrix(6) + struct.pack('<4f2f3I', 0, 1, 64, 128, 8, 0, 0, 0xFFFFFFFF, 0xFF000100))
    shrub = put(matrix(7) + struct.pack('<5I', 0, 0xFF332211, 0, 0, 0x01000128) + struct.pack('<4bI', 0, 0, -127, 0, 0xFF00FF00))
    sections[bog.TIES] = put(struct.pack('<6I', 1, 0xCCCC, 0, 0, tie, 2)), 1
    sections[bog.SHRUBS] = put(struct.pack('<6I', 1, 0xDDDD, 0, 0, shrub, 1)), 1
    struct.pack_into('<4s4I', body, 0, b'BOG ', version, len(body), 0, 0xFF404040)
    for i, pair in enumerate(sections):
        struct.pack_into('<2I', body, 0x14 + 8 * i, *pair)
    return bytes(body)


class GameplayTests(unittest.TestCase):
    def test_mobys_of_both_versions(self):
        for version in bog.CLASS_ROWS:
            placed, reserve, _fog = bog.Bog(gameplay(version)).mobys()
            self.assertEqual((placed.kind, placed.model, placed.placed), (0x1234, 0xBBBB, True))
            self.assertEqual(placed.matrix[3].tolist(), [1, 2, 3, 1])
            self.assertEqual((reserve.placed, reserve.matrix), (False, None))

    def test_a_row_of_a_static_is_as_long_as_its_lights(self):
        first, second = bog.Bog(gameplay()).statics('tie')
        self.assertEqual((first.model, first.ambient, len(first.lights)), (0xCCCC, 0xFF102030, 2))
        self.assertEqual(first.lights[0], bog.Light((0, 1, 0), (255, 0, 0)))   # stored as the way the light travels
        self.assertEqual((second.matrix[3, 0], second.lights), (6, ()))
        shrub, = bog.Bog(gameplay()).statics('shrub')
        self.assertEqual((bog.rgb(shrub.ambient), shrub.lights[0].colour), ((0x11, 0x22, 0x33), (0, 255, 0)))

    def test_damaged_files_raise(self):
        with self.assertRaises(ValueError):
            bog.Bog(gameplay()[:-4])
        with self.assertRaises(ValueError):
            bog.Bog(gameplay(choice=2)).mobys()

    def test_fog_of_each_console(self):
        found = scene.fog(bog.Bog(gameplay()), False)
        self.assertEqual((found['near'], found['far'], found['reciprocal']), (64, 512, True))
        self.assertEqual([round(c * 255) for c in found['colour']], [0x3E, 0xA6, 0xEB])
        found = scene.fog(bog.Bog(gameplay(58)), True)
        self.assertEqual((found['near'], found['far'], found['far_keep'], found['reciprocal']), (32, 256, 0, False))
        self.assertIsNone(scene.fog(bog.Bog(gameplay(fog=False)), False))


class LightTests(unittest.TestCase):
    def test_ambient_and_facing_lights_add_up_to_a_limit(self):
        normals = np.array([[0.0, 1, 0], [0, -1, 0]])
        light = bog.lit(normals, np.eye(4), 0xFF404040, [((0, 1, 0), (255, 0, 0), 1.0)])
        np.testing.assert_allclose(light * 128, [[32 + 127, 32, 32], [32, 32, 32]])
        self.assertEqual(bog.lit(normals, np.eye(4), 0xFFFFFFFF, [((0, 1, 0), (255, 0, 0), 1.0)], 128)[0, 0], 1)

    def test_a_moving_object_takes_its_three_strongest_lights(self):
        level = bog.Bog(gameplay())
        sun, lamp = bog.near_lights(np.zeros(3), level.points(), level.directions())
        self.assertEqual(sun[1], (128, 128, 128))
        self.assertAlmostEqual(lamp[2], 4 / (2 * 10.1))
        self.assertEqual(len(bog.near_lights(np.array([0, 31.0, 0]), level.points(), level.directions())), 1)

    def test_unlit_materials_and_level_geometry_keep_their_vertex_colours(self):
        part = dict(colours=np.full((6, 4), 0.5), normals=np.tile([0.0, 1, 0], (6, 1)), faces={0: np.array([[0, 1, 2]]), 1: np.array([[3, 4, 5]])})
        materials = [dict(flags=0), dict(flags=gde.UNLIT)]
        lit = scene.vertex_light(part, gde.TIE, materials, np.eye(4), 0, ())
        self.assertEqual(lit[[0, 3]].tolist(), [[0, 0, 0, 64], [64, 64, 64, 64]])
        self.assertTrue((scene.vertex_light(part, gde.LEVEL, materials, None, 0, ()) == 64).all())

    def test_psp_vertex_colours(self):
        words = np.array([0x8000 | 31 | 15 << 5], np.uint16)
        np.testing.assert_allclose(gde.psp_colours(words, 5551, 2.0), [[2, 30 / 31, 0, 1]])
        np.testing.assert_allclose(gde.psp_colours(np.array([0x5F0F], np.uint16), 4444), [[1, 0, 1, 1 / 3]])


class SkyTests(unittest.TestCase):
    def test_solid_materials_come_first_then_the_farthest(self):
        part = dict(positions=np.array([[9.0, 0, 0]] * 3 + [[50.0, 0, 0]] * 3 + [[20.0, 0, 0]] * 3), uvs=np.zeros((9, 2)), colours=np.ones((9, 4)),
                    faces={i: np.arange(3).reshape(1, 3) + 3 * i for i in range(3)})
        found = scene.shells(part, [dict(test=0, blend=1), dict(test=9, blend=0), dict(test=0, blend=0)], lambda slot: slot)
        self.assertEqual([list(shell['faces']) for shell in found], [[2], [0], [1]])
        self.assertEqual([shell['blend'] for shell in found], [0, 1, 0])
        self.assertEqual(scene.shells(dict(part, positions=part['positions'] / 100), [], None), [])

    def test_the_viewer_knows_the_fog_curve(self):
        self.assertIn('uFogReciprocal', vertex_lit.UNIFORMS)
        self.assertIn('uFogReciprocal', vertex_lit.FRAGMENT)


class GlowTests(unittest.TestCase):
    def test_which_levels_have_a_bloom(self):
        names = ('level10', 'level04_Giantclank', 'levelMP03_Coop', 'lobby', 'level03_airboard_race')
        self.assertEqual([scene.glows(name, False) for name in names], [True, False, False, False, True])
        self.assertEqual([scene.glows(name, True) for name in names], [True, False, True, True, True])


class IndexTests(unittest.TestCase):
    def test_a_level_held_twice_is_read_from_the_file_named_after_it(self):
        scan = lambda name: dict(file=f'ART/LEVELS/{name}/DATA/X.WAD', models=[], textures=[], clips=[], errors=[],
                                 levels=[dict(path='levels/Home', file=f'ART/LEVELS/{name}/DATA/X.WAD')])
        index = source.build_index([scan('BUFFER1'), scan('HOME'), scan('BUFFER2')])
        self.assertEqual([level['file'] for level in index['levels']], ['ART/LEVELS/HOME/DATA/X.WAD'])

    def test_sheared_placements_are_counted(self):
        bent = np.eye(4)
        bent[0, 1] = 0.5
        self.assertEqual(level_check.sheared(np.stack([np.eye(4) * 3, bent])), 1)


class DiscTests(unittest.TestCase):
    """One level of each disc, through the level viewer's own entry points."""

    def check(self, name, path, **expected):
        if not Path(ISOS[name] or '\0').is_file():
            self.skipTest(f'{name} is not set')
        from nwo.levels import panel, scene as levels
        archive, out = levels.open_archive(ISOS[name]), queue.Queue()
        self.addCleanup(archive.close)
        self.assertTrue(archive.level_game.own_levels)
        self.assertIn(path, levels.level_list(archive))
        panel.load_level(lambda: archive, path, out, threading.Event())
        events = []
        while not out.empty():
            events.append(out.get())
        self.assertFalse([e for e in events if e[0] == 'fatal'])
        self.assertLessEqual({'world', 'materials', 'actors', 'done'}, {e[0] for e in events})
        counts, _notes = level_check.check(archive, path)
        self.assertEqual({key: counts[key] for key in expected}, expected)
        self.assertEqual(counts['levels_loaded'], 1)
        self.assertGreater(counts['level_mobys_drawn'], 50)

    def test_size_matters_ps2(self):
        self.check('RACSM_PS2_ISO', 'levels/level01', level_ties=453, level_shrubs=1000)

    def test_size_matters_psp(self):
        self.check('RACSM_PSP_ISO', 'levels/level01', level_ties=356, level_shrubs=861)

    def test_secret_agent_clank(self):
        self.check('SAC_PSP_ISO', 'levels/level05_casino', level_ties=462, level_shrubs=166)

    def test_secret_agent_clank_ps2(self):
        self.check('SAC_PS2_ISO', 'levels/Level05_Casino', level_mobys=163)


class RecordTests(unittest.TestCase):
    def test_the_records_offer_levels(self):
        for name in ('sm_ps2', 'sm_psp', 'sac_psp', 'sac_ps2'):
            self.assertTrue(games.by_id(f'hig_{name}').has('levels'))


if __name__ == '__main__':
    unittest.main()
