"""Tools of Destruction's moby programs from a decrypted executable (nwo.games.luna.executable, nwo.viewer.luna_tod).

The real-game test reads RCF_TOD_GAME and skips without it, or without an EBOOT.elf in its USRDIR."""
import os
import struct
import tempfile
import unittest
from pathlib import Path

from nwo import games
from nwo.games import RCF_TOD
from nwo.games.luna import executable, material, programs
from nwo.viewer import luna_glsl, luna_tod
from tests.test_luna_formats import build_ighw
from tests.test_luna_programs import MICROCODE, instruction, wrapper, H0

GAME_FOLDER = os.environ.get('RCF_TOD_GAME', '')
BASE = 0x10000
OPAQUE, ALPHA = wrapper(MICROCODE, []), wrapper(instruction(0x01, H0, end=True), [])


def build_elf(table_offset=0x100):
    """A one-segment PPU ELF: the pointer array, its fifteen tables, and two programs in the moby table's rows."""
    tables, code = table_offset + 0x100, table_offset + 0x100 + 15 * 0x80
    body = bytearray(code + 0x200)
    for k in range(15):
        struct.pack_into('>I', body, table_offset + 8 * k, BASE + tables + 0x80 * k)
    moby = tables + 6 * 0x80
    for key in (0, 12):
        struct.pack_into('>I', body, moby + 4 * key, BASE + code)
        struct.pack_into('>I', body, moby + 4 * (32 + key), BASE + code + 0x100)
    body[code:code + len(OPAQUE)] = OPAQUE
    body[code + 0x100:code + 0x100 + len(ALPHA)] = ALPHA
    struct.pack_into('>H', body, code, 3)       # the register count in the size's high half
    head = b'\x7fELF\x02\x02'.ljust(0x20, b'\0') + struct.pack('>Q', 0x40)
    head = head.ljust(0x36, b'\0') + struct.pack('>HH', 0x38, 1)
    head = head.ljust(0x40, b'\0') + struct.pack('>IIQQQQQQ', 1, 5, 0x80, BASE, BASE, len(body), len(body), 0x10000)
    return head.ljust(0x80, b'\0') + bytes(body)


def record(features=0x0C, mode=0, flags=0):
    row = bytearray(0x80)
    row[0x10:0x14] = bytes((features, mode, 0, flags))
    struct.pack_into('>12f', row, 0x30, *range(1, 9), float('nan'), 0, 4, 0)
    return build_ighw({0x5000: (bytes(row), 1, 0x80)})


class ExecutableTests(unittest.TestCase):
    def test_the_moby_table_and_its_rows(self):
        table = executable.ExecutablePrograms(build_elf())
        self.assertEqual(table.program(0x0C, False)['microcode'], MICROCODE)
        self.assertEqual(table.program(0x0E, False)['microcode'], MICROCODE)     # gloss is not part of the key
        self.assertNotEqual(table.program(0x0C, True)['microcode'], MICROCODE)
        self.assertIsNone(table.program(0x01, False))

    def test_an_encrypted_or_foreign_file_is_passed_over(self):
        with self.assertRaises(programs.ProgramError):
            executable.ExecutablePrograms(b'SCE\0' + bytes(0x100))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'A.elf').write_bytes(b'nothing')
            self.assertIsNone(executable.find(Path(tmp)))
            (Path(tmp) / 'EBOOT.elf').write_bytes(build_elf())
            self.assertIsNotNone(executable.find(Path(tmp)))


class InputTests(unittest.TestCase):
    def constants(self, **row):
        from nwo.games.luna.ighw import Ighw
        return material.shader_constants(Ighw(record(**row)), 0)

    def receipt(self, kind='moby', **row):
        table = executable.ExecutablePrograms(build_elf())
        translated = programs.translate(table.program(12, row.get('mode', 0) != 0))
        return luna_tod.receipt(translated, self.constants(**row), {0: dict(biased=False, gamma=[False] * 3)}, kind)

    def test_constants(self):
        values = self.constants(flags=0x0A)
        self.assertEqual((values['two_sided'], values['default_mask'], values['detail_tiling']), (True, True, 4.0))
        self.assertEqual(values['groups'][2], [5.0, 6.0, 7.0, 8.0])
        self.assertEqual(values['groups'][3][0], 0.0)       # not a number
        self.assertFalse(luna_tod.default_mask(values))     # a reflective material keeps its mask map
        self.assertTrue(luna_tod.default_mask(self.constants(features=0x08, flags=0x08)))

    def test_a_program_returns_display_values(self):
        source = luna_glsl.fragment_source(self.receipt())['source']
        self.assertIn('todDecode(o.rgb)', source)
        self.assertEqual(source.count('void lunaSetup() {'), 1)
        self.assertIsNone(luna_glsl.forward_rule(self.receipt()))
        self.assertEqual(luna_glsl.forward_rule(self.receipt(mode=6))['blend'], 'blended')
        self.assertIn('discard;', luna_glsl.fragment_source(self.receipt(mode=4))['source'])

    def test_a_soft_edge_is_drawn_solid_then_blended(self):
        soft, cutout = luna_glsl.forward_rule(self.receipt(mode=5)), luna_glsl.forward_rule(self.receipt(mode=4))
        self.assertEqual((soft['blend'], soft['solid_first'], cutout), ('blended', True, None))
        self.assertFalse(luna_glsl.forward_rule(self.receipt(mode=6))['solid_first'])

    def test_a_tie_reads_its_baked_vertex_light(self):
        import numpy as np
        from nwo.games.luna import tie
        light = tie.vertex_light(np.array([(16511,), (-16511,), (0,)], [('attr', '<i2')]))
        self.assertEqual(light[0].tolist(), light[1].tolist())      # the sign is not part of it
        self.assertAlmostEqual(float(light[0, 0]) * 2, 1.0077515, 6)
        self.assertAlmostEqual(float(light[0, 1]), 127 / 128, 6)
        self.assertEqual(light[2, :2].tolist(), [0.0, 0.0])
        row = self.receipt(kind='tie')
        self.assertTrue(row['vertex_light'])
        self.assertIn(luna_tod.LIGHT_VARYING + '.x * 2.0', luna_glsl.fragment_source(row)['source'])
        self.assertIn(luna_tod.LIGHT_VARYING + ' = aRcraColour', luna_tod.vertex_source())
        self.assertFalse(luna_tod.default_mask(self.constants(features=0x08, flags=0x08), 'tie'))


@unittest.skipUnless(GAME_FOLDER and any(Path(GAME_FOLDER).glob('USRDIR/*.elf')), 'no decrypted Tools of Destruction')
class RealExecutableTests(unittest.TestCase):
    def test_ratchet_and_a_tie_draw_with_the_games_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _game, source = games.open_source(GAME_FOLDER, Path(tmp) / 'out', None)
            try:
                translations = {}
                decoded, _ = RCF_TOD.decode_model(source, source.resolve('mobys/HERO_Ratchet')[0], 'mobys/HERO_Ratchet', True)
                entries = RCF_TOD.material_textures(source, decoded['materials'], {}, translations, hd=False)
                rules = RCF_TOD.material_rules(source, decoded['materials'], translations)
                path = next(e['path'] for e in source.entries.values() if e['path'].startswith('ties/'))
                tie, _ = RCF_TOD.decode_model(source, source.resolve(path)[0], path, True)
                scenery = RCF_TOD.material_textures(source, tie['materials'], {}, {}, hd=False)
            finally:
                source.close()
        self.assertTrue(all(e['native_translation']['profile'] == 'tod' for e in entries.values()))
        self.assertEqual({r['rule_kind'] for r in rules.values()}, {'ps3 program'})
        normals = [e['native_translation']['layouts'][1] for e in entries.values() if 1 in e['native_translation']['layouts']]
        self.assertTrue(normals and all(n['biased'] for n in normals))
        self.assertTrue(scenery and all(e['native_translation']['vertex_light'] for e in scenery.values()))


if __name__ == '__main__':
    unittest.main()
