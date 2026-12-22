"""The fragment programs PS3 materials carry (nwo.games.luna.programs) and their viewer program (nwo.viewer.luna_glsl).

The real-game test reads RCF_A4O_GAME (All 4 One's NPUA80695 title folder) and skips without it."""
import os
import struct
import tempfile
import unittest
from pathlib import Path

from nwo import games
from nwo.games import RCF_A4O
from nwo.games.luna import programs
from nwo.games.luna.ighw import Ighw
from nwo.viewer import luna_glsl, rcra_glsl
from tests.test_luna_formats import build_ighw

A4O_FOLDER = os.environ.get('RCF_A4O_GAME', '')
IDENTITY = 0xE4 << 9
ALWAYS = 7 << 18 | 0xE4 << 21     # condition: any flag, identity swizzle


def words(*values):
    return b''.join(struct.pack('>I', (v >> 16) | ((v & 0xFFFF) << 16)) for v in values)


def instruction(opcode, *sources, unit=0, attribute=0, mask=15, end=False):
    """An instruction that writes h0."""
    w = [int(end) | 1 << 7 | mask << 9 | attribute << 13 | unit << 17 | opcode << 24, ALWAYS, 0, 0]
    for k, source in enumerate(sources):
        w[1 + k] |= source | IDENTITY
    return words(*w)


H0, INPUT, CONSTANT = 1 << 8, 1, 2
# TEX h0, TEX0, unit 0;  MUL h0, h0, <constant slot 2>
MICROCODE = instruction(0x17, INPUT, attribute=4) + instruction(0x02, H0, CONSTANT, end=True) + words(*struct.unpack('>4I', struct.pack('>4f', 0.5, 1, 2, 0)))


def wrapper(microcode, groups):
    lists, offsets = b'', []
    for slots in groups:
        offsets.append(0x18 + 4 * len(groups) + len(lists))
        lists += struct.pack(f'>{1 + len(slots)}H', len(slots), *slots)
    start = -(-(0x18 + 4 * len(groups) + len(lists)) // 16) * 16
    head = struct.pack('>6I', len(microcode), 0, 0, 0, start, len(groups)) + struct.pack(f'>{len(groups)}I', *offsets)
    return (head + lists).ljust(start, b'\0') + microcode


def constants(mode=0, **changes):
    return dict(dict(early=False, mode=mode, two_sided=False, features=0, tint=[1.0] * 3, normal_strength=1.0,
                     reflection_strength=1.0, detail_gain=0.0, filter=0, reflection_tint=[0.0] * 4, rim=[0.0, 0.0],
                     reflection_bias=0.0, fresnel_gain=0.0, parallax=[0.0, 0.0], detail_tiling=1.0), **changes)


class TranslatorTests(unittest.TestCase):
    def test_a_program_reads_its_texture_and_inline_constant(self):
        result = programs.translate(programs.parse_program(wrapper(MICROCODE, [])))
        self.assertEqual((result['units'], result['inputs'], result['groups'], result['instructions']), ([0], ['TEX0'], [], 2))
        self.assertIn('rsxTex0(TEX0)', result['body'])
        self.assertIn('h0 * vec4(0.5, 1.0, 2.0, 0.0)', result['body'])
        self.assertIn('return h0;', result['body'])

    def test_a_patched_constant_reads_its_group(self):
        result = programs.translate(programs.parse_program(wrapper(MICROCODE, [[], [2]])))
        self.assertEqual(result['groups'], [1])
        self.assertIn('h0 * G1', result['body'])

    def test_bad_programs_are_refused(self):
        for data in (b'', wrapper(MICROCODE, [[9]]), wrapper(MICROCODE, [])[:-16]):
            with self.assertRaises(programs.ProgramError):
                programs.parse_program(data)
        with self.assertRaises(programs.ProgramError):
            programs.translate(programs.parse_program(wrapper(instruction(0x3F, H0, end=True), [])))
        with self.assertRaises(programs.ProgramError):     # no end instruction
            programs.translate(programs.parse_program(wrapper(instruction(0x01, H0), [])))

    def test_the_probe_lit_program_of_a_bundle(self):
        rows = [wrapper(instruction(0x01, H0, end=True), []), wrapper(MICROCODE, []), b'x', b'y']

        def payload(rows):
            table = b''.join(struct.pack('>QII', k, len(r), sum(map(len, rows[:k]))) for k, r in enumerate(rows))
            data = b''.join(rows)
            return Ighw(build_ighw({0x33001: (data, 1, len(data)), 0x33002: (table, 1, len(table)),
                                    0x33003: (b'\1\x0b\x13', 1, 3)}))
        self.assertEqual(programs.probe_program(payload(rows))['microcode'], MICROCODE)          # four: the second
        self.assertEqual(programs.probe_program(payload(rows[1:]))['microcode'], MICROCODE)      # three: the first
        self.assertEqual(programs.selectors(payload(rows)), [(0x0B, 19)])
        self.assertIsNone(programs.probe_program(Ighw(build_ighw({0x5000: (bytes(0x80), 1, 0x80)}))))


class ObjectVectorTests(unittest.TestCase):
    ONES, FADED = (1.0,) * 4, (0.0, 0.0, 0.0, 1.0)

    def vector(self, *lines):
        return luna_glsl.object_vector('\n'.join(lines))

    def test_an_amount_that_shows_the_material_is_one(self):
        self.assertEqual(self.vector('vec4 t0 = r2 * G19.xxxx + r1;', 'h0.xyz = t0.xyz;'), self.ONES)
        self.assertEqual(self.vector('vec4 t0 = r0;', 'h0.x = t0.x;'), self.ONES)

    def test_an_amount_that_takes_it_away_is_zero(self):
        for text in ('r2.xxxx + (-G19.xxxx)', '(-h0) * G19.xxxx + h0', 'r2 * (-G19.xxxx) + r2', 'vec4(lessThan(h6, G19.xxxx))'):
            self.assertEqual(self.vector(f'vec4 t0 = {text};', 'h1.w = t0.w;'), self.FADED, text)
        self.assertEqual(self.vector('vec4 t0 = G19.xxxx;', 'r4.w = t0.w;', 'vec4 t1 = (-r4) + vec4(0.0, 0.0, 0.0, 1.0);',
                                     'r3.w = t1.w;'), self.FADED)

    def test_a_colour_and_a_double_negation_stay_ones(self):
        self.assertEqual(self.vector('vec4 t0 = r2 + (-G19.yyyy);', 'h0.x = t0.x;'), self.ONES)
        self.assertEqual(self.vector('vec4 t0 = h0.wwww * (-G19.xxxx) + G19.xxxx;', 'h0.x = t0.x;'), self.ONES)
        self.assertEqual(self.vector('vec4 t0 = (-G19.xxxx) + vec4(1.0, 0.0, 0.0, 0.0).xxxx;', 'r1.z = t0.z;',
                                     'vec4 t1 = r1.zzzz * (-r4);', 'r3.w = t1.w;'), self.ONES)


class ReceiptTests(unittest.TestCase):
    def receipt(self, mode, **changes):
        translated = programs.translate(programs.parse_program(wrapper(MICROCODE, [])))
        return luna_glsl.receipt(translated, constants(mode, **changes), {0: dict(biased=False, gamma=[True, False, False])})

    def test_blend_modes_and_forward_rules(self):
        self.assertIsNone(luna_glsl.forward_rule(self.receipt(0)))
        additive = luna_glsl.forward_rule(self.receipt(2, two_sided=True))
        self.assertEqual((additive['blend'], additive['covers'], additive['two_sided']), ('additive', True, True))
        blended = self.receipt(6)
        self.assertEqual((luna_glsl.forward_rule(blended)['blend'], rcra_glsl.plain_lerp(blended)), ('blended', True))
        self.assertFalse(rcra_glsl.plain_lerp(self.receipt(2)))

    def test_the_fragment_source(self):
        surface = luna_glsl.fragment_source(self.receipt(4))
        self.assertEqual(surface['samplers'], ['uNativeTex0'])
        self.assertIn('discard;', surface['source'])
        self.assertIn('t.r = lunaGamma(t.r);', surface['source'])
        self.assertNotIn('t.g = lunaGamma(t.g);', surface['source'])
        self.assertEqual(surface['source'].count('void main() {'), 1)


@unittest.skipUnless(A4O_FOLDER, 'RCF_A4O_GAME is not set')
class RealProgramTests(unittest.TestCase):
    def test_a_force_field_draws_with_its_own_additive_program(self):
        with tempfile.TemporaryDirectory() as tmp:
            _game, source = games.open_source(A4O_FOLDER, Path(tmp) / 'out', None)
            try:
                path = next(e['path'] for e in source.entries.values() if e['path'].endswith('/test_arena_forcefield'))
                decoded, _ = RCF_A4O.decode_model(source, source.resolve(path)[0], path, True)
                translations = {}
                entries = RCF_A4O.material_textures(source, decoded['materials'], {}, translations, hd=False)
                rules = RCF_A4O.material_rules(source, decoded['materials'], translations)
            finally:
                source.close()
        self.assertTrue(all(e['native_translation']['kind'] == 'luna' and e['native_textures'] for e in entries.values()))
        self.assertEqual({e['forward']['blend'] for e in entries.values()}, {'additive'})
        self.assertEqual({r['rule_kind'] for r in rules.values()}, {'ps3 program'})
        self.assertTrue(all(luna_glsl.object_vector(e['native_translation']['program']['body'])[0] == 0.0
                            for e in entries.values()))


if __name__ == '__main__':
    unittest.main()
