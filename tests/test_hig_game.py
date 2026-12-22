"""The High Impact Games titles: the formats on built data, detection through the game seam, and reads of the real discs.

The real-disc tests read RACSM_PS2_ISO, RACSM_PSP_ISO, SAC_PSP_ISO and SAC_PS2_ISO (disc images of Size Matters and Secret Agent Clank)
and skip without them. ``python -m nwo.games.hig.inspect`` checks a whole disc.
"""
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

from nwo import games
from nwo.games.hig import disc, gde, gim, hooks, source, wad
from nwo.games.hig.san_source import open_disc
from tests.test_ps2_game import build_iso

ISOS = {name: os.environ.get(name, '') for name in ('RACSM_PS2_ISO', 'RACSM_PSP_ISO', 'SAC_PSP_ISO', 'SAC_PS2_ISO')}
HEROES = {'RACSM_PS2_ISO': ('characters/Luna/LunaMaster', games.SM_PS2), 'RACSM_PSP_ISO': ('characters/Luna/LunaMaster', games.SM_PSP),
          'SAC_PSP_ISO': ('characters/CLANK/CLANKMASTER', games.SAC_PSP), 'SAC_PS2_ISO': ('characters/Clank', games.SAC_PS2)}


def literals(data):
    """``data`` as one stored run of the games' compression."""
    return b'\0' + struct.pack('<H', len(data)) + data


def build_wad(assets, version=6):
    """A WAD of [(name, type, bytes or the number of the asset it stands for)] in one list."""
    count, body, places = wad.HEADS[version], bytearray(4 * wad.HASHES), []
    for name, kind, data in assets:
        places.append(wad.HEADER + len(body))
        record = bytearray(wad.HEADER)
        payload = b'' if isinstance(data, int) else data
        struct.pack_into('<I', record, 0, wad.signature(wad.below_art(name)))
        record[4:4 + len(name)] = name.encode()
        struct.pack_into('<2I', record, 0x64, kind, len(payload))
        if isinstance(data, int):
            struct.pack_into('<I', record, 0x84, places[data] - wad.ALIAS_BASE)
        body += record + payload
    for here, following in zip(places, places[1:]):
        struct.pack_into('<I', body, here - wad.HEADER + 0x70, following)
    packed, head = literals(bytes(body)), bytearray(wad.HEADER)
    struct.pack_into(f'<4s{count}I', head, 0, b'HIG!', places[0], *[0] * (count - 1))
    struct.pack_into('<4I', head, 4 * (count + 1), zlib.crc32(bytes(body), 0xFFFFFFFF), version, len(body), len(packed))
    return bytes(head) + packed


def build_gim(pixels=(0x10,), palette=((255, 0, 0, 255), (0, 255, 0, 0))):
    """A picture of 2 x 1 texels, 4 bits each, in one row of 16 bytes."""
    def chunk(kind, body):
        return struct.pack('<2H3I', kind, 0, 16 + len(body), 16, 16) + body

    def image(form, width, height, pitch, data):
        return struct.pack('<2H7H', 48, 0, form, 0, width, height, 4, pitch, 1).ljust(28, b'\0') + struct.pack('<I', 64) + bytes(32) + data
    rows = chunk(5, image(3, 2, 1, 16, b''.join(map(bytes, palette)))) + chunk(4, image(4, 2, 1, 16, bytes(pixels).ljust(16, b'\0')))
    return gim.MAGIC + bytes(4) + chunk(2, chunk(3, rows))


def build_glass():
    """A PSP prop that has nothing but one transparent triangle: a 'tie' with one level of detail."""
    head, at = bytearray(0x3C), 0x3C
    material = bytearray(gde.MATERIAL)
    material[:5] = b'glass'
    struct.pack_into('<2I', material, 0x68, gde.TRANSPARENT, 1)
    mesh = at + len(material)
    struct.pack_into('<9I', head, 0, gde.PSP, gde.TIE, 1, at, 0, 0, 0, mesh, 0)
    row, table = bytearray(0x30), mesh + 0x38
    struct.pack_into('<I2f', row, 0, 0x132, 1e7, 1.0)   # no solid batches: the scale is left at its start value
    struct.pack_into('<2I', row, 0x20, 1, table)
    corners = [(0, 0, 0), (100, 0, 0), (0, 100, 0)]
    vertices = b''.join(struct.pack('<2HH3b3x3f', 2048, 1024, 0xFFFF, 0, 0, 127, *c) for c in corners)
    group = struct.pack('<4f2H3I', 0, 0, 0, 1, 1, 7, 0, table + 32 + len(vertices), table + 32)
    return bytes(head + material) + struct.pack('<2I', 5, 1) + bytes(row) + group + vertices + bytes(16)


def build_psp_iso(path, serial, title):
    """An ISO 9660 image with a PSP_GAME folder that holds a PARAM.SFO."""
    keys, values = b'DISC_ID\0TITLE\0', serial.encode() + b'\0' + title.encode() + b'\0'
    rows = struct.pack('<2H3I', 0, 0x204, len(serial) + 1, 0, 0) + struct.pack('<2H3I', 8, 0x204, len(title) + 1, 0, len(serial) + 1)
    sfo = b'\0PSF' + struct.pack('<4I', 0x101, 52, 52 + len(keys), 2) + rows + keys + values

    def record(name, sector, size, folder):
        row = bytearray(33 + len(name) + (len(name) + 1) % 2)
        row[0], row[25], row[32] = len(row), 2 if folder else 0, len(name)
        struct.pack_into('<I', row, 2, sector)
        struct.pack_into('<I', row, 10, size)
        row[33:33 + len(name)] = name
        return bytes(row)
    volume = bytearray(2048)
    volume[:6] = b'\x01CD001'
    struct.pack_into('<I', volume, 158, 17)
    struct.pack_into('<I', volume, 166, 2048)
    sectors = [bytes(volume), record(b'\0', 17, 2048, True) + record(b'PSP_GAME', 18, 2048, True),
               record(b'PARAM.SFO;1', 19, len(sfo), False), sfo]
    path.write_bytes(bytes(16 * 2048) + b''.join(s.ljust(2048, b'\0') for s in sectors))


class WadTests(unittest.TestCase):
    def test_matches_of_every_size(self):
        self.assertEqual(wad.unpack(b'\x01abcd'[:1] + b'abc' + bytes([3, 3]), 7), b'abcabca')      # short, no literals after it
        self.assertEqual(wad.unpack(b'\x01abc' + bytes([1, 3]) + b'z', 8), b'abcabcaz')             # with one literal
        self.assertEqual(wad.unpack(b'\x01abc' + bytes([0xC0 | 2, 3, 1]), 9), b'abccccccc')         # medium
        self.assertEqual(wad.unpack(b'\x01abc' + bytes([0xE0, 12, 3, 1]), 33), b'abc' + b'c' * 30)  # long

    def test_bad_streams_raise(self):
        for data, size in ((b'\x01abc' + bytes([3, 9]), 7), (b'\x01ab', 3), (b'\x01abc', 4)):
            with self.assertRaises(ValueError):
                wad.unpack(data, size)

    def test_the_hash_ignores_case_and_doubled_separators(self):
        self.assertEqual(wad.signature('Characters\\\\Luna/a.gim'), wad.signature('CHARACTERS\\LUNA\\A.GIM'))

    def test_an_alias_reads_the_asset_it_stands_for(self):
        for version, alias in wad.ALIASES.items():
            data = build_wad([('C:\\ART\\X\\a.gim', 8, b'pixels'), ('C:\\ART\\Y\\a.gim', alias, 0)], version)
            found = wad.Wad(data)
            self.assertEqual([found.bytes(a) for a in found.assets], [b'pixels', b'pixels'])
            self.assertEqual(found.assets[1].signature, wad.signature('Y\\a.gim'))

    def test_a_damaged_wad_raises(self):
        data = bytearray(build_wad([('C:\\ART\\X\\a.gim', 8, b'pixels')]))
        data[-1] ^= 1
        with self.assertRaisesRegex(ValueError, 'checksum'):
            wad.Wad(bytes(data))


class PictureTests(unittest.TestCase):
    def test_four_bit_indices_read_the_low_half_first(self):
        self.assertEqual(gim.read(build_gim()).rgba().tolist(), [[[255, 0, 0, 255], [0, 255, 0, 0]]])

    def test_a_cut_picture_raises(self):
        with self.assertRaises(ValueError):
            gim.read(build_gim()[:-20])


class ModelTests(unittest.TestCase):
    def test_transparent_triangles_are_drawn(self):
        (part,), head = gde.parts(build_glass())
        np.testing.assert_allclose(part['positions'], [(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        np.testing.assert_allclose(part['uvs'][0], (1.0, 0.5))
        self.assertEqual(part['faces'][0].tolist(), [[0, 1, 2]])
        self.assertTrue(head['materials'][0]['flags'] & gde.TRANSPARENT)

    def test_missing_normals_come_from_the_triangles(self):
        mesh = gde._Mesh()
        mesh.add(0, np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0)], float), np.zeros((3, 3)), np.zeros((3, 2)), kind=3)
        part = mesh.part('lod_0', 'body')
        self.assertTrue(part['derived_normals'])
        np.testing.assert_allclose(part['normals'], [(0, 0, 1)] * 3)

    def test_detail_levels_leave_out_repeats_and_placeholder_boxes(self):
        def part(triangles, vertices, shift=0.0):
            return dict(positions=np.arange(vertices * 3, dtype=float).reshape(-1, 3) + shift,
                        faces={0: np.zeros((triangles, 3), int)})
        found = gde._detail_levels([part(12, 24), part(60, 90), part(200, 300), part(60, 90)])
        self.assertEqual([(p['name'], p['role'], len(p['faces'][0])) for p in found], [('lod_0', 'body', 200), ('lod_1', 'low', 60)])
        self.assertEqual(len(gde._detail_levels([part(12, 24)])), 1)   # a model that is a box

    def test_only_blended_materials_are_drawn_solid(self):
        from nwo.games.ps2.hooks import cut_out
        glass = dict(pixels=bytes([0, 0, 0, 20]) * 99 + bytes([255] * 4))
        self.assertTrue(cut_out(glass, False, 0.0))
        self.assertFalse(cut_out(glass, True, 0.0))
        self.assertFalse(cut_out(dict(pixels=bytes([0, 0, 0, 20]) * 9), False, 0.0))   # nothing solid would be left
        self.assertFalse(cut_out(glass))   # the PS2 games' own rule

    def test_header_effects(self):
        """The sorted triangles belong to test 18, except on skins, and only the PSP reads the sphere map."""
        def material(version, kind, test):
            data = bytearray(0x200)
            struct.pack_into('<9I', data, 0, version, kind, 1, 0x40, 0, 0x138, 0, 0x138, 0)
            struct.pack_into('<4B', data, 0x40 + 0xA4, 1, test, 200, 0x10)
            return gde.header(bytes(data))['materials'][0]
        self.assertEqual([material(gde.PSP, kind, test)['sorted'] for kind, test in ((gde.TIE, 18), (gde.SKIN, 18), (gde.LEVEL, 18), (gde.TIE, 2))],
                         [True, False, True, False])
        self.assertEqual([material(version, gde.TIE, 0)['sphere'] for version in (gde.PSP, gde.PS2)], [200, 0])

    def test_effects_of_a_material(self):
        def picture(*alphas):
            return dict(pixels=b''.join(bytes([9, 9, 9, a]) for a in alphas))

        def info(**values):
            return dict(dict(blend=0, test=0, flags=0, sphere=0, sorted=0, psp=False), **values)
        solid, cut, soft = picture(255, 255), picture(255, 0), picture(255, 90)
        self.assertFalse(hooks.effect(info(test=9), solid)['soft'])   # marked as blended, but nothing shows through
        self.assertTrue(hooks.effect(info(test=9), solid, 0.5)['soft'])
        self.assertTrue(hooks.effect(info(blend=1), solid)['soft'])
        self.assertEqual([hooks.effect(info(test=t, sorted=s), soft)['stage'] for t, s in ((0, 0), (1, 0), (9, 0), (18, 1))], [1, 1, 2, 3])
        for texture, values, expected in ((cut, {}, True), (soft, {}, False), (cut, dict(test=2), False), (cut, dict(blend=1), False),
                                          (soft, dict(test=1), False), (soft, dict(test=1, psp=True), True)):
            self.assertEqual(hooks.is_cut_out(hooks.effect(info(**values), texture), texture), expected, values)

    def test_the_effect_shaders_fit_the_shared_ones(self):
        """They are the shared shaders with lines put in, so a change there must not lose them."""
        from nwo.viewer import hig_effects
        vertex, fragment = hig_effects.model_sources()
        self.assertIn('vEffectColour =', vertex)
        self.assertIn('materialOutput(color.rgb)', fragment)
        self.assertIn('* (normal.x * aInst0.xyz', hig_effects.level_vertex())   # the moved normal, not the stored one
        self.assertIn('vec3 fogged(', hig_effects.level_fragment())
        self.assertIn('gl_FragDepth', hig_effects.quad_fragment('show'))

    def test_the_ps2_glow_in_whole_numbers(self):
        from nwo.viewer.hig_effects import ps2_copy, ps2_frame_alpha
        self.assertEqual([hex(ps2_frame_alpha(*pair)) for pair in ((255, 128), (254, 128), (255, 25), (162, 127), (0, 128), (255, 1))],
                         ['0xfe', '0xfe', '0x98', '0xcf', '0x80', '0x80'])
        self.assertEqual([ps2_copy(100, alpha) for alpha in (0x7F, 0x80, 0x81, 0x82, 0x98, 0xFE)], [0, 0, 0, 99, 116, 194])
        self.assertEqual(ps2_copy(200, 0xFE), 255)

    def test_one_blend_state_serves_every_level(self):
        from types import SimpleNamespace
        from nwo.viewer import hig_effects
        calls = []
        view = SimpleNamespace(GL_ONE=1, GL_SRC_ALPHA=0x302, GL_ONE_MINUS_SRC_ALPHA=0x303,
                               _glow_fns=dict(glBlendEquation=calls.append, glBlendFuncSeparate=lambda *a: calls.append(a[:2])))
        for blend, straight in ((0, False), (1, False), (2, False), (0, True), (1, True), (2, True)):
            hig_effects.set_blend(view, blend, straight=straight)
        self.assertEqual(calls[1::2], [(1, 0x303), (1, 0x303), (1, 1), (0x302, 0x303), (0x302, 1), (0x302, 1)])
        self.assertEqual([c == hig_effects.GL_FUNC_REVERSE_SUBTRACT for c in calls[::2]], [False, False, True] * 2)

    def test_far_triangles_come_first(self):
        from nwo.viewer import hig_effects
        self.assertEqual(hig_effects.far_first(np.array([(0, 0, 1.0), (0, 0, 5), (0, 0, 3)]), np.array([0, 0, 1.0, 0])).tolist(), [1, 2, 0])

    def test_exported_vertex_colours(self):
        from nwo.export.models import effect_colours
        part = dict(material=3, arrays=dict(vertex_colour=np.array([(1.0, 0.5, 2.0, 0.25)])))
        self.assertIsNone(effect_colours(part, {3: dict(vertex_colours=False)}))
        np.testing.assert_allclose(effect_colours(part, {3: dict(vertex_colours=True)}), [(1, 0.5 ** 2.2, 1, 0.25)], rtol=1e-5)
        part['arrays']['vertex_colour'] = np.ones((1, 4))
        self.assertIsNone(effect_colours(part, {3: dict(vertex_colours=True)}))

    def test_vertex_layouts(self):
        layout, weights = gde.psp_layout(0x132)
        self.assertEqual((layout.itemsize, layout.fields['position'][1], weights), (16, 10, 0))
        with self.assertRaises(ValueError):
            gde.psp_layout(0x132 | 1 << 11)

    def test_other_files_raise(self):
        for data in (b'', b'\0' * 0x80, build_glass()[:0x150]):
            with self.assertRaises(ValueError):
                gde.parts(data)


class IndexTests(unittest.TestCase):
    @staticmethod
    def scan(file, name, signature, digest):
        texture = dict(path=source.texture_path(name), reference=(file, 0), signature=signature, digest=digest, width=8, height=8)
        model = dict(path='characters/X/X', reference=(file, 1), digest='same', kind='tie', joints=0, drawn=True, skeleton=None,
                     signatures=[signature], materials=[])
        return dict(file=file, textures=[texture], models=[model], clips=[], errors=[])

    def test_names(self):
        self.assertEqual(source.clean('C:\\HIG\\ART\\CHARACTERS\\Luna\\DATA\\LunaMaster.mb.psp.gd'), 'characters/Luna/LunaMaster')
        self.assertEqual(source.texture_path('C:\\HIG\\ART\\LEVELS\\l01\\data\\textures\\Sky.gim'), 'textures/levels/l01/Sky')

    def test_a_model_reads_the_texture_of_its_own_file(self):
        name = 'C:\\ART\\LEVELS\\a\\TEXTURES\\t.gim'
        index = source.build_index([self.scan('WAD/01.WAD', name, 5, 'one'), self.scan('WAD/02.WAD', name, 5, 'two'),
                                    self.scan('WAD/03.WAD', name, 5, 'one')])
        self.assertEqual([t['path'] for t in index['textures']], ['textures/levels/a/t', 'textures/levels/a/t@02'])
        self.assertEqual({m['path']: (m['textures'], len(m['references'])) for m in index['models']},
                         {'characters/X/X': (['textures/levels/a/t'], 2), 'characters/X/X@02': (['textures/levels/a/t@02'], 1)})


class SeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_the_disc_picks_the_game(self):
        build_iso(self.root / 'ps2.iso', 'SCUS_976.15')
        self.assertIs(games.detect(self.root), games.SM_PS2)
        build_iso(self.root / 'sac.iso', 'SCUS_976.23')
        self.assertIs(games.detect(self.root / 'sac.iso'), games.SAC_PS2)
        for name, serial, title, game in (('a.iso', 'UCUS98633', 'Ratchet & Clank', games.SM_PSP),
                                          ('b.iso', 'UCJP00083', 'RATCHETANDCLANK5', games.SM_PSP),
                                          ('c.iso', 'UCUS98697', 'Secret Agent Clank', games.SAC_PSP)):
            build_psp_iso(self.root / name, serial, title)
            self.assertIs(games.detect(self.root / name), game)
        build_psp_iso(self.root / 'd.iso', 'ULUS00001', 'Another game')
        self.assertIsNone(disc.identify_path(self.root / 'd.iso'))

    def test_a_folder_of_both_kinds_of_disc_asks_for_one(self):
        build_iso(self.root / 'one.iso', 'SCUS_971.99')
        build_iso(self.root / 'five.iso', 'SCUS_976.15')
        with self.assertRaisesRegex(ValueError, 'more than one disc image'):
            games.detect(self.root)
        self.assertIs(games.detect(self.root / 'one.iso'), games.RAC1)
        self.assertIs(games.detect(self.root / 'five.iso'), games.SM_PS2)

    def test_records(self):
        for game in (games.SM_PS2, games.SM_PSP, games.SAC_PSP, games.SAC_PS2):
            self.assertEqual(game.capabilities, {'models', 'textures', 'animation', 'export', 'levels'})
            self.assertIn('Preview', game.material_rules(None, [dict(path='m')])['m']['native_limitations'][0])


class DiscTests(unittest.TestCase):
    def test_a_character_of_each_disc(self):
        if not any(ISOS.values()):
            self.skipTest('no disc image')
        for name, image in ISOS.items():
            if not image:
                continue
            path, game = HEROES[name]
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.assertIs(games.detect(image), game)
                opened = open_disc(image, folder)
                try:
                    self.assertEqual(opened.index['errors'], [])
                    key, = opened.resolve(path)
                    decoded, _data = game.decode_model(opened, key, path, True)
                    positions = np.concatenate([m['positions'] for m in decoded['meshes']])
                    self.assertTrue(0.5 < np.ptp(positions[:, 1]) < 2)   # metres
                    rig = game.animation_library(opened, b'', path, clips=False)
                    heights = [np.linalg.inv(m)[1, 3] for m in rig.inverse]
                    self.assertTrue(0.5 < max(heights) / positions[:, 1].max() < 1.3)   # the bones fit the mesh
                    self.assertTrue(all(game.model_texture_list(opened, [m]) for m in decoded['materials']))
                    if name.startswith('RACSM'):   # an added, unlit, glowing shell of sorted triangles
                        shield = 'characters/MedicBotShield/MedicBotShieldMaster'
                        materials = game.decode_model(opened, opened.resolve(shield)[0], shield, True)[0]['materials']
                        found, = (e['hig_effect'] for e in game.material_textures(opened, materials, {}, None).values())
                        self.assertEqual([found[k] for k in ('blend', 'stage', 'sorted', 'glow', 'unlit', 'psp')],
                                         [1, 3, True, True, True, name == 'RACSM_PSP_ISO'])
                        maps = game.material_maps(opened, materials[0], {})
                        self.assertEqual((maps['alpha_mode'], maps['extras']['nwo_blend']), ('BLEND', 'additive'))
                finally:
                    opened.close()


if __name__ == '__main__':
    unittest.main()
