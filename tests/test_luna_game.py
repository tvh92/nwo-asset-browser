"""The PS3 games through the game seam: detection, the output guard, the records, and real-game reads.

The real-game tests read RCF_TOD_GAME (Tools of Destruction's NPUA80965 title folder of an RPCS3 install, or a disc
copy's PS3_GAME), RCF_QFB_GAME (Quest for Booty's NPUA80145) RCF_ACIT_GAME (A Crack in Time's NPUA80966),
RCF_A4O_GAME (All 4 One's NPUA80695) and RCF_ITN_GAME (Into the Nexus's NPUA80908), and skip without them.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nwo import games
from nwo.games import RCF_A4O, RCF_ACIT, RCF_FFA, RCF_ITN, RCF_QFB, RCF_TOD
from nwo.games.base import is_installed_game
from tests.test_luna_formats import build_sfo

GAME_FOLDER = os.environ.get('RCF_TOD_GAME', '')
QFB_FOLDER = os.environ.get('RCF_QFB_GAME', '')
ACIT_FOLDER = os.environ.get('RCF_ACIT_GAME', '')
A4O_FOLDER = os.environ.get('RCF_A4O_GAME', '')
ITN_FOLDER = os.environ.get('RCF_ITN_GAME', '')


def _ps3_title(root, title, title_id):
    folder = root / 'dev_hdd0' / 'game' / title_id
    (folder / 'USRDIR' / 'packed' / 'levels' / 'cobalia').mkdir(parents=True)
    (folder / 'USRDIR' / 'packed' / 'levels' / 'cobalia' / 'level_cached.psarc').write_bytes(b'')
    (folder / 'PARAM.SFO').write_bytes(build_sfo({'TITLE': title, 'TITLE_ID': title_id}))
    return folder


class SeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_tools_of_destruction_title_folder_and_usrdir(self):
        folder = _ps3_title(self.root, 'Ratchet and Clank Future: Tools of Destruction', 'NPUA80965')
        self.assertIs(games.detect(folder), RCF_TOD)
        self.assertIs(games.detect(folder / 'USRDIR'), RCF_TOD)

    def test_quest_for_booty_is_its_own_game(self):
        folder = _ps3_title(self.root, 'Ratchet & Clank Future: Quest for Booty', 'NPUA80145')
        self.assertIs(games.detect(folder), RCF_QFB)
        self.assertFalse(RCF_TOD.detect(folder))

    def test_a_crack_in_time_is_its_own_game(self):
        folder = _ps3_title(self.root, 'Ratchet & Clank Future: A Crack In Time', 'NPUA80966')
        self.assertIs(games.detect(folder), RCF_ACIT)

    def test_all_4_one_is_its_own_game(self):
        for title_id in ('NPUA80695', 'NPEA00356'):
            folder = _ps3_title(self.root / title_id, 'Ratchet & Clank: All 4 One (Digital)', title_id)
            self.assertIs(games.detect(folder), RCF_A4O)

    def test_into_the_nexus_is_its_own_game(self):
        folder = _ps3_title(self.root, 'Ratchet & Clank: Into the Nexus', 'NPUA80908')
        self.assertIs(games.detect(folder), RCF_ITN)

    def test_full_frontal_assault_is_its_own_game(self):
        folder = _ps3_title(self.root, 'Ratchet & Clank: Full Frontal Assault Trial', 'NPUA80642')
        self.assertFalse(RCF_TOD.detect(folder))
        self.assertIs(games.detect(folder), RCF_FFA)

    def test_default_bangles_come_first_only_when_they_leave_some_out(self):
        from nwo.games.luna.geometry import looks
        from nwo.games.luna.moby import default_bangles
        by_bangle = {0: [0, 1], 1: [2], 3: [3, 4]}
        self.assertEqual(default_bangles(dict(bangle_mask=0b1001), by_bangle), [0, 1, 3, 4])
        self.assertIsNone(default_bangles(dict(bangle_mask=0b1011), by_bangle))   # every bangle with meshes
        self.assertIsNone(default_bangles(dict(bangle_mask=0b0100), by_bangle))   # only a bangle without meshes
        self.assertIsNone(default_bangles({}, by_bangle))
        rows = looks([(f'bangle {b}', m) for b, m in by_bangle.items()], 5, 'bangle', default=[0, 1, 3, 4])
        self.assertEqual([(r['index'], r['name']) for r in rows[:3]],
                         [(0, 'default bangles'), (1, 'all bangles'), (2, 'bangle 0')])

    def test_partial_blend_slerps_by_joint_weight(self):
        from nwo.games.luna.hooks import blend_rows
        half = np.sqrt(0.5)
        base = [dict(hash='a', rotation_xyzw=[0, 0, 0, 1], translation=[0, 0, 0], scale=[1, 1, 1])] * 3
        over = [dict(hash='b', rotation_xyzw=[0, 0, half, half], translation=[2, 0, 0], scale=[3, 3, 3])] * 3
        rows = blend_rows(base, over, np.array([0.0, 0.5, 1.0]))
        self.assertEqual((rows[0]['rotation_xyzw'], rows[0]['hash']), ([0, 0, 0, 1], 'b'))
        self.assertEqual(rows[2], over[2])
        np.testing.assert_allclose(rows[1]['rotation_xyzw'], [0, 0, np.sin(np.pi / 8), np.cos(np.pi / 8)], atol=1e-12)
        self.assertEqual((rows[1]['translation'], rows[1]['scale']), ([1.0, 0.0, 0.0], [2.0, 2.0, 2.0]))

    def test_clip_rates_snap_to_their_fraction(self):
        from fractions import Fraction
        from nwo.games.luna.hooks import clip_rate
        for rate in (Fraction(330, 29), Fraction(270, 13), Fraction(165, 7), Fraction(720, 29), Fraction(12)):
            stored = np.float32(float(rate))
            for value in (stored, np.nextafter(stored, np.float32(1e9)), np.nextafter(stored, np.float32(0))):
                self.assertEqual(Fraction(clip_rate(float(value))).limit_denominator(1000), rate)
        self.assertEqual(clip_rate(0), 30.0)

    def test_output_never_goes_beside_an_emulator_title_folder(self):
        folder = _ps3_title(self.root, 'Ratchet and Clank Future: Tools of Destruction', 'NPUA80965')
        self.assertTrue(is_installed_game(folder))
        self.assertTrue(is_installed_game(folder / 'USRDIR'))
        documents = self.root / 'Docs'
        with patch('nwo.games.base.documents_folder', return_value=documents):
            self.assertEqual(RCF_TOD.default_output(folder),
                             documents / 'NWO Asset Browser' / 'Tools of Destruction Output')
        self.assertFalse(is_installed_game(self.root))

    def test_record(self):
        self.assertEqual(RCF_TOD.capabilities, {'models', 'textures', 'export', 'animation'})
        self.assertTrue(RCF_TOD.has_animation_library())   # each moby's own clip list
        self.assertEqual(RCF_TOD.window_title, 'NWO Asset Browser — Tools of Destruction')
        self.assertIn(RCF_TOD.display_tonemap, ('ACES fit', 'Khronos PBR Neutral'))


@unittest.skipUnless(GAME_FOLDER, 'RCF_TOD_GAME is not set')
class RealGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        from nwo.games.luna.source import LunaSource
        cls.source = LunaSource(GAME_FOLDER, Path(cls.tmp.name) / 'out', cache_dir=Path(cls.tmp.name) / 'index')

    @classmethod
    def tearDownClass(cls):
        cls.source.close()
        cls.tmp.cleanup()

    def test_index_merges_level_copies_and_names_mobys(self):
        source = self.source
        self.assertEqual(len(source.levels), 20)
        self.assertEqual(source.index['errors'], [])
        ratchet = source.model(source.resolve('mobys/HERO_Ratchet')[0])
        self.assertEqual((ratchet['kind'], ratchet['bones']), ('moby', 281))
        self.assertGreaterEqual(len(ratchet['occurrences']), 17)
        paths = [source.entries[k]['path'] for k in source.ids_of_type('model')]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn('mobys/BossCaptainSlag', paths)

    def test_ratchet_decodes_skinned_with_bangle_looks(self):
        key = self.source.resolve('mobys/HERO_Ratchet')[0]
        decoded, _data = RCF_TOD.decode_model(self.source, key, 'mobys/HERO_Ratchet', True)
        self.assertEqual(decoded['joint_count'], 281)
        # Look 0: the record's default mask (+0x70), the plain outfit: bangles 0, 1, 2, 4, 5 and 48 of 49.
        self.assertEqual([look['name'] for look in decoded['looks'][:2]], ['default bangles', 'all bangles'])
        shown = set(decoded['looks'][0]['lods'][0]['meshes'])
        self.assertEqual(sorted({m['bangle'] for m in decoded['meshes'] if m['index'] in shown}), [0, 1, 2, 4, 5, 48])
        self.assertGreater(len(decoded['looks']), 10)
        positions = np.concatenate([m['positions'] for m in decoded['meshes']])
        self.assertTrue(0.0 <= positions[:, 1].min() + 0.1 and positions[:, 1].max() < 2.0)   # Y up, about 1.6 tall
        skinned = [m for m in decoded['meshes'] if m['skinned']]
        self.assertTrue(skinned)
        for mesh in skinned:
            self.assertLess(int(mesh['skin_joint_array'].max()), 281)

    def test_rig_rest_pose_inverts_its_inverse_binds(self):
        from nwo.formats.skeleton import worlds
        key = self.source.resolve('mobys/HERO_Ratchet')[0]
        library = RCF_TOD.animation_library(self.source, self.source.asset_data(key), 'mobys/HERO_Ratchet', clips=False)
        rest = worlds(library.rows)
        self.assertEqual(len(rest), 281)
        error = max(float(np.abs(w @ inv - np.eye(4)).max()) for w, inv in zip(rest, library.inverse))
        self.assertLess(error, 1e-4)

    def test_clips_play_on_the_rig(self):
        library = RCF_TOD.animation_library(self.source, b'', 'mobys/HERO_Ratchet')
        names = [c['name'] for c in library.clips]
        self.assertIn('ratchet_stand_idle', names)
        notes = library.clip_notes()
        self.assertEqual((notes.count('partial'), notes.count('unplayable')), (28, 1))   # one partial marks no joint
        clip, kind, frames = library.clip_frames(names.index('ratchet_forward_run'))
        self.assertEqual((kind, clip['metadata']['sample_rate_fps'], len(frames)), ('absolute skeletal', 30.0, 20))
        pose = library.pose(names.index('ratchet_forward_run'))
        self.assertEqual(len(pose['frames']), 20)
        self.assertFalse(pose['layer'])
        self.assertTrue(all(np.all(np.isfinite(f)) for f in pose['frames']))
        from nwo.viewer.animation import NotPlayable
        with self.assertRaises(NotPlayable):
            library.clip_frames(notes.index('unplayable'))

    def test_partial_clips_replace_their_marked_joints_of_a_base(self):
        library = RCF_TOD.animation_library(self.source, b'', 'mobys/HERO_Ratchet')
        names = [c['name'] for c in library.clips]
        partial, base = names.index('ratchet_weapon_two_handed_fire_p'), names.index('ratchet_stand_idle')
        mask = library._sampled(partial)[1] > 0   # ToD weights are 0 or 1 only
        self.assertEqual(int(mask.sum()), 97)
        self.assertEqual(set(library._sampled(partial)[1].tolist()), {0.0, 1.0})
        clip, kind, alone = library.clip_frames(partial)
        self.assertEqual((kind, clip['layer'], clip.get('base')), ('partial absolute skeletal', True, None))
        rest = library.rows
        unmarked = int(np.flatnonzero(~mask)[0])
        self.assertEqual(alone[0][unmarked]['rotation_xyzw'], rest[unmarked]['rotation_xyzw'])
        clip, kind, over = library.clip_frames(partial, base=base)
        _c, _k, base_frames = library.clip_frames(base)
        self.assertEqual(clip['base'], 'ratchet_stand_idle')
        rates = [library.clips[i]['record']['fps'] for i in (partial, base)]
        under = round(5 / rates[0] * rates[1]) % len(base_frames)   # the base frame at the partial's frame 5
        for j in range(len(rest)):
            self.assertEqual(over[5][j], alone[5][j] if mask[j] else base_frames[under][j])
        pose = library.pose(partial, base=base)
        self.assertEqual((pose['layer'], pose['base'], len(pose['frames'])), (True, 'ratchet_stand_idle', len(alone)))
        from nwo.viewer.animation import NotPlayable
        with self.assertRaises(NotPlayable):   # a partial does not play over another partial
            library.clip_frames(partial, base=partial)

    def test_a_tie_decodes(self):
        path = 'ties/cobalia/tie_005'
        decoded, _data = RCF_TOD.decode_model(self.source, self.source.resolve(path)[0], path, True)
        self.assertEqual(decoded['joint_count'], 0)
        self.assertTrue(all(not m['skinned'] for m in decoded['meshes']))

    def test_textures_of_every_format_and_the_preview(self):
        from nwo.games.luna import texture as texture_mod
        main = self.source.level('cobalia').main
        seen = {}
        for desc in texture_mod.descriptors(main):
            seen.setdefault(desc.format, desc.ordinal)
        self.assertTrue({'DXT1', 'DXT5', 'A8R8G8B8'} <= set(seen))
        for fmt, ordinal in seen.items():
            texture = RCF_TOD.load_texture(self.source, f'textures/cobalia/tex_{ordinal:04d}', hd=True)
            self.assertEqual(len(texture['pixels']) > 0, True, fmt)
        key = self.source.resolve('mobys/BossCaptainSlag')[0]
        decoded, _ = RCF_TOD.decode_model(self.source, key, 'mobys/BossCaptainSlag', True)
        entries = RCF_TOD.material_textures(self.source, decoded['materials'], {}, {}, hd=True)
        albedo = [e['_c'] for e in entries.values() if e['_c'] is not None]
        self.assertTrue(albedo and all(t['srgb'] for t in albedo))
        rules = RCF_TOD.material_rules(self.source, decoded['materials'])
        self.assertTrue(all('albedo and normal map only' in r['native_limitations'][0] for r in rules.values()))


if __name__ == '__main__':
    unittest.main()


class NamingTests(unittest.TestCase):
    def test_debug_names_and_named_paths(self):
        import struct
        from nwo.games.luna import source
        from tests.test_luna_formats import build_ighw
        strings = b'character/hero/ratchet\0object/rock\0mat_a\0x:/q4b/textures/rock_c.tga\0'
        # Record data is placed after the table; strings are addressed from the file start, so build twice.
        def blob(pool_at):
            ref = {s: pool_at + strings.index(s.encode()) for s in ('character/hero/ratchet', 'object/rock', 'mat_a',
                                                                       'x:/q4b/textures/rock_c.tga')}
            mobys = struct.pack('>QII', 1, ref['character/hero/ratchet'], 0)
            ties = struct.pack('>QII', 2, ref['object/rock'], 0)
            mats = struct.pack('>QII4I4I', 3, ref['mat_a'], 0, 0, 0, 0, 0, ref['x:/q4b/textures/rock_c.tga'], 0, 0, 0)
            return build_ighw({0x9480: (mobys, 0x10000001, 0x10), 0x9280: (ties, 0x10000001, 0x10),
                               0x5D00: (mats, 0x10000001, 0x30), 0x1: (strings, 1, len(strings))})
        first = blob(0)
        pool_at = first.index(strings)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'debug.dat'
            path.write_bytes(blob(pool_at))
            names = source.debug_names(path)
        self.assertEqual(names['mobys'], ['character/hero/ratchet'])
        self.assertEqual(names['ties'], ['object/rock'])
        self.assertEqual(names['materials'], [('mat_a', ['x:/q4b/textures/rock_c.tga', '', '', ''])])
        self.assertEqual(source._debug_path('x:/q4b/big game hunter'), 'q4b/big_game_hunter')
        self.assertEqual(source._stem('x:/q4b/textures/rock_c.tga'), 'rock_c')
        for kind, path, expected in (('textures', 'textures/prologue/tex_0046_rock_c', ('prologue', 46)),
                                     ('textures', 'textures/cobalia/tex_0002', ('cobalia', 2)),
                                     ('materials', 'materials/prologue/0012_mat_a', ('prologue', 12))):
            self.assertEqual(source.parse_path(path, kind), expected)
        with self.assertRaises(KeyError):
            source.parse_path('textures/prologue/rock_c', 'textures')


@unittest.skipUnless(QFB_FOLDER, 'RCF_QFB_GAME is not set')
class RealQuestForBootyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.game, cls.source = games.open_source(QFB_FOLDER, Path(cls.tmp.name) / 'out', None)

    @classmethod
    def tearDownClass(cls):
        cls.source.close()
        cls.tmp.cleanup()

    def test_the_game_names_its_assets(self):
        self.assertIs(self.game, RCF_QFB)
        self.assertEqual(self.source.index['errors'], [])
        self.assertTrue(self.source.resolve('mobys/character/hero/ratchet'))
        textures = [self.source.entries[k]['path'] for k in self.source.ids_of_type('texture')]
        self.assertGreater(sum(len(p.rsplit('/', 1)[1]) > 8 for p in textures), 0.9 * len(textures))   # tex_NNNN_<name>

    def test_a_clip_plays(self):
        path = 'mobys/character/enemy/hunchback_pirate'
        decoded, _ = RCF_QFB.decode_model(self.source, self.source.resolve(path)[0], path, True)
        materials = RCF_QFB.material_textures(self.source, decoded['materials'], {}, {}, hd=True)
        self.assertTrue(any(e['_c'] is not None for e in materials.values()))
        library = RCF_QFB.animation_library(self.source, b'', path)
        names = [c['name'] for c in library.clips]
        pose = library.pose(names.index('pirate_hunchback_idle'))
        self.assertTrue(pose['frames'] and all(np.all(np.isfinite(f)) for f in pose['frames']))


class NewEngineFormatTests(unittest.TestCase):
    def test_asset_names_path_crc_and_texture_metadata(self):
        from nwo.games.luna import newlevel, source, texture
        self.assertEqual(source.asset_name_path('characters/hero/ratchet_rcf2/ratchet_rcf2.entity.irb'),
                         'characters/hero/ratchet_rcf2')
        self.assertEqual(source.asset_name_path('entities/character/npc/armor vendor/armor vendor.entity.irb'),
                         'entities/character/npc/armor_vendor')
        import zlib
        self.assertEqual(newlevel.path_crc('abc'), zlib.crc32(b'abc') ^ 0xFFFFFFFF)
        desc = texture.new_descriptor((0x06, 10, 9, 8))   # a bare DXT1 code, 512 x 256
        self.assertEqual((desc.format, desc.width, desc.height, desc.mips), ('DXT1', 512, 256, 10))
        linear = texture.new_descriptor((0xA5, 1, 2, 2))
        self.assertEqual((linear.format, linear.linear), ('A8R8G8B8', True))


@unittest.skipUnless(ACIT_FOLDER, 'RCF_ACIT_GAME is not set')
class RealCrackInTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.game, cls.source = games.open_source(ACIT_FOLDER, Path(cls.tmp.name) / 'out', None)

    @classmethod
    def tearDownClass(cls):
        cls.source.close()
        cls.tmp.cleanup()

    def test_ratchet_decodes_with_clips_and_srgb_albedo(self):
        self.assertIs(self.game, RCF_ACIT)
        self.assertEqual((self.source.engine, self.source.index['errors']), ('new', []))
        path = 'mobys/characters/hero/ratchet_rcf2'
        decoded, _ = RCF_ACIT.decode_model(self.source, self.source.resolve(path)[0], path, True)
        self.assertEqual(decoded['joint_count'], 225)
        entries = RCF_ACIT.material_textures(self.source, decoded['materials'], {}, {}, hd=True)
        albedo = [e['_c'] for e in entries.values() if e['_c'] is not None]
        self.assertTrue(albedo and all(t['srgb'] for t in albedo))   # the bindings' gamma mask
        library = RCF_ACIT.animation_library(self.source, b'', path)
        names = [c['name'] for c in library.clips]
        clip, kind, frames = library.clip_frames(names.index('ratchet_forward_run'))
        self.assertEqual((kind, len(frames)), ('absolute skeletal', 20))
        pose = library.pose(names.index('ratchet_stand_idle'))
        self.assertTrue(pose['frames'] and np.all(np.isfinite(pose['frames'][0])))

    def test_a_tie_and_a_texture(self):
        ties = [self.source.entries[k]['path'] for k in self.source.ids_of_type('model')
                if self.source.entries[k]['path'].startswith('ties/')]
        decoded, _ = RCF_ACIT.decode_model(self.source, self.source.resolve(ties[0])[0], ties[0], True)
        self.assertEqual(decoded['joint_count'], 0)
        texture = self.source.entries[self.source.ids_of_type('texture')[0]]['path']
        self.assertTrue(RCF_ACIT.load_texture(self.source, texture, hd=True)['pixels'])


@unittest.skipUnless(A4O_FOLDER, 'RCF_A4O_GAME is not set')
class RealAll4OneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.game, cls.source = games.open_source(A4O_FOLDER, Path(cls.tmp.name) / 'out', None)

    @classmethod
    def tearDownClass(cls):
        cls.source.close()
        cls.tmp.cleanup()

    def test_wide_tie_records_and_a_clip(self):
        self.assertIs(self.game, RCF_A4O)
        self.assertEqual(self.source.index['errors'], [])   # its 0x90-byte tie records read
        ties = [self.source.entries[k]['path'] for k in self.source.ids_of_type('model')
                if self.source.entries[k]['path'].startswith('ties/')]
        self.assertGreater(len(ties), 1000)
        decoded, _ = RCF_A4O.decode_model(self.source, self.source.resolve(ties[0])[0], ties[0], True)
        self.assertTrue(decoded['meshes'])
        path = 'mobys/character/hero/ratchet_nc1'
        library = RCF_A4O.animation_library(self.source, b'', path)
        names = [c['name'] for c in library.clips]
        pose = library.pose(names.index('ratchet_stand_idle'))
        self.assertTrue(pose['frames'] and np.all(np.isfinite(pose['frames'][0])))
        # A later-game partial weights some joints by tenths: 127 / 255 on five of them.
        partial = names.index('ratchet_weapon_one_handed_idle_p')
        weights = library._sampled(partial)[1]
        self.assertEqual((int((weights == 1).sum()), int(((weights > 0) & (weights < 1)).sum())), (30, 5))
        self.assertAlmostEqual(float(weights[(weights > 0) & (weights < 1)][0]), 127 / 255)
        _clip, kind, frames = library.clip_frames(partial, base=names.index('ratchet_stand_idle'))
        self.assertEqual(kind, 'partial absolute skeletal')
        self.assertTrue(all(abs(np.linalg.norm(r['rotation_xyzw']) - 1) < 1e-9 for r in frames[0]))


@unittest.skipUnless(ITN_FOLDER, 'RCF_ITN_GAME is not set')
class RealIntoTheNexusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.game, cls.source = games.open_source(ITN_FOLDER, Path(cls.tmp.name) / 'out', None)

    @classmethod
    def tearDownClass(cls):
        cls.source.close()
        cls.tmp.cleanup()

    def test_repeated_clip_names_get_numbered_labels(self):
        self.assertIs(self.game, RCF_ITN)
        self.assertEqual(self.source.index['errors'], [])
        library = RCF_ITN.animation_library(self.source, b'', 'mobys/character/hero/qwark_rcn')
        labels = library.labels()
        self.assertEqual(len(labels), len(set(labels)))
        self.assertIn('qwark_stand_idle (1)', labels)
        self.assertIn('qwark_stand_idle (2)', labels)
        pose = library.pose(labels.index('qwark_stand_idle (1)'))
        self.assertTrue(pose['frames'] and np.all(np.isfinite(pose['frames'][0])))
