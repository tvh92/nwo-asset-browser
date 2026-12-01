"""Tools of Destruction through the game seam: detection, the output guard, the record, and real-game reads.

The real-game tests read RCF_TOD_GAME (the NPUA80965 title folder of an RPCS3 install, or a disc copy's PS3_GAME) and
skip without it.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nwo import games
from nwo.games import RCF_TOD
from nwo.games.base import is_installed_game
from tests.test_luna_formats import build_sfo

GAME_FOLDER = os.environ.get('RCF_TOD_GAME', '')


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

    def test_other_ps3_games_say_they_are_not_supported_yet(self):
        folder = _ps3_title(self.root, 'Ratchet & Clank Future: A Crack In Time', 'NPUA80966')
        self.assertFalse(RCF_TOD.detect(folder))
        with self.assertRaisesRegex(ValueError, 'A Crack in Time'):
            games.detect(folder)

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
        self.assertEqual(decoded['looks'][0]['name'], 'all bangles')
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
        self.assertTrue(any(n == 'unplayable' for n in notes))   # additive clips are listed, not played
        clip, kind, frames = library.clip_frames(names.index('ratchet_forward_run'))
        self.assertEqual((kind, clip['metadata']['sample_rate_fps'], len(frames)), ('absolute skeletal', 30.0, 20))
        pose = library.pose(names.index('ratchet_forward_run'))
        self.assertEqual(len(pose['frames']), 20)
        self.assertTrue(all(np.all(np.isfinite(f)) for f in pose['frames']))
        from nwo.viewer.animation import NotPlayable
        with self.assertRaises(NotPlayable):
            library.clip_frames(notes.index('unplayable'))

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
