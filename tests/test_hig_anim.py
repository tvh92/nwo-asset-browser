"""The High Impact Games titles' clips: the format on built data, which clips a model plays, and reads of the real discs.

The real-disc test reads RACSM_PS2_ISO, RACSM_PSP_ISO, SAC_PSP_ISO and SAC_PS2_ISO and skips without them.
"""
import os
import struct
import tempfile
import unittest

import numpy as np

from nwo import games
from nwo.games.hig import anim, clips, gde, source
from nwo.games.hig.san_source import open_disc
from nwo.games.ps2.anim import worlds

IDENTITY = bytes([0x80, 0x20, 0x08, 0x03, 0xFF])      # the bytes the games store for no rotation: 512, 512, 512, 1023
TURN = struct.pack('>Q', (511 << 30 | 511 << 20 | 1022 << 10 | 511) << 24)[:5]   # half a turn about z: 0, 0, 1, 0
REST = (np.array([[0.0, 0, 0, 1]] * 3), np.array([[0.0, 0, 0], [0, 10, 0], [0, 20, 0]]), np.ones((3, 3)))


def build(records):
    """An animation file of [(name, seconds, flags, [(joint, parts, [key bytes])])]; tracks None: a clip without its data."""
    data = bytearray(struct.pack('<If4B', anim.FIRST, 15.0, len(records), 0x52, 0x41, 0)) + bytes(anim.RECORD * len(records))
    for i, (name, seconds, flags, tracks) in enumerate(records):
        table = b''
        for joint, parts, keys in tracks or ():
            table += struct.pack('<4s2B2x2I', b'\xAA' * 4, joint, parts, len(keys), len(data))
            data += b''.join(keys)
            data += b'\xFE' * (-len(data) % 4)
        at = anim.FIRST + anim.RECORD * i
        data[at:at + 8] = name.encode().ljust(8, b'\0')
        struct.pack_into('<2I', data, at + 8, *((0, 0) if tracks is None else (len(data) + len(table), len(data))))
        struct.pack_into('<fH', data, at + 0x28, seconds, flags)
        data[at + 0x2F] = len(tracks or ())
        data += table
    return bytes(data)


def move(time, *tenths):
    return struct.pack('<h3h', time, *tenths)


class FormatTests(unittest.TestCase):
    def pose(self, record):
        data = build([record])
        clip, = anim.clips(data)
        return anim.pose(data, clip, REST, 0.01)

    def test_a_key_holds_rotation_translation_and_scale(self):
        scale = struct.pack('<I', 128 << 20 | 64 << 10 | 32)
        data = build([('POSE', 1 / 30, 0, [(1, 7, [struct.pack('<h', 0) + TURN + struct.pack('<3h', 90, -91, 5) + scale])])])
        clip, = anim.clips(data)
        times, rotation, translation, scales = anim.keys(data, clip.tracks[0])
        np.testing.assert_allclose(times, [0])
        np.testing.assert_allclose(rotation, [[0, 0, 1, 0]], atol=1e-9)
        np.testing.assert_allclose(translation, [[9, -9.1, 0.5]])
        np.testing.assert_allclose(scales, [[2, 1, 0.5]])

    def test_the_stored_identity_is_one(self):
        data = build([('POSE', 1.0, 0, [(0, 1, [bytes(2) + IDENTITY])])])
        rotation = anim.keys(data, anim.clips(data)[0].tracks[0])[1]
        np.testing.assert_allclose(rotation, [[0, 0, 0, 1]], atol=0.003)

    def test_a_wide_translation_is_in_hundredths(self):
        key = struct.pack('<h', 0) + IDENTITY + struct.pack('<3i', -88757900, 5, 100)
        data = build([('FlyBy001', 1.0, 0, [(0, 9, [key])])])
        np.testing.assert_allclose(anim.keys(data, anim.clips(data)[0].tracks[0])[2], [[-887579, 0.05, 1]])

    def test_a_clip_that_holds_ends_on_its_last_key(self):
        _q, t, _s = self.pose(('HOLD', 0.5, 0, [(1, 2, [move(0, 0, 0, 0), move(64, 100, 0, 0)])]))
        self.assertEqual(len(t), 16)                 # both ends
        np.testing.assert_allclose(t[[0, 15], 1, 0], [0, 0.1])
        np.testing.assert_allclose(t[3, 1, 0], 0.1 * 0.1 / 0.25, atol=1e-9)

    def test_a_looping_clip_runs_back_to_its_first_key(self):
        _q, t, _s = self.pose(('LOOP', 0.5, 2, [(1, 2, [move(0, 0, 0, 0), move(64, 100, 0, 0)])]))
        self.assertEqual(len(t), 15)                 # its end is its start
        np.testing.assert_allclose(t[12, 1, 0], 0.1 * 0.1 / 0.25, atol=1e-9)

    def test_joints_and_parts_left_out_keep_the_rest_pose(self):
        q, t, s = self.pose(('TURN', 0.1, 0, [(1, 1, [bytes(2) + TURN])]))
        np.testing.assert_allclose(t[0], REST[1] * 0.01)
        np.testing.assert_allclose(s, 1)
        np.testing.assert_allclose(worlds(q, t, s, [-1, 0, 1])[0, 2, :3, 3], [0, -0.1, 0], atol=1e-6)   # the child turns along

    def test_slerp_takes_the_short_way(self):
        a, b = np.array([[0, 0, 0, 1.0]]), np.array([[0, 0, -np.sin(0.5), -np.cos(0.5)]])
        out = anim.slerp(a, b, np.array([[0.5]]))
        np.testing.assert_allclose(np.abs(out), [[0, 0, np.sin(0.25), np.cos(0.25)]], atol=1e-9)

    def test_a_clip_without_its_data_does_not_play(self):
        data = build([('IDLE_GUN', 1.0, 0, None), ('IDLE', 1.0, 2, [(0, 1, [bytes(2) + IDENTITY])])])
        self.assertEqual([row['digest'] is None for row in anim.listing(data)], [True, False])
        with self.assertRaisesRegex(ValueError, 'does not hold it'):
            anim.pose(data, anim.clips(data)[0], REST, 0.01)

    def test_damaged_files_raise(self):
        self.assertFalse(anim.is_anim(b'\0' * 200))
        good = build([('RUN', 1.0, 0, [(0, 1, [bytes(2) + IDENTITY])])])
        for at, value in ((anim.FIRST + anim.RECORD + 8 + 5, 0x20), (anim.FIRST + anim.RECORD + 8 + 11, 0x7F)):
            bad = bytearray(good)
            bad[at] = value
            with self.assertRaises(ValueError):
                anim.clips(bytes(bad))
        with self.assertRaisesRegex(ValueError, 'unit length'):
            anim.listing(build([('RUN', 1.0, 0, [(0, 1, [bytes(7)])])]))


class ChoiceTests(unittest.TestCase):
    @staticmethod
    def file(path, *names, level='GLOBAL'):
        return dict(path=path, references=[(f'{level}.WAD', 0)],
                    clips=[dict(name=n, seconds=1.0, loops=False, digest=d) for n, d in names])

    @staticmethod
    def model(path, joints, skeleton):
        return dict(path=path, joints=joints, skeleton=skeleton)

    def names(self, index, row):
        return [c['name'] for c in clips.clip_rows(index, row, source.HigSource.label)]

    def test_a_model_plays_its_own_file_a_twin_shares_it(self):
        own, look = self.model('characters/Bot/BotMaster', 9, ('a', 'r')), self.model('characters/Bot/NightBot', 9, ('a', 's'))
        far, other = self.model('characters/Diver/DiverBot', 9, ('a', 'r')), self.model('characters/Car/Car', 9, ('a', 's'))
        index = dict(models=[own, look, far, other], clips=[self.file('characters/bot/BotMaster', ('RUN', '1'))])
        self.assertEqual([self.names(index, m) for m in index['models']], [['RUN'], ['RUN'], ['RUN'], []])

    def test_the_hero_skins_play_the_heros_clips(self):
        digest = next(d for joints, d in clips.HEROES if joints == 112)
        skin = self.model('characters/DanMP', 112, (digest + 'more', 'r'))
        index = dict(models=[skin], clips=[self.file('characters/Ratchet/RatchetStdMaster', ('RUN', '1')),
                                           self.file('characters/DummySkinRatchet/RatchetJailMaster', ('RUN', '2'))])
        self.assertEqual(self.names(index, skin), ['RUN', 'RUN@DummySkinRatchet'])
        self.assertEqual(self.names(index, self.model('characters/Odd', 112, ('other', 'r'))), [])

    def test_level_files_fill_in_what_one_leaves_out(self):
        bot = self.model('characters/Bot/Bot', 9, ('a', 'r'))
        index = dict(models=[bot], clips=[self.file('characters/Bot/Bot', ('RUN', '1'), ('HIT', None), ('HIT', None), level='ONE'),
                                          self.file('characters/Bot/Bot', ('RUN', '3'), ('HIT', '4'), ('HIT', '5'), level='TWO')])
        self.assertEqual(self.names(index, bot), ['RUN', 'RUN@two', 'HIT', 'HIT_2'])


class SmallerSkeletonTests(unittest.TestCase):
    def test_a_lower_levels_bones_map_to_the_main_ones(self):
        def skeleton(shifts, at, table=0):
            rows = b''.join(np.eye(4, dtype='<f4').tobytes()[:48] + struct.pack('<4f', s, 0, 0, 1) + bytes(16) for s in shifts)
            return struct.pack('<6I', gde.SKELETON_TAG, len(shifts), at + 32, 0, 0, table) + bytes(8) + rows
        main = skeleton([0, 1, 2, 3], 0)
        small = skeleton([0, 2, 3], len(main), len(main) + 32 + 240)
        data = main + small + bytes([0, 1, 1, 2])         # bones 1 and 2 share one, which stands where 2 does
        head = dict(skeletons=(0, 0, 0, 0, 0, 0))
        self.assertIsNone(gde._bone_numbers(data, head, 1, 4))
        head = dict(skeletons=(0, len(main), 0, 0, 0, 0))
        self.assertEqual(gde._bone_numbers(data, head, 1, 4), [0, 2, 3])
        self.assertEqual(gde._bone_numbers(data, head, 4, 4), [0, 2, 3])
        self.assertIsNone(gde._bone_numbers(data, head, 3, 4))


class DiscTests(unittest.TestCase):
    CASES = {'RACSM_PS2_ISO': (('characters/Luna/LunaMaster', 'RUN'), ('characters/QwarkMP', 'RUN')),
             'RACSM_PSP_ISO': (('characters/Luna/LunaMaster', 'RUN'), ('characters/QWARKMP/QWARKMPMASTER', 'RUN')),
             'SAC_PSP_ISO': (('characters/CLANK/CLANKMASTER', 'RUN'), ('characters/ClankShip/ClankShipMaster', 'FlyBy001')),
             'SAC_PS2_ISO': (('characters/Clank', 'RUN'), ('characters/RatchetJail', 'RUN'))}

    def test_clips_of_each_disc(self):
        found = {name: os.environ.get(name, '') for name in self.CASES}
        if not any(found.values()):
            self.skipTest('no disc image')
        for name, image in found.items():
            if not image:
                continue
            game = games.detect(image)
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                opened = open_disc(image, folder)
                try:
                    self.assertEqual(opened.index['errors'], [])
                    for path, clip in self.CASES[name]:
                        library = game.animation_library(opened, b'', path)
                        self.assertEqual(game.animation_library(opened, b'', path, clips=False).clips, [])
                        self.assertEqual(len(set(library.labels())), len(library.clips))
                        (rotation, translation, scale), unit = (library.rest, 1.0) if name == 'SAC_PS2_ISO' else library.rest   # in metres
                        rest = worlds(rotation[None], translation[None] * unit, scale[None], [r['parent'] for r in library.rows])
                        np.testing.assert_allclose(rest[0] @ np.stack(library.inverse), np.eye(4)[None].repeat(len(rotation), 0), atol=0.01)
                        index = library.labels().index(clip)
                        pose, meta = library.pose(index), library.clip_frames(index)[0]['metadata']
                        self.assertEqual(meta['sample_rate_fps'], 30)
                        self.assertEqual(meta['looping'], clip == 'RUN')
                        frames = np.stack(pose['frames'])
                        self.assertTrue(np.isfinite(frames).all() and len(frames) > 10)
                        if clip == 'RUN':   # no edge of the mesh is torn: the bones are the ones its vertices lie at
                            key, = opened.resolve(path)
                            mesh = game.decode_model(opened, key, path, True)[0]['meshes'][0]
                            basis = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
                            points = np.c_[mesh['positions'] @ basis.T, np.ones(len(mesh['positions']))]
                            moved = np.einsum('vk,vkab,vb->va', mesh['skin_weight_array'], frames[5][mesh['skin_joint_array']], points)
                            edges = np.asarray(mesh['triangles'])[:, :2]
                            grown = [np.linalg.norm(p[edges[:, 0], :3] - p[edges[:, 1], :3], axis=1) for p in (points, moved)]
                            self.assertLess((grown[1] - grown[0]).max(), 0.25)
                finally:
                    opened.close()


if __name__ == '__main__':
    unittest.main()
