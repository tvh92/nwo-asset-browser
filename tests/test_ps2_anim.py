"""PS2 animation sequences: the three stored forms on built data, sampling, the scale joints, and the real discs' sequences.

The real-disc tests read one level each of RAC1_ISO, RAC2_ISO, RAC3_ISO and RAC4_ISO and skip without them;
``python -m nwo.games.ps2.inspect --verify`` poses every clip of a disc.
"""
import os
import struct
import unittest
from pathlib import Path

import numpy as np

from nwo.games.ps2 import anim, disc, hooks, level, mesh, moby

ISOS = {game: os.environ.get(f'{game.upper()}_ISO', '') for game in ('rac1', 'rac2', 'rac3', 'rac4')}
HALF = 23170   # 32768 / sqrt(2)


def header(frames, records=0, rate=0.0):
    return bytes(16) + bytes([frames, 0xFF, 0, records]) + bytes(4) + struct.pack('<f', rate)


def plain(frames, joints=2):
    """A sequence of [(rate, quaternions, scale records, translation records)] that starts at offset 0."""
    table, body = [], b''
    start = 0x1C + len(frames) * 4
    for rate, quaternions, scales, translations in frames:
        payload = b''.join(struct.pack('<4h', *q) for q in quaternions)
        at = len(payload) + len(scales) * 8
        payload += b''.join(struct.pack('<3H2B', *r) for r in scales) + b''.join(struct.pack('<3hH', *r) for r in translations)
        payload = payload.ljust(-(-len(payload) // 16) * 16, b'\0')
        table.append(start + len(body))
        body += struct.pack('<fh5H', rate, 0, len(payload) // 16, joints * 8, len(scales), at, len(translations)) + payload
    return header(len(frames)) + struct.pack(f'<{len(table)}I', *table) + body


REST = (0, 0, 0, 32767)


def skeleton(parents=(-1, 0)):
    count = len(parents)
    return dict(joints=[dict(index=j, parent=p, name=f'joint_{j:03d}') for j, p in enumerate(parents)],
                binds=np.tile(np.eye(4), (count, 1, 1)), inverse_binds=np.tile(np.eye(4), (count, 1, 1)),
                rest=np.zeros((count, 3)), scale=1.0, inherits=np.ones(count, bool))


class FormTests(unittest.TestCase):
    def test_plain_frames(self):
        data = plain([(0.5, [REST, (0, 0, HALF, HALF)], [(2048, 4096, 4096, 1, 0x80), (4096, 4096, 8192, 0, 0)], [(1024, 0, -512, 1)]),
                      (0.0, [REST, REST], [], [])])
        found = anim.read(data, 0, 2, 'rac1')
        self.assertEqual((found.form, found.steps.tolist(), found.loops), ('plain', [2.0, 0.0], False))
        np.testing.assert_allclose(found.rotations[0, 1], [0, 0, -2 ** -0.5, 2 ** -0.5], atol=1e-4)   # the conjugate
        self.assertEqual(found.scales[0, 1].tolist(), [0.5, 1, 1])
        self.assertEqual(found.own_scales[0, 0].tolist(), [1, 1, 2])
        self.assertEqual(found.translations[0, 1].tolist(), [1024, 0, -512])
        self.assertTrue(np.isnan(found.translations[1]).all())

    def test_packed_frames(self):
        # Joint 0: x stays 0, y takes a byte delta, z a 10-bit one; joint 1: x is replaced, w is negative.
        codes = [0, 100 << 2 | 1, 200 << 2 | 2, 3, 0, 0]
        base = struct.pack('<I', 4 | 6 << 10 | 7 << 21) + struct.pack('<6h', *codes) + bytes([0, 1]) + struct.pack('<3hH', 10, 20, 30, 1)
        frame = (struct.pack('<Hh', 4, 0) + struct.pack('<I', -5 & 0x3FF) + struct.pack('<h', 16384) + struct.pack('<b', 3)
                 + bytes([0b10]) + bytes([1 | 2 << 2]) + struct.pack('<bh', -2, 999))
        at = 0x1C + 4 + 4   # one frame, one record word before the base
        data = header(1, records=1) + struct.pack('<I', 0x10000000 | (at + len(base))) + bytes(4) + base + frame
        found = anim.read(data, 0, 2, 'rac3')
        self.assertEqual((found.form, found.steps.tolist()), ('packed', [4.0]))
        np.testing.assert_allclose(found.rotations[0, 0, :3] * -32768, [0, 412, 780], atol=1e-6)
        np.testing.assert_allclose(found.rotations[0, 1], [-0.5, 0, 0, -0.75 ** 0.5], atol=1e-6)
        self.assertEqual(found.translations[0, 1].tolist(), [2, 999, 30])

    @staticmethod
    def stream():
        # One joint: x a constant, y a delta, z a value, w a constant; then a scale pair whose first record is empty.
        constants = [[7, HALF, 0, 0, 0, 0, 0, 0], [1000, 0, 0, 0, 0, 0, 0, 0]]
        extra = [[0, 0, 2048, 4096, 4096, 0, 0, 0]]
        table = bytes([0x80, 0x81, 0x82, 0x80, 0x80, 0x80, 0x80, 0x80]) + bytes([0x80, 0x80, 0x80, 0, 0x80, 0x80, 0x80, 0])
        rows = constants + extra
        body = b''.join(struct.pack('<8h', *row) for row in rows) + table
        quads = 1 + (len(body) + 15) // 16
        frames = b''.join(struct.pack('<8h', z, *[0] * 7) + struct.pack('<16b', d, *[0] * 15) for z, d in ((50, 2), (60, -3)))
        block = bytes([2, quads, 2, len(rows), 2, 1, 0, 1, 1, 1, 0]).ljust(16, b'\0') + body.ljust((quads - 1) * 16, b'\0') + frames
        return header(2) + struct.pack('<i', 0x30) + struct.pack('<4H', 2, 0, 2, 16).ljust(16, b'\0') + block

    def test_deadlocked_streams(self):
        found = anim.read(self.stream(), 0, 1, 'rac4', np.array([True]))
        self.assertEqual((found.form, found.steps.tolist(), found.largest.tolist()), ('stream', [2.0, 2.0], [[HALF], [HALF]]))
        ratio = found.rotations[:, 0, :3] / found.rotations[:, 0, 3:]
        np.testing.assert_allclose(ratio * -HALF, [[7, 1008, 50], [7, 988, 60]], atol=1e-6)
        self.assertEqual(found.scales[0, 0].tolist(), [0.5, 1, 1])
        kept = anim.read(self.stream(), 0, 1, 'rac4', np.array([False]))   # the joint's children do not inherit it
        self.assertEqual((kept.scales[0, 0].tolist(), kept.own_scales[0, 0].tolist()), ([1, 1, 1], [0.5, 1, 1]))

    def test_damaged_sequences_raise(self):
        data = plain([(0.5, [REST, REST], [], [(0, 0, 0, 9)])])   # a joint the class lacks
        for broken, joints in ((data, 2), (data[:0x40], 2), (data, 3), (header(0) + bytes(16), 1), (b'', 1)):
            with self.assertRaises(ValueError):
                anim.read(broken, 0, joints, 'rac1')
        with self.assertRaises(ValueError):
            anim.read(self.stream()[:-8], 0, 1, 'rac4')


class SampleTests(unittest.TestCase):
    @staticmethod
    def sequence(steps):
        found = anim.Sequence(len(steps), 1)
        found.steps[:] = steps
        found.translations[:, 0] = [[k, 0, 0] for k in range(len(steps))]
        return found

    def test_even_steps_give_the_keys_themselves(self):
        fps, _q, t, _s, _own = anim.sample(self.sequence([2, 2, 2]))
        self.assertEqual((fps, t[:, 0, 0].tolist()), (30, [0, 1, 2]))

    def test_long_and_uneven_steps_are_interpolated(self):
        fps, _q, t, _s, _own = anim.sample(self.sequence([4, 2, 2]))   # loops: the last key leads back to the first
        self.assertEqual((fps, t[:, 0, 0].tolist()), (30, [0, 0.5, 1, 2]))
        fps, _q, t, _s, _own = anim.sample(self.sequence([3, 0]))
        self.assertEqual(fps, 60)
        np.testing.assert_allclose(t[:, 0, 0], [0, 1 / 3, 2 / 3, 1])
        self.assertAlmostEqual(anim.seconds(self.sequence([3, 0])), 0.05)

    def test_a_single_frame_is_a_pose(self):
        found = self.sequence([2])
        self.assertEqual((len(anim.sample(found)[1]), found.loops, anim.seconds(found)), (1, False, 0.0))

    def test_an_own_scale_leaves_the_children_alone(self):
        found = anim.Sequence(1, 2)
        found.own_scales[0, 0], found.translations[0, 1] = [2, 1, 1], [1024, 0, 0]
        found.rotations[0, 1] = [0, 0, np.sin(0.3), np.cos(0.3)]   # turned against the uneven scale
        bare = skeleton()
        self.assertEqual(anim.own_joints(found, bare['joints']), [0])
        with self.assertRaises(ValueError):
            anim.pose(found, anim.rig(bare, ()))
        rig = anim.rig(bare, [0])
        self.assertEqual((rig['helpers'], rig['joints'][2]['parent']), ({0: 2}, 0))
        _fps, q, t, s = anim.pose(found, rig)
        world = anim.worlds(q, t, s, [j['parent'] for j in rig['joints']])[0]
        np.testing.assert_allclose(world[0], np.eye(4), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(world[1][:3, :3], axis=0), 1, atol=1e-12)
        np.testing.assert_allclose(world[1][:3, 3], mesh.to_y_up([(1, 0, 0)])[0], atol=1e-12)
        np.testing.assert_allclose(np.diag(world[2])[:3], mesh.to_y_up([(2, 1, 1)])[0], atol=1e-12)
        part = hooks._onto_scale_joints(dict(joints=np.array([[0, 1, 0]]), weights=np.array([[200, 56, 0]])), rig['helpers'])
        self.assertEqual(part['joints'].tolist(), [[2, 1, 0]])

    def test_the_viewer_skins_the_mesh(self):
        from nwo.viewer.loader import _mesh_payload_arrays
        part = dict(name='body', role='body', positions=np.eye(3), normals=np.eye(3), uvs=np.zeros((3, 2)),
                    joints=np.array([[0, 1, 0]] * 3), weights=np.array([[192, 64, 0]] * 3), faces={0: [(0, 1, 2)]})
        decoded = mesh.assemble('moby', 'test', [part], lambda slot: dict(path='m', name='m'), joints=skeleton()['joints'])
        decoded['source_sha256'] = ''
        payload = _mesh_payload_arrays(decoded, decoded['meshes'], [0])
        self.assertEqual((payload['skin_joints'][:3].tolist(), payload['skin_weights'][:3].tolist()), ([0, 1, 0], [0.75, 0.25, 0]))
        self.assertEqual(len(payload['skin_joints']), 8 * 3)   # what the viewport needs to pose a mesh at all

    def test_hidden_joints_keep_an_inverse(self):
        found = anim.Sequence(1, 1)
        found.scales[0, 0] = 0
        self.assertEqual(anim.pose(found, anim.rig(skeleton((-1,)), ()))[3][0, 0].tolist(), [anim.SMALLEST] * 3)


class DiscTests(unittest.TestCase):
    FORMS = {'rac1': {'plain'}, 'rac2': {'plain', 'packed'}, 'rac3': {'plain', 'packed'}, 'rac4': {'plain', 'stream'}}   # plain: class 4232

    def check(self, game):
        if not Path(ISOS[game] or '\0').is_file():
            self.skipTest(f'{game.upper()}_ISO is not set')
        opened = disc.Disc(ISOS[game])
        self.addCleanup(opened.close)
        core = level.Level(opened, opened.levels[1].number)
        forms, near = set(), []
        for number, start, _w, _s in core.classes('moby'):
            blob = core.block(start) if start > 0 else b''
            if not blob or not (rig := moby.skeleton(blob, game)):
                continue
            for _slot, at in anim.sequence_offsets(blob):
                found = anim.read(blob, at, blob[8], game, rig['inherits'])
                forms.add(found.form)
                if found.form == 'stream':
                    self.assertLessEqual(np.abs(found.largest - anim.LARGEST).max(), 12, number)
            if blob[8] > 1 and anim.sequence_offsets(blob):   # the first pose of a class resembles its bind pose
                _fps, q, t, s = anim.pose(anim.read(blob, anim.sequence_offsets(blob)[0][1], blob[8], game, rig['inherits']),
                                          anim.rig(rig, range(blob[8])))
                parents = [j['parent'] for j in rig['joints']]
                world = anim.worlds(q[:, :blob[8]], t[:, :blob[8]], s[:, :blob[8]], parents)[0]
                near.append(np.median(np.abs(world[:, :3, :3] - rig['binds'][:, :3, :3]).max((1, 2))))
        self.assertLess(np.median(near), 0.2)
        if game != 'rac4':
            ratchet = next(core.block(start) for number, start, _w, _s in core.classes('moby') if number == 0 and start > 0)
            for _slot, at in core.hero_sequences():
                forms.add(anim.read(core.block(at), 0, ratchet[8], game).form)
            menu = level.menu_sequences(opened)
            self.assertEqual(len(menu), 28)
            for _number, data in menu:
                anim.read(data, 0, ratchet[8], game)
        self.assertEqual(forms, self.FORMS[game])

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
