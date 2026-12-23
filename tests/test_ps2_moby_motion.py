"""Placed PS2 mobys: which sequence they play, whether it repeats, and the clip the level viewer gets."""
import struct
import unittest
from unittest import mock

import numpy as np

from nwo.games.ps2 import anim, moby_motion, scene
from nwo.games.ps2.moby_motion import ASSUMED, CODE, GAME, HELD


def program(rows):
    """A level program whose fourth record is a class table."""
    table = b''.join(struct.pack('<iII', number, update, 0) for number, update in rows)
    records = [b'\0' * 16] * 3 + [table]
    return b''.join(struct.pack('<4I', 0x100000, len(r), 1, 0) + r for r in records)


def turning(degrees):
    """A one-joint sequence whose keys turn about Z by the given angles."""
    keys = anim.Sequence(len(degrees), 1)
    half = np.radians(degrees) / 2
    keys.rotations[:, 0, 2], keys.rotations[:, 0, 3] = np.sin(half), np.cos(half)
    keys.steps[:] = 2
    return keys


class ChoiceTests(unittest.TestCase):
    def test_the_class_table_names_the_classes_with_code(self):
        self.assertEqual(moby_motion.updates(program([(5, 0x200000), (6, 0), (-1, 0), (7, 0x200000)])), {5})

    def test_a_program_without_the_table_raises(self):
        with self.assertRaises(ValueError):
            moby_motion.updates(b'\0' * 64)

    def test_who_chooses(self):
        self.assertEqual(moby_motion.choice('rac2', 1, [0, 1], False), (0, GAME))
        self.assertEqual(moby_motion.choice('rac1', 193, [0, 1, 2], True), (2, CODE))
        self.assertEqual(moby_motion.choice('rac2', 193, [0, 1, 2], True), (0, ASSUMED))   # another game's number
        self.assertEqual(moby_motion.choice('rac1', 774, [0], True), (0, CODE))
        self.assertEqual(moby_motion.choice('rac1', 193, [0], True), (0, ASSUMED))         # the class lacks the sequence


class ClosingTests(unittest.TestCase):
    def test_a_turn_that_goes_on_closes_and_a_door_does_not(self):
        self.assertTrue(moby_motion.closes(turning([0, 90, 180, 270])))
        self.assertTrue(moby_motion.closes(turning([0, 10, 20, 10])))
        self.assertFalse(moby_motion.closes(turning([0, 10, 20, 30, 40, 50])))
        self.assertTrue(moby_motion.closes(turning([0])))

    def test_a_slide_is_measured_in_model_units(self):
        keys = anim.Sequence(6, 1)
        keys.translations[:, 0] = np.arange(6)[:, None] * (100, 0, 0)
        self.assertFalse(moby_motion.closes(keys, 1 / 100))
        self.assertTrue(moby_motion.closes(keys, 1 / 10000))

    def test_a_long_clip_is_thinned_evenly_over_its_loop(self):
        clip = np.arange(500.0)[:, None, None, None] * np.ones((1, 1, 3, 4))
        out = moby_motion.thinned(clip, 200)
        self.assertEqual(len(out), 200)
        np.testing.assert_allclose(np.diff(out[:, 0, 0, 0]), 2.5)


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.part = dict(role='body', positions=np.array([[1.0, 0, 0], [2, 0, 0]]), normals=np.array([[1.0, 0, 0]] * 2),
                         uvs=np.zeros((2, 2)), joints=np.array([[1, 0, 0]] * 2), weights=np.array([[256, 0, 0]] * 2), faces={})
        self.skeleton = dict(joints=[dict(index=0, parent=-1, name='a'), dict(index=1, parent=-1, name='b')], scale=1.0,
                             inverse_binds=np.tile(np.eye(4), (2, 1, 1)), binds=np.tile(np.eye(4), (2, 1, 1)),
                             rest=np.zeros((2, 3)), inherits=np.ones(2, bool))

    def pose(self, degrees, **choice):
        keys = anim.Sequence(len(degrees), 2)
        half = np.radians(degrees) / 2
        keys.rotations[:, 1, 2], keys.rotations[:, 1, 3] = np.sin(half), np.cos(half)
        keys.steps[:] = 2
        with mock.patch.object(moby_motion.moby, 'skeleton', return_value=self.skeleton), \
                mock.patch.object(moby_motion.anim, 'sequence_offsets', return_value=[(3, 0)]), \
                mock.patch.object(moby_motion.anim, 'read', return_value=keys), \
                mock.patch.object(moby_motion.moby, 'header', return_value=dict(scale=1.0)):
            return moby_motion.pose([self.part], struct.pack('<16f', 1024, 0, 0, 2048, *[0] * 12), 'rac2', 9, **choice)

    def test_a_clip_keeps_only_the_joints_that_hold_vertices(self):
        look = self.pose([0, 120, 240])
        self.assertEqual((look.clip.shape, look.rate, look.slot, look.whose), ((3, 1, 3, 4), 30.0, 3, ASSUMED))
        self.assertEqual(look.bind[0]['joints'].max(), 0)
        self.assertEqual(look.sphere, (0.0, 0.0, 1.0, 2.0))
        extra = scene.moving(look, 2)
        self.assertEqual((extra['motion']['instances'], extra['motion']['joints']), (2, 1))
        self.assertLess(extra['bounds'][0][0], -0.9)   # turned right around

    def test_a_one_way_sequence_is_held_unless_the_game_is_known_to_repeat_it(self):
        self.assertEqual((self.pose([0, 10, 20, 30, 40]).clip, self.pose([0, 10, 20, 30, 40]).whose), (None, HELD))
        self.assertIsNotNone(self.pose([0, 10, 20, 30, 40], code=False).clip)

    def test_a_sequence_that_moves_nothing_is_a_pose(self):
        look = self.pose([40, 40])
        self.assertEqual((look.clip, look.note()), (None, ''))
        self.assertAlmostEqual(abs(look.parts[0]['positions'][1, 0]), 2 * np.cos(np.radians(40)))

    def test_a_joint_that_the_code_turns_goes_round_over_the_sequence(self):
        look = self.pose([0, 0], turns=((1, 2, np.pi),))      # half a turn a second
        self.assertAlmostEqual(len(look.clip) / look.rate, 2.0, delta=0.1)
        angles = np.unwrap(np.arctan2(look.clip[:, 0, 0, 2], look.clip[:, 0, 0, 0]))
        self.assertAlmostEqual(abs(angles[-1] - angles[0]), 2 * np.pi * (1 - 1 / len(angles)), places=5)
        self.assertEqual(look.whose, moby_motion.TURNED)
        self.assertEqual(self.pose([0, 0], turns=((1, 2, np.pi),), moving=False).slot, 3)

    def test_the_code_names_a_joint_by_the_list_that_ends_in_it(self):
        data = bytearray(0x40)
        data[8] = 8
        struct.pack_into('<i', data, 0x1C, 0x20)
        struct.pack_into('<2i', data, 0x20, 1, 0x28)
        data[0x28:0x30] = bytes((2, 0, 1, 0, 0, 4, 5, 255))
        self.assertEqual(moby_motion.moby.listed_joint(bytes(data), 0), 5)
        with self.assertRaises(ValueError):
            moby_motion.moby.listed_joint(bytes(data), 1)

    def test_a_one_way_sequence_holds_still_under_a_joint_that_turns(self):
        look = self.pose([0, 10, 20, 30, 40], turns=((1, 2, np.pi),))
        self.assertAlmostEqual(len(look.clip) / look.rate, 2.0)

    def test_a_body_is_shown_with_its_metal_layer_and_without_its_bangles(self):
        found = [dict(self.part, role=role) for role in ('body', 'low', 'metal', 'bangle')]
        asset = mock.Mock(blob=b'', packets=None)
        for parts, roles in ((found, ['body', 'metal']), (found[2:], ['bangle', 'metal'])):
            with mock.patch.object(scene.moby, 'parts', return_value=(parts, [])), \
                    mock.patch.object(moby_motion, 'pose', side_effect=lambda chosen, *_a, **_k: moby_motion.Pose(chosen)):
                look, _notes = scene.moby_look(asset, 'rac2')
            self.assertEqual([p['role'] for p in look.parts], roles)
        self.assertEqual(scene.metal_mask(look.parts).tolist(), [False, False, True, True])


if __name__ == '__main__':
    unittest.main()
