"""Movement in the High Impact Games levels: start clips, sliding textures, the sea, paths and the packed motion."""
import math
import struct
import types
import unittest

import numpy as np

from nwo.games.hig import bog, gde, motion
from nwo.games.hig.anim import Clip
from nwo.levels import level_motion, vertex_lit


def clip(name, loops=True, present=True):
    return Clip(name, 1.0, loops, (), present)


def moby(kind, state=0, number=0, data=0, matrix=None):
    return bog.Moby(bog.signature(kind), 1, np.eye(4) if matrix is None else matrix, number, True, data, state)


class ClipTests(unittest.TestCase):
    def test_a_known_class_starts_its_own_clip_by_state(self):
        clips = [clip('DEATH'), clip('IDLE'), clip('WALK')]
        self.assertEqual(motion.start_clip(moby('ElectroSoldier01', 1), clips, False), (2, motion.DECODED))
        self.assertEqual(motion.start_clip(moby('ElectroSoldier01', 0), clips, False), (1, motion.DECODED))
        self.assertEqual(motion.start_clip(moby('BasicAnimated'), clips, False), (0, motion.DECODED))

    def test_other_objects_idle_as_the_readers_choice(self):
        clips = [clip('DEATH', False), clip('RUN'), clip('Idle2')]
        self.assertEqual(motion.start_clip(moby('Unheard'), clips, False), (2, motion.CHOICE))
        self.assertEqual(motion.start_clip(moby('Pygmy'), clips, False), (2, motion.CHOICE))        # hidden by its code
        self.assertEqual(motion.start_clip(moby('ElectroSoldier01', 1), clips, True), (2, motion.CHOICE))   # the other game's class
        self.assertEqual(motion.choose([clip('FLY'), clip('RUN')]), 0)
        self.assertIsNone(motion.choose([clip('DEATH', False), clip('RUN')]))
        self.assertIsNone(motion.choose([clip('IDLE', present=False)]))

    def test_only_classes_that_start_at_random_are_spread(self):
        self.assertEqual(motion.spread(moby('Crab', number=5)), 0)
        self.assertNotEqual(motion.spread(moby('PathAnimal', number=1)), motion.spread(moby('PathAnimal', number=2)))


class TextureTests(unittest.TestCase):
    def test_speeds_come_from_the_material_rows(self):
        data = bytearray(0x40 + 2 * gde.MATERIAL + 16)
        struct.pack_into('<9I', data, 0, gde.PS2, gde.TIE, 2, 0x40, 0, 0x40, 0, 0x40 + 2 * gde.MATERIAL, 0)
        struct.pack_into('<2f', data, 0x40 + motion.SPEED, 0.25, -0.5)
        struct.pack_into('<2f', data, 0x40 + gde.MATERIAL + motion.SPEED, 1, 1)
        struct.pack_into('<I', data, 0x40 + gde.MATERIAL + 0x68, gde.CODE_SCROLL)
        self.assertEqual(motion.scrolls(bytes(data)), {0: (0.25, -0.5)})
        self.assertEqual(motion.slide((0.25, -0.5))(3), (0.75, 0.5))


class SeaTests(unittest.TestCase):
    def test_tiles_lie_on_the_games_grid_around_every_camera_in_the_level(self):
        tiles = np.array([m[3, :3] for m in motion.sea_tiles(-4.0, (-10, 0, -10), (80, 5, 10))])
        self.assertEqual((sorted(set(tiles[:, 0])), sorted(set(tiles[:, 2]))), ([70.0 * i for i in range(-3, 4)], [70.0 * i for i in range(-3, 3)]))
        self.assertTrue((tiles[:, 1] == -4).all())

    def test_the_swell_repeats(self):
        file = types.SimpleNamespace(data=struct.pack('<4x2f', 2.0, math.pi))
        frames, rate = motion.sea_swell(file, moby('WaterWaves', data=4))
        self.assertAlmostEqual(len(frames) / rate, 2, 5)
        self.assertAlmostEqual(frames[:, 1, 1].max(), 3, 2)
        self.assertAlmostEqual(frames[:, 1, 1].min(), 1, 2)


class PathTests(unittest.TestCase):
    def test_a_round_closes_and_keeps_its_speed(self):
        points = [(0, 5, 0), (40, 5, 0), (40, 5, 40), (0, 5, 40)]
        places, ways = motion.follow(points, 0.1, 0.3, False)
        steps = np.linalg.norm(np.diff(places, axis=0), axis=1)
        np.testing.assert_allclose(steps, 0.1, atol=1e-6)
        self.assertLess(np.linalg.norm(places[0] - places[-1]), 0.5)
        np.testing.assert_allclose(np.linalg.norm(ways, axis=1), 1)
        for point in points:
            self.assertLess(np.linalg.norm(places - point, axis=1).min(), 0.4)

    def test_a_bird_flies_the_path_its_properties_name(self):
        body = bytearray(0x100)
        struct.pack_into('<If', body, 0x10, 0x20, 0.2)
        struct.pack_into('<I', body, 0x24, 0x40)
        struct.pack_into('<H', body, 0x34, 3)
        struct.pack_into('<12f', body, 0x40, 0, 9, 0, 0, 30, 9, 0, 0, 0, 9, 30, 0)
        start = np.eye(4)
        start[3, :3] = 100, 9, 100
        file, bird = types.SimpleNamespace(data=bytes(body)), moby('PathAnimal', data=0x10, matrix=start)
        frames, rate = motion.track(file, bird, False)
        world = np.tile(np.eye(4), (len(frames), 1, 1))
        world[:, :3] = frames
        found = world.transpose(0, 2, 1) @ start
        self.assertLess(np.linalg.norm(found[0, 3, :3] - (0, 9, 0)), 1)
        self.assertAlmostEqual(np.linalg.norm(found[1, 3, :3] - found[0, 3, :3]) * rate, 0.2 * motion.TICKS, 1)
        self.assertIsNone(motion.track(file, bird, True))

    def test_a_pickup_turns_about_the_way_up_wherever_it_leans(self):
        lean = np.eye(4)
        lean[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        lean[3, :3] = 1, 2, 3
        frames, rate = motion.track(None, moby('TitaniumBolt', matrix=lean), False)
        self.assertAlmostEqual(len(frames) / rate, 2)
        world = np.tile(np.eye(4), (len(frames), 1, 1))
        world[:, :3] = frames
        found = world.transpose(0, 2, 1) @ lean
        np.testing.assert_allclose(found[:, 0, :3], np.tile([0, 1, 0], (len(frames), 1)), atol=1e-12)
        np.testing.assert_allclose(found[:, 3, :3], np.tile([1, 2, 3], (len(frames), 1)), atol=1e-12)


class PackedTests(unittest.TestCase):
    def test_the_layout_the_shader_reads(self):
        part = dict(positions=np.array([[1.0, 0, 0], [0, 2, 0]]), normals=np.array([[0.0, 1, 0]] * 2),
                    joints=np.array([[0, 1], [1, 0]]), weights=np.array([[56, 200], [256, 0]]))
        moves = level_motion.Motion(part, 3, 2)
        frames = np.tile(np.eye(3, 4), (4, 2, 1, 1))
        frames[2, 1, 0, 3] = 5
        moves.clip('walk', frames, 30)
        moves.play(1, 'walk', 0.5)
        moves.track(2, np.tile(np.eye(3, 4), (2, 1, 1)), 10)
        found = moves.packed()
        texels = found['texels']
        self.assertEqual((found['instances'], found['joints'], len(texels)), (3, 2, 3 * 2 + 2 * 4 + 4 * 2 * 3 + 2 * 3))
        self.assertEqual(texels[2].tolist(), [14, 4, 30, 2])              # instance 1: its clip
        self.assertEqual(texels[5].tolist(), [38, 2, 10, 0])              # instance 2: its track
        self.assertEqual(texels[6 + 2].tolist(), [1 * 512 + 200, 56, 0, 0])   # the heaviest joint first
        self.assertEqual(texels[14 + 2 * 6 + 3].tolist(), [1, 0, 0, 5])   # frame 2, joint 1, first row
        low, high = moves.bounds()
        self.assertTrue((low <= 0).all() and high[0] >= 1 + 5 * 200 / 256 and high[1] >= 2)

    def test_a_palette_must_fit_the_skeleton(self):
        part = dict(positions=np.zeros((1, 3)), normals=np.zeros((1, 3)), joints=np.zeros((1, 1), int), weights=np.full((1, 1), 256))
        with self.assertRaises(ValueError):
            level_motion.Motion(part, 1, 2).clip('x', np.zeros((1, 3, 3, 4)), 30)

    def test_the_level_shader_moves_models(self):
        self.assertIn(level_motion.VERTEX, vertex_lit.VERTEX)
        self.assertLessEqual({'uSlide', *level_motion.UNIFORMS}, set(vertex_lit.UNIFORMS))


class TrackTests(unittest.TestCase):
    def test_a_track_is_read_again_as_the_shader_mixes_it(self):
        from nwo.levels import level_motion
        part = dict(positions=np.zeros((3, 3)), normals=np.zeros((3, 3)), joints=None)
        moves = level_motion.Motion(part, 3)
        steps = np.tile(np.eye(3, 4), (2, 1, 1))
        steps[1, 0, 3] = 4.0
        moves.track(1, steps, 1.0)
        motion = dict(tracks=level_motion._tracks(moves.packed()['texels'], 3))
        self.assertIsNone(level_motion.track_matrix(motion, 0, 0.5))
        self.assertIsNone(level_motion.track_matrix(None, 1, 0.5))
        self.assertEqual([level_motion.track_matrix(motion, 1, t)[0, 3] for t in (0, 0.25, 1, 1.5, 2)], [0, 1, 4, 2, 0])


if __name__ == '__main__':
    unittest.main()
