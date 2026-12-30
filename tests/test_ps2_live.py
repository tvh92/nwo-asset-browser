"""What a running PS2 level makes: the emulator, the recording and its drawing on built data, and one level of the real disc.

The real-disc test reads RAC1_ISO and skips without it.
"""
import os
from pathlib import Path
import struct
import unittest
from unittest import mock

import numpy as np

from nwo.games.ps2 import ee, live, runtime
from nwo.levels import live_effects

ISO = os.environ.get('RAC1_ISO', '')
JR_RA = 0x03E00008


def machine(*code, at=0x100000):
    made = ee.EE()
    struct.pack_into(f'<{len(code)}I', made.ram, at, *code)
    return made


def vector(fn, fd, fs, ft, lanes=0xE):
    """A macro-mode vector instruction."""
    return 18 << 26 | 1 << 25 | lanes << 21 | ft << 16 | fs << 11 | fd << 6 | fn


class EmulatorTests(unittest.TestCase):
    def test_a_function_returns_its_sum(self):
        run = machine(0x00851021, JR_RA, 0x24420005)   # addu v0,a0,a1; jr ra; addiu v0,v0,5 in the delay slot
        self.assertEqual(run.call(0x100000, 30, 7), 42)

    def test_a_loop_ends(self):
        run = machine(0x24020000, 0x24420003, 0x2484FFFF, 0x1480FFFD, 0, JR_RA, 0)
        self.assertEqual(run.call(0x100000, 10), 30)

    def test_a_hook_replaces_a_function(self):
        run = machine(0x08040100, 0)   # j 0x100400
        run.hook(0x100400, lambda e: e.r[4] * 2)
        self.assertEqual(run.call(0x100000, 21), 42)

    def test_the_sign_flags_of_a_vector_reach_cfc2(self):
        """The games' collision test reads them; without them nothing stands on the ground."""
        run = machine(vector(44, 3, 1, 2), 0, 0, 0, 0, 0x48428800, JR_RA, 0)   # vsub.xyz vf3,vf1,vf2 ... cfc2 v0,vi17
        run.v[4:8], run.v[8:12] = [1.0, 5.0, 2.0, 0.0], [4.0, 5.0, 9.0, 0.0]
        self.assertEqual(run.call(0x100000), 0x80 | 0x20 | 0x04)   # x and z below 0, y 0

    def test_bits_survive_a_float_register(self):
        for bits in (0x3F800000, 0x80000000, 0x7FFFFFFF, 0xFF800001, 0x00800000):
            self.assertEqual(ee.to_bits(ee.to_float(bits)), bits)


class PlacementTests(unittest.TestCase):
    def test_an_objects_matrix_gives_its_place(self):
        rng = np.random.default_rng(3)
        world = rng.normal(size=(4, 4))
        place = np.eye(4)
        place[:3, :3], place[3, :3] = rng.normal(size=(3, 3)), (10, 20, 30)
        self.assertTrue(np.allclose(runtime._placed(place @ world, world), place[:, :3]))

    def test_functions_are_found_without_their_addresses(self):
        body = [0x3C010000 + i * 0x10000 & 0x3C1F0000 | i for i in range(70)] + [0x0C000000 | 0x1234, 0x00851021]
        moved = [w ^ 0x55 if w >> 26 in (3, 15) else w for w in body]
        key = lambda code: runtime._masked(np.array(code, np.uint32)).tolist()
        self.assertEqual(key(body), key(moved))


def frame(shift=0.0, u=0.0, count=6):
    positions = np.arange(count * 3, dtype=np.float32).reshape(-1, 3) + shift
    return dict(positions=positions, uvs=np.full((count, 2), u, np.float32), colours=np.full((count, 4), 128, np.uint8),
                runs=[('a', 0x44, (0, 0), 0x60, 0, count)], particles=None, lights=[], objects=[])


class LoopTests(unittest.TestCase):
    def test_the_end_leads_into_the_start(self):
        frames = [frame(float(i)) for i in range(20)]
        looped = live.loop(frames, blended=4)
        self.assertEqual(len(looped), 16)
        self.assertEqual(looped[0]['positions'][0, 0], 4.0)
        self.assertLess(abs(looped[-1]['positions'][0, 0] - looped[0]['positions'][0, 0]), 5.0)

    def test_a_scrolled_texture_blends_over_whole_repeats(self):
        mixed = live._toward(frame(u=3.25), frame(u=0.25), 0.5)
        self.assertTrue(np.allclose(mixed['uvs'], 3.25))

    def test_other_runs_stay_as_they_are(self):
        self.assertIs(live._toward(frame(), frame(count=9), 0.5)['positions'].shape[0], 6)

    def test_few_frames_are_kept(self):
        self.assertEqual(len(live.loop([frame()] * 5)), 5)


class DrawingTests(unittest.TestCase):
    def test_blends(self):
        over, factor, away = live_effects.blend(0x44)          # (source - picture) x alpha + picture
        self.assertEqual((over, factor, away), ((0.0, 1.0, 1.0, -1.0), -1.0, False))
        self.assertEqual(live_effects.blend(0x48)[0], (0.0, 1.0, 1.0, 0.0))           # adds
        self.assertEqual(live_effects.blend(0x4064)[1], 0.5)                          # a fixed factor
        shares, _factor, away = live_effects.blend(0x8062)     # picture - source x factor
        self.assertEqual((shares, away), ((0.0, -1.0, 1.0, 0.0), True))

    def particles(self, **values):
        base = dict(kind=0, texture=5, blend=0x44, colour=(128,) * 4, colour_end=(128,) * 4, turn=0.0, near=0.0, far=100.0, size=1.0,
                    position=(0, 0, 10), end=(0, 0, 0), width=0.0, width_end=0.0)
        rows = {k: np.array([v]) for k, v in dict(base, **values).items()}
        return dict(rows, colour=rows['colour'].astype(np.uint8), colour_end=rows['colour_end'].astype(np.uint8))

    def quads(self, **values):
        return live_effects.particle_quads(self.particles(**values), {5: (0.0, 0.0, 1 / 16)}, (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.001)

    def test_large_and_small_pictures_share_a_sheet(self):
        pictures = {i: np.full((64 if i % 5 == 0 else 32,) * 2 + (4,), i, np.uint8) for i in range(85)}
        sheet, places = live_effects.atlas(pictures)
        self.assertEqual(set(places), set(pictures))
        for i, (u, v, side) in places.items():
            row, column, size = (int(x * len(sheet)) for x in (v, u, side))
            np.testing.assert_array_equal(sheet[row:row + size, column:column + size], pictures[i])
        wide = live_effects.particle_quads(self.particles(), {5: places[5]}, (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), 0.001)[1]
        self.assertAlmostEqual(float(np.ptp(wide[0, :, 0])), 1 / 8, places=2)

    def test_a_sprite_faces_the_camera_around_its_place(self):
        corners, _uvs, colours = self.quads()
        self.assertTrue(np.allclose(corners[0].mean(axis=0), (0, 0, 10)))
        self.assertTrue(np.allclose(corners[0, :, 2], 10))
        self.assertAlmostEqual(float(corners[0, 0, 0]), 10 / 10.5, places=5)
        self.assertEqual(colours[0, 0, 3], 128)

    def test_particles_outside_their_range_are_left_out(self):
        self.assertIsNone(self.quads(far=5.0))
        self.assertIsNone(self.quads(near=20.0))
        self.assertIsNone(self.quads(texture=9))

    def test_a_flat_one_lies_in_the_ground(self):
        corners, _uvs, _colours = self.quads(kind=1)
        self.assertTrue(np.allclose(corners[0, :, 1], 0))
        self.assertAlmostEqual(float(np.linalg.norm(corners[0, 0] - corners[0, 3])), 1.0, places=5)

    def test_picked_columns_are_laid_out_in_rows(self):
        turned = dict(frame(), positions=frame()['positions'][:, [1, 2, 0]])
        self.assertTrue(live_effects.in_rows(turned)['positions'].flags['C_CONTIGUOUS'])


class DiscTests(unittest.TestCase):
    def setUp(self):
        if not Path(ISO or '\0').is_file():
            self.skipTest('RAC1_ISO is not set')

    def test_aridia_runs(self):
        """A few frames of the third level: Ratchet stands and its emitters work; its swamp, which is drawn from the disc, is left out."""
        messages = []
        with mock.patch.multiple(live, SETTLE=1, BLENDED=2, FRAMES=4):
            live.record(ISO, 2, messages.append)
        self.assertEqual(messages[-1][0], 'done', messages[-1][:2])
        last = messages[-1][1][-1]
        self.assertGreater(len(last['runs']), 0)
        self.assertLess(max(np.ptp(last['positions'][first:first + count], axis=0).max() for *_state, first, count in last['runs']), 50)
        self.assertGreater(len(last['particles']['kind']), 100)
        self.assertTrue({run[0] for run in last['runs'] if run[0]} <= {k for m in messages if m[0] == 'frame' for k in m[2]})


if __name__ == '__main__':
    unittest.main()
