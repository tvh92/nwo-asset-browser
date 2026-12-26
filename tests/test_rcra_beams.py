"""Rift Apart beam quads: the particle tail's length limits, and beams lying along the tail with their width across it."""
import struct
import unittest

import numpy as np

from nwo.games.rcra import beams, particles, vfx
from tests.test_rcra_vfx import effect


def quad(**values):
    return dict(dict(centre=(1.0, 0.0, 0.0), tail=(0.0, 0.0, -2.0), scale=(0.5, 3.0, 1.0), size=(1.0, 1.0, 1.0),
                     pivot=(0.5, 0.0), angle=0.0), **values)


def placed(mesh, eye):
    """The corners as rcra_glsl.BILLBOARD_VERTEX draws them, in the mesh's own space."""
    out = []
    for p, d, b in zip(mesh['positions'], mesh['tangents'], mesh['billboard']):
        side = np.cross(np.asarray(eye) - p, d)
        out.append(p + side / np.linalg.norm(side) * b[0])
    return np.array(out)


class TailTests(unittest.TestCase):
    def test_tail_points_back_and_keeps_its_limits(self):
        step = np.array([0.0, 0.0, 0.1])
        np.testing.assert_allclose(particles.step_tail(np.zeros(3), step, (0.0, 10.0)), (0, 0, -0.1))
        np.testing.assert_allclose(particles.step_tail(np.zeros(3), step, (0.5, 10.0)), (0, 0, -0.5))     # shortest
        np.testing.assert_allclose(particles.step_tail(np.array([0.0, 0.0, -0.95]), step, (0.0, 1.0)), (0, 0, -1.0))
        np.testing.assert_array_equal(particles.step_tail(np.zeros(3), np.zeros(3), (0.5, 1.0)), np.zeros(3))

    def test_replayed_particles_carry_a_tail(self):
        """Speed 2 along +Z for up to 0.5 s: the tail is the path so far, up to the emitter's longest."""
        curves = [dict(hash=0, scale=1.0, keys=[dict(base=(v, v, v), time=0.0, range=(0, 0, 0), mode=1.0)])
                  for v in (0.0, 1.0, 20.0, 0.5, 2.0)]
        slots = dict.fromkeys(vfx.EMITTER_CURVES, 0)
        slots.update(rate=2, life=3, speed=4, velocity=1, shape_scales=1, size_at_spawn=1, scales=1, luminance=1, color=1,
                     alpha=1)
        emitter = dict(index=0, rotation=(1, 0, 0, 0, 1, 0, 0, 0, 1), position=(0.0, 0.0, 0.0),
                       curves={k: (v, 0) for k, v in slots.items()}, rates=dict.fromkeys(vfx.EMITTER_CURVES, 0.0),
                       accel_direction=(0.0, 0.0, 0.0), gravity=0.0, drag=0.0, lifetime=0.0, rotation_range=(0, 0, 0),
                       rotation_base=(0, 0, 0), shape=0, max_alive=8192, tail_length=(0.0, 0.3))
        live, _notes = particles.simulate(dict(curves=curves, shapes=[]), emitter, np.eye(3))
        self.assertGreater(len(live), 5)
        for p in live:
            np.testing.assert_allclose(p['tail'], (0, 0, -min(p['position'][2], 0.3)), atol=1e-9)

    def test_decoded_fields(self):
        data = bytearray(effect()[0])
        decoded = vfx.decode_effect(bytes(data))
        self.assertEqual(decoded['nodes'][0]['quad_style'], 'quad')
        for record, offset, form, values in ((decoded['nodes'][0]['raw'], 0x5C, '<2f', (0.5, -0.25)),
                                             (decoded['nodes'][0]['raw'], 0x17D, '<B', (1,)),
                                             (decoded['emitters'][0]['raw'], 0x78, '<2f', (0.25, 1.5))):
            struct.pack_into(form, data, bytes(data).index(record[:0x5C]) + offset, *values)
        decoded = vfx.decode_effect(bytes(data))
        self.assertEqual((decoded['nodes'][0]['quad_style'], decoded['nodes'][0]['pivot']), ('beam', (0.5, -0.25)))
        self.assertEqual(decoded['emitters'][0]['tail_length'], (0.25, 1.5))


class BeamTests(unittest.TestCase):
    def test_beam_lies_along_its_tail(self):
        """Pivot 0.5: from the particle to one tail times the width (2 x 3), 0.5 wide across, facing the eye."""
        mesh = beams.beam_mesh([quad()])
        for eye, across in (((1.0, -9.0, 0.0), 0), ((9.0, 0.0, 0.0), 1)):
            corners = placed(mesh, eye)
            np.testing.assert_allclose(corners[:, 2], (0, -6, -6, 0), atol=1e-12)
            self.assertAlmostEqual(np.ptp(corners[:, across]), 0.5)
            self.assertAlmostEqual(np.ptp(corners[:, 1 - across]), 0.0)
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            self.assertGreater(normal @ (np.asarray(eye) - corners[0]), 0)
        self.assertAlmostEqual(beams.facing_size(mesh), 6.0)

    def test_rotation_turns_the_texture_only(self):
        still, turned = beams.beam_mesh([quad()]), beams.beam_mesh([quad(angle=np.pi / 2)])
        np.testing.assert_allclose(turned['positions'], still['positions'])
        np.testing.assert_allclose(turned['billboard'][:, 0], still['billboard'][:, 0])
        np.testing.assert_allclose(still['uv0'], [(0, 0), (1, 0), (1, 1), (0, 1)])   # row 0 (stored 1) at +width
        np.testing.assert_allclose(turned['uv0'], [(0, 1), (0, 0), (1, 0), (1, 1)], atol=1e-12)
        np.testing.assert_allclose(turned['billboard'][0], (-0.25, 0, 1, beams.BEAM_CODE), atol=1e-12)

    def test_negative_size_mirrors_and_no_tail_has_no_area(self):
        mirrored = beams.beam_mesh([quad(size=(-1.0, 1.0, 1.0))])
        np.testing.assert_allclose(mirrored['positions'], beams.beam_mesh([quad()])['positions'])
        np.testing.assert_allclose(mirrored['uv0'], [(1, 0), (0, 0), (0, 1), (1, 1)])
        self.assertEqual(set(mirrored['tangent_signs'].tolist()), {-1.0})
        empty = beams.beam_mesh([quad(tail=(0.0, 0.0, 0.0))])
        self.assertEqual(beams.facing_size(empty), 0.0)

    def test_size_of_other_facing_quads(self):
        from nwo.games.rcra import effects
        mesh = effects.quad_mesh([dict(centre=(0, 0, 0), size=(4.0, 1.0), angle=0.0)], 'camera')
        self.assertAlmostEqual(beams.facing_size(mesh), 4.0)


if __name__ == '__main__':
    unittest.main()
