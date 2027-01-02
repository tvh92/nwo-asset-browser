"""The Model tab's Game vertex light (nwo.games.ps2.model_light, nwo.viewer.vertex_light) against the level's own sums
(nwo.games.ps2.world). The real-disc test reads RAC3_ISO and skips without it."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from nwo.games.ps2 import model_light, world
from nwo.games.ps2.mesh import AXES, to_y_up
from nwo.viewer import vertex_light

SETS = np.zeros((16, 4, 4))
SETS[0] = [(0.96, 0.97, 0.82, 0.0), (-0.70710678, 0, -0.70710678, 0), (0.3, 0.29, 0.22, -0.33), (0.6, 0, -0.8, 0)]


def summed(light, normals, colour, use):
    """The vertex program's sum, for normals in the model's axes, Y up."""
    total = np.full((len(normals), 3), colour, np.float64)
    for shade, way in light:
        facing = -(normals @ np.array(way))
        share = 32 * np.maximum(facing, 0) if use == model_light.METAL else 128 * np.maximum(facing, facing * shade[3])
        total += np.floor(share[:, None] * np.array(shade[:3]))
    return total % 256 if use == model_light.METAL else np.clip(total, 0, 255)


class LightTests(unittest.TestCase):
    def setUp(self):
        normals = np.random.default_rng(1).normal(size=(200, 3))
        self.normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
        self.columns = np.eye(4)
        self.columns[:3, :3] = turn * 2.5

    def test_the_lights_in_the_models_axes_give_the_levels_bytes(self):
        light = model_light._lights(SETS, 0, self.columns)
        for use, metal in ((model_light.LIT, None), (model_light.METAL, np.ones(200, bool))):
            expected = world.lit_moby(self.normals, self.columns, 0, (81, 82, 74), SETS, metal)[:, :3]
            colour = world.METAL_GREY if use == model_light.METAL else (81, 82, 74)
            self.assertLessEqual(np.abs(summed(light, to_y_up(self.normals), colour, use) - expected).max(), 1)   # a sum on a whole number

    def test_what_no_level_places_takes_the_usual_colour_of_set_0(self):
        placed = SimpleNamespace(numbers=np.arange(5), select=np.array([0, 1, 0, 1, 1]), colours=np.array([(1, 2, 3), (9, 9, 9), (1, 2, 3), (9, 9, 9), (9, 9, 9)]))
        self.assertEqual(model_light._usual(placed), (1, 2, 3))
        self.assertEqual(model_light._usual(SimpleNamespace(numbers=())), model_light.SHARED)

    def test_the_metal_layer_is_left_out_of_the_other_lightings(self):
        batches = [(0, 0, 5), (1, 5, 5)]
        view = SimpleNamespace(GAME_LIGHT='g', lighting='g', _mode='Shaded', _payload=dict(game_light={}, textures={0: {}, 1: dict(metal_layer=True)}))
        self.assertEqual(vertex_light.visible(view, batches), batches[:1])     # no light to draw it with
        view._payload['game_light'] = dict(lights=[])
        self.assertEqual(vertex_light.visible(view, batches), batches)
        view.lighting = 'Viewer rig'
        self.assertEqual(vertex_light.visible(view, batches), batches[:1])
        self.assertEqual(vertex_light.visible(view, batches[1:]), batches[1:])  # the layer's own look

    def test_the_picture_has_the_vertex_colour(self):
        try:
            import tkinter as tk
            from nwo.app.thumbnails import thumbnail_viewport_class
            root = tk.Tk()
        except Exception as error:
            self.skipTest(f'no window: {error}')
        try:
            view = thumbnail_viewport_class()(root, 64)
            view.place(x=0, y=0, width=64, height=64)
            root.update()
            if view._context_error or view._shading is None:
                self.skipTest('no OpenGL')
            normal = np.array([0.6, 0.0, 0.8])   # in the payload's axes (x, -z, y): Y up (0.6, 0.8, 0)
            light = model_light._lights(SETS, 0, None)
            payload = dict(vertices=[(-9, 0, -9), (9, 0, -9), (0, 0, 12)], triangles=[(0, 1, 2)], normals=[tuple(normal)] * 3, uvs=[(0, 0)] * 3,
                           batches=[(0, 0, 1)], textures={0: {}}, game_light=dict(lights=light, sphere=None),
                           vertex_colours=np.tile(np.array([30, 40, 20, model_light.LIT], np.uint8), (3, 1)))
            view.lighting = view.GAME_LIGHT
            self.assertTrue(view.set_mesh(payload))
            view.set_mode('Shaded')
            frame = np.frombuffer(view.read_frame(), np.uint8).reshape(64, 64, 4)
            self.assertIsNone(view.shading_error)
            expected = np.minimum(summed(light, np.array([[0.6, 0.8, 0.0]]), (30, 40, 20), model_light.LIT)[0] / 128, 1) * 255
            self.assertLessEqual(np.abs(frame[32, 32, :3] - expected).max(), 2)
        finally:
            root.destroy()


@unittest.skipUnless(os.environ.get('RAC3_ISO'), 'RAC3_ISO is not set')
class DiscTests(unittest.TestCase):
    def test_a_placed_class_gets_its_first_placements_light_and_its_metal_layer(self):
        from nwo.viewer.loader import SourcePreviewLoader
        loader = SourcePreviewLoader()
        iso = os.environ['RAC3_ISO']
        with loader.lock:
            source = loader._ensure_archive(iso)
        key = next(k for k in source.ids_of_type('model') if source.entries[k]['path'] == 'mobys/6306_Mecha-Tyhrranoid')
        with tempfile.TemporaryDirectory() as folder:
            payload = loader.load(iso, key, 'mobys/6306_Mecha-Tyhrranoid', output_root=Path(folder), defer_animation=True)
            self.assertTrue(payload['game_light']['placed'])
            uses = payload['vertex_colours'][:, 3]
            self.assertTrue((uses == model_light.METAL).any() and (uses == model_light.LIT).any())
            metal = {i for i, entry in payload['textures'].items() if entry.get('metal_layer')}
            self.assertTrue(metal & {b[0] for b in payload['batches']})
            level = source.level(1)
            lit = world.World(level)
            placed = lit.mobys()
            first = int(np.flatnonzero(placed.numbers == 6306)[0])
            colour, way = payload['game_light']['lights'][0]
            np.testing.assert_allclose(colour, lit.sets[placed.select[first] & 15][0], atol=1e-6)
            turned = placed.columns[first][:3, :3] / np.linalg.norm(placed.columns[first][:3, :3], axis=1, keepdims=True)
            np.testing.assert_allclose(way, (turned @ lit.sets[placed.select[first] & 15][1][:3])[list(AXES)], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
