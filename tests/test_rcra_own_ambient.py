"""A forward program's own light for Blender (nwo.games.rcra.own_ambient): the amoeboids' slime."""
import os
import unittest
from pathlib import Path

import numpy as np

from nwo.games.rcra import own_ambient as O

MATERIAL = 'material/characters/enemy/enm_amoeboid_large/enm_amoeboid_large.material'


class IrradianceTests(unittest.TestCase):
    def test_uniform_light(self):
        first, *rest = O.irradiance_coefficients(np.ones((64, 128, 3)) * (0.5, 1.0, 2.0))
        np.testing.assert_allclose(first, (0.5, 1.0, 2.0), rtol=1e-3)
        np.testing.assert_allclose(rest, np.zeros((8, 3)), atol=1e-3)

    def test_light_from_one_side(self):
        """A lobe 1 + x around Blender's +X, the middle column of an equirectangular image, keeps two thirds of its x."""
        h, w = 64, 128
        latitude, longitude = ((np.arange(h) + 0.5) / h - 0.5) * np.pi, ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
        x = np.cos(latitude)[:, None] * np.cos(longitude)[None]
        got = O.irradiance_coefficients(np.repeat((1.0 + x)[..., None], 3, 2))
        np.testing.assert_allclose([row[0] for row in got], [1, 2 / 3, 0, 0, 0, 0, 0, 0, 0], atol=2e-3)


class ShortNormalTests(unittest.TestCase):
    def test_short_normal_is_a_wider_dimmer_lobe(self):
        alpha, length = 0.07, 0.96
        cosine = np.linspace(0.6, 1.0, 50)
        wide = np.sqrt(1.0 - length ** 2 * (1.0 - alpha ** 2))
        short = alpha ** 2 / ((length * cosine) ** 2 * (alpha ** 2 - 1.0) + 1.0) ** 2
        lobe = wide ** 2 / (cosine ** 2 * (wide ** 2 - 1.0) + 1.0) ** 2
        np.testing.assert_allclose(short, lobe * (alpha / wide) ** 2, rtol=1e-9)


@unittest.skipUnless(os.environ.get('RCRA_GAME'), 'RCRA_GAME is not set')
class AmoeboidTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        from nwo.games.rcra import blender_export, source
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.source = source.RcraSource(os.environ['RCRA_GAME'], cls.folder.name)
        cls.entry = blender_export.material_entry(cls.source, MATERIAL, Path(cls.folder.name))

    def test_entry_draws_the_programs_own_light(self):
        self.assertAlmostEqual(1.0 / self.entry['own_ambient']['base_scale'], 1.08, places=5)
        self.assertIn(O.NOTE, self.entry['limitations'])
        self.assertFalse([x for x in self.entry['limitations'] if 'draws the unlit colour alone' in x])
        recipe = self.entry['recipe']
        self.assertIn('extra.0', recipe['terms'])
        self.assertNotEqual(recipe['nodes'][recipe['terms']['f0.g']]['op'], 'const')

    def test_another_form_is_refused(self):
        from unittest import mock
        from nwo.games.rcra import surface
        from nwo.games.rcra.material import _graphs, _material_key
        key = _material_key(self.source, MATERIAL)
        path = list(_graphs(self.source, key))[0]
        graph = self.source.asset_data(next(k for k in self.source.resolve(path)
                                            if self.source.entries[k]['type'] == 'materialgraph'))
        ambient = surface.export_recipe(surface.forward_ambient(graph, self.source.asset_data(key)))
        with mock.patch.object(O, 'THROUGH', 0.5):
            self.assertIsInstance(O.ambient_scale(ambient, self.entry['recipe']), str)


if __name__ == '__main__':
    unittest.main()
