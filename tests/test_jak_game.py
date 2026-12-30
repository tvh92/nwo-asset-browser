"""Jak and Daxter's game record and source: detection, errors, stable names, static models and textures.

Built level files stand in for an install. The real-file tests read JAK1_OPENGOAL, the data folder of Jak 1 in an OpenGOAL
install (<install>/active/jak1/data), and JAK2_OPENGOAL, that of Jak II, and skip without them.
"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from nwo import games
from nwo.games import JAK1, JAK2
from nwo.games import jak_game
from nwo.games.jak import art, composed, hooks, source as jak_source
from nwo.games.jak.inspect import main as inspect_main
from tests.test_jak_fr3 import MODE, count, level, zstd

DATA, DATA_2 = os.environ.get('JAK1_OPENGOAL'), os.environ.get('JAK2_OPENGOAL')


def install(root, files=None, game='jak1'):
    """<root>/active/<game>/data with the level files {name: unpacked bytes}; the data folder."""
    data = Path(root) / 'active' / game / 'data'
    folder = data / 'out' / game / 'fr3'
    folder.mkdir(parents=True)
    for name, blob in (files or {'GAME': level(), 'VI1': level()}).items():
        (folder / f'{name}.fr3').write_bytes(count(len(blob)) + zstd.compress(blob) if zstd else b'')
    return data


class Temporary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class DetectionTests(Temporary):
    def test_the_data_folder_and_the_folders_above_it(self):
        data = install(self.root)
        for folder in (data, data.parent, self.root):
            self.assertIs(games.detect(folder), JAK1)
            self.assertEqual(jak_game.data_folder(folder), data)

    def test_an_install_without_the_game_says_to_install_it(self):
        (self.root / 'active' / 'jak1' / 'data' / 'goal_src' / 'jak1').mkdir(parents=True)
        for folder in (self.root, self.root / 'active' / 'jak1' / 'data'):
            with self.assertRaisesRegex(ValueError, 'Install the game in OpenGOAL first'):
                games.detect(folder)

    def test_another_jak_game_is_named(self):
        folder = self.root / 'out' / 'jak3' / 'fr3'
        folder.mkdir(parents=True)
        (folder / 'GAME.fr3').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'Jak 3'):
            games.detect(self.root)

    def test_jak_2_is_found_beside_jak_1(self):
        data = install(self.root, game='jak2')
        for folder in (data, data.parent, self.root):
            self.assertIs(games.detect(folder), JAK2)
        first = install(self.root)
        self.assertIs(games.detect(self.root), JAK1)      # an install with both opens the first
        self.assertIs(games.detect(first), JAK1)
        self.assertIs(games.detect(data), JAK2)

    def test_other_folders_are_left_alone(self):
        self.assertIsNone(jak_game.data_folder(self.root))
        self.assertIsNone(jak_game.problem(self.root))
        with self.assertRaisesRegex(ValueError, 'OpenGOAL'):   # the general message says where Jak's data is
            games.detect(self.root)


class RecordTests(unittest.TestCase):
    def test_capabilities(self):
        self.assertEqual(JAK1.capabilities, {'models', 'textures', 'levels'})
        self.assertFalse(JAK1.has_animation_library())
        self.assertTrue(JAK1.own_levels)
        self.assertEqual(JAK2.capabilities, {'models', 'textures'})

    def test_output_never_goes_into_the_install(self):
        with patch('nwo.games.base.documents_folder', return_value=Path('/documents')):
            self.assertEqual(JAK1.default_output('/games/OpenGOAL/active/jak1/data'),
                             Path('/documents') / 'NWO Asset Browser' / 'Jak and Daxter Output')


class NameTests(unittest.TestCase):
    def test_levels_of_detail(self):
        for name, expected in (('babak-lod0', ('babak', 0)), ('babak-lod2', ('babak', 2)), ('door-geo', ('door', 0)),
                               ('balloonlurker-pilot-lod1', ('balloonlurker-pilot', 1)), ('crate', ('crate', 0))):
            self.assertEqual(jak_source.split_lod(name), expected)

    def test_copies_that_agree_are_one_entry(self):
        def scan(model, picture='a'):
            return dict(models=[['door', lod, lod, digest, True] for lod, digest in model],
                        textures=[['textures/p/wood', 0, 4, 4, picture]])
        index = jak_source.build_index({'a': scan([(0, 'x'), (1, 'y')]), 'b': scan([(0, 'x')]),
                                        'c': scan([(0, 'z')], 'other'), 'd': scan([(1, 'y')])})
        self.assertEqual([(m['path'], m['levels'], [row[:2] for row in m['lods']]) for m in index['models']],
                         [('models/door', ['a', 'b', 'd'], [[0, 'a'], [1, 'a']]), ('models/door@c', ['c'], [[0, 'c']])])
        self.assertEqual([(t['path'], t['levels']) for t in index['textures']],
                         [('textures/p/wood', ['a', 'b', 'd']), ('textures/p/wood@c', ['c'])])


@unittest.skipUnless(zstd, 'no zstd')
class SourceTests(Temporary):
    def open(self, files=None):
        data = install(self.root / 'install', files)
        source = jak_source.JakSource(data, self.root / 'out', cache_dir=self.root / 'cache')
        self.addCleanup(source.close)
        return source

    def test_lists(self):
        source = self.open({'GAME': level(), 'VI1': level(), 'test-zone': level()})
        self.assertEqual(source.type_counts(), {'model': 1, 'texture': 1})
        self.assertEqual(hooks.level_paths(source), ['levels/VI1'])   # not the common file, not OpenGOAL's own level
        self.assertEqual(hooks.texture_paths(source), ['textures/vi1-pris/grass'])
        rows = hooks.list_models(source)
        self.assertEqual([(r.archive_path, r.no_geometry) for r in rows], [('models/crate', False)])

    def test_a_character_at_rest(self):
        source = self.open()
        key = source.resolve('models/crate')[0]
        decoded, data = hooks.decode_model(source, key, 'models/crate', True)
        self.assertEqual((decoded['joint_count'], decoded['index_count'], len(data) % 64), (0, 12, 0))
        self.assertEqual([lod['meshes'] for lod in decoded['looks'][0]['lods']], [[0]])
        mesh = decoded['meshes'][0]
        np.testing.assert_allclose(mesh['positions'].max(axis=0) * 4096, [1, 1, 0])
        self.assertEqual(mesh['vertex_colour'].tolist(), [[1.0] * 4] * 4)   # 128 as stored is a whole
        material = decoded['materials'][0]
        self.assertEqual((material['name'], material['path']), ('grass', hooks.material_path('textures/vi1-pris/grass', MODE)))

    def test_the_preview_cuts_holes_but_not_a_shine(self):
        source = self.open()
        decoded, _data = hooks.decode_model(source, source.resolve('models/crate')[0], 'models/crate', False)
        entry = hooks.material_textures(source, decoded['materials'], {})[0]
        self.assertEqual(entry['_c']['width'], 2)
        self.assertNotIn('alpha_cut', entry)      # the crate has a shine: its alpha is how strong that is
        cut = dict(decoded['materials'][0], path=hooks.material_path('textures/vi1-pris/grass', MODE, cut=True))
        self.assertEqual(hooks.material_textures(source, [cut], {})[0]['alpha_cut'], hooks.CUT_BELOW)
        self.assertEqual(hooks.model_texture_list(source, decoded['materials'])[0]['path'], 'textures/vi1-pris/grass')
        self.assertEqual(hooks.material_rules(source, decoded['materials'])[decoded['materials'][0]['path']]['rule_kind'], 'jak preview')

    def test_which_effects_cut_holes(self):
        shiny, plain = SimpleNamespace(envmap=True), SimpleNamespace(envmap=False)
        first, second = SimpleNamespace(game='jak1'), SimpleNamespace(game='jak2', art=SimpleNamespace(
            effects={'foe': [art.Effect(solid, None, False) for solid in (True, False, False)]}))
        self.assertEqual([hooks.cuts(first, 'foe', 0, e) for e in (shiny, plain)], [False, True])
        self.assertEqual([hooks.cuts(second, 'foe', n, e) for n, e in ((0, plain), (1, plain), (2, shiny))], [False, True, False])
        self.assertFalse(hooks.cuts(second, 'unknown', 0, plain))     # without its art group

    def test_the_vertex_colours_reach_the_view_except_on_decals(self):
        from nwo.viewer.loader import mesh_payload
        source = self.open()
        decoded, _data = hooks.decode_model(source, source.resolve('models/crate')[0], 'models/crate', True)
        self.assertEqual(np.unique(mesh_payload(decoded, 'Highest', 0)['vertex_colours']).tolist(), [128])   # as stored
        decal = 1 << 28   # the bit says that the vertex colour counts
        for mode, tinted in ((MODE | decal, True), (MODE & ~decal, False)):
            material = dict(index=0, path=hooks.material_path('textures/vi1-pris/grass', mode))
            self.assertIs(hooks.material_textures(source, [material], {})[0]['vertex_tint'], tinted)

    def test_the_tint_comes_before_the_light(self):
        from nwo.viewer import vertex_tint
        vertex, fragment = vertex_tint.sources()
        self.assertIn('vVertexTint = aVertexTint * (255.0 / 128.0);', vertex)
        self.assertLess(fragment.index('c.rgb *= vVertexTint'), fragment.index(vertex_tint.BASE_COLOUR))

    def test_the_shine_has_a_texture_unit_of_its_own(self):
        import inspect
        import re
        from nwo.viewer import native_glsl, shading, vertex_tint
        from nwo.viewer.viewport import ModelViewport
        text = inspect.getsource(ModelViewport._apply_material)   # what it binds after the shine
        bound = {int(unit) for unit in re.findall(r'GL_TEXTURE0 *\+ *(\d+)', text)}
        bound |= {value for name, value in vars(shading).items() if name.endswith('_TEXTURE_UNIT')}
        self.assertNotIn(vertex_tint.SHINE_TEXTURE_UNIT, bound | {16, 17, *native_glsl.TEXTURE_UNITS})

    def test_a_shine_goes_through_its_material_path(self):
        path = hooks.material_path('textures/p/metal', MODE, shine=((128, 64, 0), 'textures/env/front-1'))
        self.assertEqual(hooks.shine_of(path), ((1.0, 0.5, 0.0), 'textures/env/front-1'))
        self.assertEqual(hooks._material(path)[0], 'textures/p/metal')
        for cut in (False, True):
            self.assertIsNone(hooks.shine_of(hooks.material_path('textures/p/metal', MODE, cut=cut)))

    def test_the_colour_of_a_shine(self):
        rows = [art.Effect(False, (-1e-5, 3.0, (255, 160, 0)), False), art.Effect(False, (0.0, 0.5, (128, 128, 128)), True),
                art.Effect(True, None, False)]
        source = SimpleNamespace(art=SimpleNamespace(effects={'foe': rows}))
        self.assertEqual([hooks.shine_colour(source, 'foe', n) for n in range(4)], [(191, 120, 0), (64, 64, 64), None, None])

    def test_textures_open_and_export(self):
        source = self.open()
        path = 'textures/vi1-pris/grass'
        self.assertEqual(source.picture(path).rgba().tolist(), [[[1, 2, 3, 255], [4, 5, 6, 0]]])
        header = hooks.texture_header(source, path)
        self.assertEqual((header['width'], header['height'], header['location']), (2, 1, 'GAME'))
        result = hooks.export_textures(source, [path], self.root / 'textures', {'texture', 'dds'})[0]
        self.assertIsNone(result['error'])
        self.assertEqual(Path(result['files'][0]).read_bytes(), bytes((1, 2, 3, 128, 4, 5, 6, 0)))   # as stored

    def test_the_index_is_kept_until_a_file_changes(self):
        source = self.open()
        with patch.object(jak_source.fr3, 'load', side_effect=AssertionError('read again')):
            jak_source.JakSource(source.root, self.root / 'out', cache_dir=self.root / 'cache').close()
        os.utime(source.files['VI1'], ns=(1, 1))
        with patch.object(jak_source, 'scan_level', wraps=jak_source.scan_level) as scan:
            jak_source.JakSource(source.root, self.root / 'out', cache_dir=self.root / 'cache').close()
        self.assertEqual(scan.call_count, 2)

    def test_an_unknown_version_is_named(self):
        data = install(self.root / 'new', {'GAME': level(version=45)})
        self.assertIs(games.detect(data), JAK1)
        with self.assertRaisesRegex(ValueError, r'GAME\.fr3 .* version 45\. This build reads version 44 \(OpenGOAL v0\.4\.3\)'):
            jak_source.JakSource(data, self.root / 'out', cache_dir=self.root / 'cache')

    def test_a_damaged_level_is_left_out_and_said(self):
        source = self.open({'GAME': level(), 'VI1': level(), 'bad': level()[:40]})
        self.assertEqual(source.levels, ['levels/VI1'])
        self.assertIn('bad.fr3 is left out', source.warnings[0])

    def test_the_inspector_writes_its_reports_outside_the_data(self):
        data = install(self.root / 'install')
        with patch('builtins.print'):
            self.assertEqual(inspect_main(['--game', str(data), '--output-root', str(self.root / 'report'), '--summary']), 0)
        self.assertTrue((self.root / 'report' / 'summary_jak1.json').is_file())
        with self.assertRaisesRegex(SystemExit, 'outside the game data'):
            inspect_main(['--game', str(data), '--output-root', str(data / 'report')])


class ComposedTests(unittest.TestCase):
    def test_the_gem_is_the_sum_of_its_layers(self):
        def flat(*colour, alpha=128):
            return np.tile(np.array((*colour, alpha), np.uint8), (4, 4, 1))
        picture = composed.gem([flat(10, 20, 0), flat(100, 100, 100), flat(200, 200, 250, alpha=64)], 0.3)
        self.assertEqual(picture.shape, (composed.GEM_SIZE, composed.GEM_SIZE, 4))
        self.assertEqual(np.unique(picture.reshape(-1, 4), axis=0).tolist(), [[130, 140, 135, 128]])

    def test_the_gem_loops(self):
        layers = [np.random.default_rng(i).integers(0, 128, (8, 8, 4), np.uint8) for i in range(3)]
        self.assertTrue((composed.gem(layers, 0) == composed.gem(layers, composed.GEM_TICKS / composed.TICKS)).all())
        self.assertFalse((composed.gem(layers, 0) == composed.gem(layers, 0.4)).all())


    def eye(self, state=composed.OPEN, right=False):
        iris, pupil = np.full((8, 8, 4), 128, np.uint8), np.zeros((8, 8, 4), np.uint8)
        iris[0, 0, :3], iris[1:, 1:, :3] = 250, (0, 0, 200)
        pupil[3:5, 3:5, 3] = 128                       # a black dot, see-through around it
        lid = np.full((8, 8, 4), 128, np.uint8)
        lid[:, :4, :3], lid[:, 4:, :3] = (90, 0, 0), (0, 90, 0)
        return composed.eye(iris, pupil, lid, state, right, 64)[..., :3]

    def test_an_eye(self):
        half = (0.0, 0.0, 0.0, 0.5, 0.5, 1.0)
        picture = self.eye(half)
        self.assertEqual([picture[y, x].tolist() for y, x in ((60, 4), (32, 32), (42, 42))], [[250] * 3, [0] * 3, [0, 0, 200]])
        self.assertEqual(self.eye((0.25, *half[1:]))[32, 48].tolist(), [0] * 3)      # looking aside
        shut = (0.0, 0.0, 1.0, *half[3:])
        self.assertEqual([self.eye(shut, right)[32, 8].tolist() for right in (False, True)], [[90, 0, 0], [0, 90, 0]])

    def test_eyes_at_rest_look_ahead_with_open_lids(self):
        left, right = composed.ahead(np.array([[[0.1, 0.2, 0.6, 0.9, 0.4, 1.0], [0.3, 0.2, 0.6, 0.8, 0.4, 1.0]]]))
        np.testing.assert_allclose(left, (-0.1, 0.2, 0, 0.9, 0.4, 1))
        np.testing.assert_allclose(right, (0.1, 0.2, 0, 0.8, 0.4, 1))


@unittest.skipUnless(DATA_2 and zstd, 'JAK2_OPENGOAL is not set')
class Jak2InstallTests(Temporary):
    def test_jak_has_his_skin_and_hair(self):
        source = jak_source.JakSource(DATA_2, self.root / 'out', cache_dir=self.root / 'cache', game='jak2')
        self.addCleanup(source.close)
        for name, wanted in (('jakb', {'jakbsmall-eyebrow', 'jakbsmall-face', 'jakbsmall-finger', 'jakbsmall-hair'}),
                             ('jak-highres', {'jakb-eyebrow', 'jakb-facelft', 'jakb-facert', 'jakb-hairtrans'}),
                             ('jak-highres-prison', {'jak-orig-arm-formorph', 'jak-orig-eyebrow-formorph', 'jak-orig-finger-formorph',
                                                     'jakb-facelft', 'jakb-facert', 'jakb-hairtrans'}),
                             ('darkjak-highres', {f'jakb-{part}-dark' for part in ('eyebrow', 'facelft', 'facert', 'hairtrans')})):
            decoded, _data = hooks.decode_model(source, source.resolve(f'models/{name}')[0], f'models/{name}', True)
            held = {m['path'].split('/')[2].split('@')[0] for m in decoded['materials'] if not m['path'].startswith('materials/untextured')}
            self.assertFalse(wanted - held, name)
            self.assertFalse([m for m in decoded['materials'] if m['path'].startswith('materials/untextured')], name)
            self.assertTrue(all(entry['_c'] for entry in hooks.material_textures(source, decoded['materials'], {}).values()), name)

    def test_the_metal_heads_have_their_gems_and_no_holes_in_their_shine(self):
        source = jak_source.JakSource(DATA_2, self.root / 'out', cache_dir=self.root / 'cache', game='jak2')
        self.addCleanup(source.close)
        self.assertEqual((len(source.levels), source.warnings), (146, []))
        for name in ('ashelin-highres', 'torn-highres', 'grunt', 'flitter'):
            key = source.resolve(f'models/{name}')[0]
            decoded, _data = hooks.decode_model(source, key, f'models/{name}', True)
            textures = hooks.material_textures(source, decoded['materials'], {})
            self.assertTrue(all(entry['_c'] for entry in textures.values()), name)
            self.assertIs(any(composed.GEM in m['path'] for m in decoded['materials']), name in ('grunt', 'flitter'))
            cut = {m['name'] for m in decoded['materials'] if m['path'].endswith(hooks.CUT)}
            self.assertFalse(cut & {'torn-hair-01', 'torn-hair-02', 'ashelin-hair'}, name)
            self.assertIs('grunt-teeth-01' in cut, name == 'grunt')
            self.assertTrue(source.rig(key).clips, name)
            eyes = {m['path'].split('/')[3] for m in decoded['materials'] if m['path'].startswith('materials/eyes/')}
            self.assertEqual(len(eyes), 2 if name.endswith('-highres') else 0, name)
            self.assertTrue(any(entry.get('shine') and entry['_shine'] for entry in textures.values()), name)


@unittest.skipUnless(DATA and zstd, 'JAK1_OPENGOAL is not set')
class InstallTests(Temporary):
    def test_names_and_the_main_characters(self):
        source = jak_source.JakSource(DATA, self.root / 'out', cache_dir=self.root / 'cache')
        self.addCleanup(source.close)
        self.assertEqual((source.type_counts(), len(source.levels), source.warnings), ({'model': 473, 'texture': 4002}, 24, []))
        for name in ('eichar', 'sidekick', 'sage', 'yakow'):
            key = source.resolve(f'models/{name}')[0]
            decoded, _data = hooks.decode_model(source, key, f'models/{name}', True)
            self.assertTrue(decoded['meshes'], name)
            textures = hooks.material_textures(source, decoded['materials'], {})
            self.assertTrue(all(entry['_c'] for entry in textures.values()), name)


if __name__ == '__main__':
    unittest.main()
