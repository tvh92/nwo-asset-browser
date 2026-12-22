"""Tools of Destruction's own shaders in the exports (nwo.games.luna.recipe, blender_export; the vertex light in
nwo.export.models). The real-game tests read RCF_TOD_GAME and skip without it, or without an EBOOT.elf in its USRDIR."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nwo import games
from nwo.export import models
from nwo.games import RCF_TOD
from nwo.games.luna import programs, recipe

GAME_FOLDER = os.environ.get('RCF_TOD_GAME', '')
KEYS = (0x00, 0x04, 0x08, 0x09, 0x0C, 0x0D, 0x10, 0x14, 0x18, 0x19, 0x1C, 0x1D)


def constants(features, mode=6):
    return dict(features=features, mode=mode, detail_tiling=5.0,
                groups={1: [0.1, 0.7, 16.0, 3.0], 2: [0.2, 0.3, 0.4, 0.5], 3: [0.04, -0.02, 5.0, 0.0]})


LAYOUTS = {unit: dict(biased=unit in (1, 3), gamma=[False] * 3) for unit in range(4)}


class DagTests(unittest.TestCase):
    def test_constants_fold_and_shared_summands_cancel(self):
        dag = recipe.Dag()
        x, y = dag.input('TEXCOORD.x'), dag.input('TEXCOORD.y')
        self.assertEqual(dag.number(dag.mul(dag.const(2), dag.const(3))), 6.0)
        self.assertEqual((dag.mul(x, dag.const(1)), dag.add(x, dag.const(0))), (x, x))
        self.assertEqual(dag.number(dag.mul(x, dag.const(0))), 0.0)
        self.assertEqual(dag.minus(dag.add(dag.add(x, y), dag.const(0.5)), x), dag.add(y, dag.const(0.5)))
        self.assertAlmostEqual(dag.number(dag.linear(dag.const(0.5))), 0.21404, 4)
        self.assertAlmostEqual(dag.number(dag.linear(dag.const(0.02))), 0.02 / 12.92, 6)

    def test_a_skipped_texture_read_does_not_stay_a_branch(self):
        dag = recipe.Dag()
        x, y = dag.input('TEXCOORD.x'), dag.input('TEXCOORD.y')
        read = dag.test(1, 0, 1, x, dag.const(0), y, dag.const(0))
        self.assertEqual(dag.mul(read, x), dag.mul(y, x))

    def test_every_comparison(self):
        dag = recipe.Dag()
        one, zero = dag.const(1), dag.const(0)
        for flags in ((1, 0, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1)):
            for a, b in ((0, 1), (1, 1), (2, 1)):
                want = (flags[0] and a < b) or (flags[1] and a == b) or (flags[2] and a > b)
                self.assertEqual(dag.test(*flags, dag.const(a), dag.const(b), one, zero), one if want else zero)
                node = dag.nodes[dag.test(*flags, dag.input('TEXCOORD.x'), dag.const(b), one, zero)]
                condition = dag.nodes[node['args'][0]]
                left, right = (a if dag.nodes[k]['op'] == 'input' else dag.number(k) for k in condition['args'])
                holds = {'lt': left < right, 'eq': left == right, 'ne': left != right}[condition['op']]
                self.assertEqual(node['args'][1 if holds else 2], one if want else zero)

    def test_the_lobe_narrows_with_the_exponent(self):
        def values(exponent):
            row = constants(0x0C)
            row['groups'][1][2] = exponent
            return recipe.lobe(row, 'moby')
        self.assertGreater(values(1.0)[0], values(16.0)[0])
        self.assertGreater(values(1.0)[1], values(16.0)[1])
        self.assertEqual(recipe.lobe(constants(0x0C), 'tie'), (recipe.REFLECTION_ROUGHNESS, 1.0))


class VertexLightTests(unittest.TestCase):
    def test_only_a_light_that_varies_is_written_and_then_by_every_part(self):
        neutral = np.ones((3, 4), np.float32) * [16511 / 32768, 127 / 128, 1, 1]
        dark = neutral.copy()
        dark[1, 0] = 0.25
        self.assertIsNone(models.vertex_light(dict(vertex_light=neutral), 3))
        self.assertIsNone(models.vertex_light({}, 3))
        light = models.vertex_light(dict(vertex_light=dark), 3)
        self.assertAlmostEqual(float(light[1, 0]), 0.5)
        colour = models.light_colours(light)
        self.assertAlmostEqual(float(colour[1, 0]), 0.5 ** 2.2, 5)
        self.assertLessEqual(float(colour.max()), 1.0)
        parts = [dict(arrays=dict(positions=np.zeros((n, 3)), light=x)) for n, x in ((3, light), (2, None))]
        models.share_vertex_light(parts)
        self.assertEqual(parts[1]['arrays']['light'].tolist(), [[1.0] * 4] * 2)
        alone = [dict(arrays=dict(positions=np.zeros((2, 3)), light=None))]
        models.share_vertex_light(alone)
        self.assertIsNone(alone[0]['arrays']['light'])


@unittest.skipUnless(GAME_FOLDER and any(Path(GAME_FOLDER).glob('USRDIR/*.elf')), 'no decrypted Tools of Destruction')
class RealProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        _game, cls.source = games.open_source(GAME_FOLDER, Path(cls.folder.name) / 'out', None)
        cls.addClassCleanup(cls.source.close)

    def test_the_terms_add_up_to_the_program(self):
        """Run on numbers, each program returns base x light + glow + highlight."""
        texels = {0: (0.5, 0.25, 0.75, 0.6), 1: (0.0, 0.0, 1.0, 1.0), 2: (0.4, 0.0, 0.3, 0.8), 3: (0.0, 0.0, 0.2, 0.1)}
        table = self.source.executable_programs()
        for kind in ('moby', 'tie'):
            for key in KEYS:
                row, program = constants(key), table.program(key, True, kind)
                dag = recipe.Dag()
                one, zero = dag.const(1), dag.const(0)

                def sample(_number, unit, _at):
                    lanes = (0.5,) * 3 + (recipe.CUBE_NEUTRAL,) if unit == 7 else texels[unit]
                    return [dag.const(x) for x in lanes]
                inputs = recipe._inputs(dag, row, kind, [zero, zero], [one, one], [zero, zero, one],
                                        (0.6, 1.0, 0.0) if kind == 'tie' else (0.4, 1.0, 0.5))
                whole = [dag.number(x) for x in recipe._run(dag, program, *inputs, sample)[:3]]
                built = recipe.build(program, row, LAYOUTS, kind, portable=True)
                stored = {str(u): [(x + 1) / 2 for x in v] if u in (1, 3) else v for u, v in texels.items()}
                from nwo.games.rcra import bake
                terms = bake.evaluate(built['nodes'], sorted(set(built['terms'].values())),
                                      {'TEXCOORD.x': 0.0, 'TEXCOORD.y': 0.0}, lambda node, _args: stored[node['binding']])
                light, shine = (0.6, 0.5) if kind == 'tie' else (0.9, 0.5)
                for lane, value in zip('rgb', whole):
                    base, glow, highlight = (float(terms[built['terms'][f'{t}.{lane}']]) for t in ('base', 'emission', 'specular'))
                    self.assertAlmostEqual(value, base * light + glow + highlight * shine, 4, f'{kind} 0x{key:02X} {lane}')

    def test_what_each_recipe_reads(self):
        table = self.source.executable_programs()
        for kind in ('moby', 'tie'):
            for key in KEYS:
                for portable in (True, False):
                    built = recipe.build(table.program(key, True, kind), constants(key), LAYOUTS, kind, portable)
                    names = {n['name'].split('.')[0] for n in built['nodes'] if n['op'] == 'input'}
                    want = {'TEXCOORD'} | (set() if portable else ({'TEXCOORD4'} if kind == 'tie' else set())
                                           | ({'VIEW', 'TEXCOORD2', 'TEXCOORD3'} if key & 1 else set()))
                    self.assertEqual(names, want, f'{kind} 0x{key:02X} portable={portable}')
                    self.assertEqual('normal.x' in built['terms'], bool(key & 0x08))

    def test_ratchets_exports(self):
        path = 'mobys/HERO_Ratchet'
        decoded, _ = RCF_TOD.decode_model(self.source, self.source.resolve(path)[0], path, True)
        materials = {f'm{m["index"]}': m for m in decoded['materials'] if m.get('path')}
        folder = Path(self.folder.name) / 'export'
        folder.mkdir()
        target, errors = RCF_TOD.blender_materials(self.source, materials, folder)
        self.assertEqual(errors, {})
        document = json.loads(target.read_text(encoding='utf-8'))
        self.assertTrue(document['schema'].startswith('nwo-ps3'))
        self.assertEqual(set(document['materials']), set(materials))
        self.assertTrue(all(Path(row['path']).is_file() for e in document['materials'].values() for row in e['images'].values()))
        maps = RCF_TOD.material_maps(self.source, next(iter(materials.values())), {})
        self.assertIsNotNone(maps['base'])
        self.assertIn('baked from the game\'s own shader', ' '.join(maps['notes']))


if __name__ == '__main__':
    unittest.main()
